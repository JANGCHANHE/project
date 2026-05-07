#!/usr/bin/env python3
"""
CRANE — Anti-Drone Defense System
===================================
YOLO 기반 드론 탐지 + Dynamixel Pan/Tilt 자동 추적 + 격추 시스템

6단계 교전 프로토콜:
  SCANNING → DETECTED → TRACKING → LOCKED → ENGAGED → NEUTRALIZED

사용법:
    python main.py                    # 기본 실행
    python main.py --no-motor         # 모터 없이 (디버그용)
    python main.py --auto-engage      # 자동 교전 모드
"""
import sys
import os
import gc

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import time
import argparse
import threading
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

from src.core.state            import SharedState, SystemState
from src.core.decision          import DecisionMaker
from src.core.threat_analyzer   import ThreatAnalyzer
from src.vision.vision_tracker  import VisionDetector
from src.control.motor          import MotorController
from src.control.camera         import CameraStream
from src.ui.display             import AntiDroneDisplay
from src.utils.resource_monitor import ResourceMonitor
from src.audio_pipeline_drone    import run as drone_audio_run
import src.config as config


def main():
    parser = argparse.ArgumentParser(description="CRANE Anti-Drone Defense System")
    parser.add_argument("--no-motor",     action="store_true", help="모터 없이 실행 (디버그)")
    parser.add_argument("--auto-engage",  action="store_true", help="자동 교전 모드")
    parser.add_argument("--no-laser",     action="store_true", help="레이저 비활성화")
    parser.add_argument("--audio-mode", choices=["drone", "off"], default="drone",
                        help="drone=드론 소리 감지 후 DOA 방향 회전, off=오디오 끔")
    parser.add_argument("--audio-threshold", type=float, default=config.DRONE_AUDIO_THRESHOLD)
    parser.add_argument("--audio-consecutive", type=int, default=config.DRONE_AUDIO_CONSECUTIVE)
    parser.add_argument("--audio-channels", type=int, default=config.DRONE_AUDIO_CHANNELS)
    parser.add_argument("--audio-doa-method", choices=["auto", "usb", "gcc"],
                        default=config.DRONE_AUDIO_DOA_METHOD)
    parser.add_argument("--audio-doa-offset", type=float, default=config.DRONE_AUDIO_DOA_OFFSET)
    parser.add_argument("--audio-doa-sign", type=int, choices=[-1, 1],
                        default=config.DRONE_AUDIO_DOA_SIGN,
                        help="ReSpeaker 좌우 방향 보정: 오른쪽 소리가 왼쪽으로 돌면 -1")
    parser.add_argument("--audio-search-tilt", type=int,
                        default=config.DRONE_AUDIO_SEARCH_TILT,
                        help="비전 미검출+오디오 탐색 시 tilt 목표 tick")
    parser.add_argument("--audio-backend", choices=["arecord", "sounddevice"],
                        default=config.DRONE_AUDIO_BACKEND)
    parser.add_argument("--audio-alsa-device", default=config.DRONE_AUDIO_ALSA_DEVICE)
    parser.add_argument("--audio-highpass-hz", type=float, default=config.DRONE_AUDIO_HIGHPASS_HZ)
    parser.add_argument("--audio-min-prop-ratio", type=float,
                        default=config.DRONE_AUDIO_MIN_PROP_RATIO)
    args = parser.parse_args()

    print("=" * 60)
    print("  CRANE ANTI-DRONE DEFENSE SYSTEM  v1.0")
    print("  6-Stage Engagement Protocol")
    print("=" * 60)

    # ── 컴포넌트 초기화 ──────────────────────────────────────────
    state    = SharedState()
    vision   = VisionDetector(config.YOLO_MODEL_PATH)
    decision = DecisionMaker(state)
    threat   = ThreatAnalyzer(config.CAMERA_WIDTH, config.CAMERA_HEIGHT)
    decision._auto_engage = args.auto_engage

    cam = CameraStream(config.CAMERA_ID).start()
    time.sleep(0.5)

    if args.no_motor:
        motor = None
        print("[INFO] Motor DISABLED (debug mode)")
    else:
        motor = MotorController().start()
        time.sleep(0.5)

    ui      = AntiDroneDisplay(state)
    res_mon = ResourceMonitor().start()

    # ── 메인 루프 변수 ────────────────────────────────────────────
    prev_time    = time.time()
    threat_info  = None
    frame_count  = 0
    last_track_log = 0.0
    last_motor_status_log = 0.0
    last_manual_move = 0.0
    manual_override_until = 0.0
    last_target_center = None
    smooth_target_center = None
    motor_target_center = None
    target_step_limited = False
    last_audio_turn = [0.0]

    print("[INFO] System Ready. Press ESC to exit.")
    print(f"[INFO] Auto-Engage: {'ON' if args.auto_engage else 'OFF'}")
    config.DRONE_AUDIO_DOA_SIGN = args.audio_doa_sign
    config.DRONE_AUDIO_SEARCH_TILT = args.audio_search_tilt
    state.log_event("SYSTEM ONLINE")

    def on_audio_status(info):
        text = info["text"]
        state.update_audio_status(
            text=text,
            score=info.get("score", 0.0),
            rms=info.get("rms", 0.0),
            doa=info.get("doa"),
            section=info.get("section"),
            detected=info.get("detected", False),
            add_log=True,
        )

    def on_audio_detect(text, doa, section, from_partial, stage, action):
        if state.is_vision_active():
            state.update_audio_status(
                text="비전추적중",
                score=action.get("confidence", 0.0),
                rms=0.0,
                doa=doa,
                section=section,
                detected=True,
                add_log=True,
            )
            print(f"\n[AUDIO→MOTOR] ignored: vision tracking active doa={doa:.1f}°")
            return

        state.update_audio_status(
            text="드론소리검출!",
            score=action.get("confidence", 0.0),
            rms=0.0,
            doa=doa,
            section=section,
            detected=True,
            add_log=True,
        )
        print(f"\n[AUDIO→MOTOR] drone sound doa={doa:.1f}° section={section}")
        now = time.time()
        if now - last_audio_turn[0] < config.DRONE_AUDIO_TURN_INTERVAL_SEC:
            print("[AUDIO→MOTOR] skipped: audio turn cooldown")
            return
        last_audio_turn[0] = now

        if motor:
            motor.turn_to_doa(doa)
        else:
            print("[AUDIO→MOTOR] motor disabled; DOA turn skipped")

    if args.audio_mode == "drone":
        audio_thread = threading.Thread(
            target=drone_audio_run,
            args=(None, args.audio_channels, on_audio_detect, config.DRONE_AUDIO_MODEL),
            kwargs={
                "status_callback": on_audio_status,
                "threshold": args.audio_threshold,
                "consecutive": args.audio_consecutive,
                "cooldown": config.DRONE_AUDIO_COOLDOWN_SEC,
                "min_rms": config.DRONE_AUDIO_MIN_RMS,
                "doa_offset": args.audio_doa_offset,
                "doa_method": args.audio_doa_method,
                "mic_distance": config.DRONE_AUDIO_MIC_DISTANCE,
                "audio_backend": args.audio_backend,
                "alsa_device": args.audio_alsa_device,
                "highpass_hz": args.audio_highpass_hz,
                "min_prop_ratio": args.audio_min_prop_ratio,
            },
            daemon=True,
        )
        audio_thread.start()
        state.log_event("AUDIO ONLINE")
    else:
        state.update_audio_status("오디오 꺼짐", 0.0, 0.0, None, None, False, add_log=True)

    try:
        while True:
            frame_count += 1
            frame = cam.read()
            if frame is None:
                continue
            frame_h, frame_w = frame.shape[:2]
            threat.set_frame_size(frame_w, frame_h)

            # ── 드론 탐지 + 추적 ──────────────────────────────────
            res = vision.track(frame)
            drone_ids, drone_visible, bboxes = decision.process_tracking(frame, res)
            state.update_vision_status(drone_visible)

            # ── 위협 분석 ─────────────────────────────────────────
            target_bbox = None
            target_conf = 0.0
            if drone_visible:
                for b in bboxes:
                    if b.get("is_target"):
                        target_bbox = b["box"]
                        target_conf = float(b.get("conf", 0.0))
                        break

            target_conf_ok = target_conf >= config.TRACK_MOTOR_MIN_CONF
            if target_bbox is not None:
                threat_info = threat.update(target_bbox)
                if target_conf_ok:
                    raw_cx = (target_bbox[0] + target_bbox[2]) // 2
                    raw_cy = (target_bbox[1] + target_bbox[3]) // 2
                    if smooth_target_center is None:
                        smooth_target_center = (float(raw_cx), float(raw_cy))
                        target_step_limited = False
                    else:
                        sx, sy = smooth_target_center
                        dx = float(raw_cx) - sx
                        dy = float(raw_cy) - sy
                        dist = float(np.hypot(dx, dy))
                        max_step = float(config.TARGET_MAX_CENTER_STEP_PX)
                        target_step_limited = dist > max_step
                        if target_step_limited and dist > 1e-6:
                            scale = max_step / dist
                            raw_cx = int(round(sx + dx * scale))
                            raw_cy = int(round(sy + dy * scale))

                        alpha = float(config.TARGET_CENTER_SMOOTHING)
                        smooth_target_center = (
                            sx + (float(raw_cx) - sx) * alpha,
                            sy + (float(raw_cy) - sy) * alpha,
                        )
                    motor_target_center = (
                        int(round(smooth_target_center[0])),
                        int(round(smooth_target_center[1])),
                    )
                else:
                    motor_target_center = None
                    target_step_limited = False
            else:
                threat_info = None
                motor_target_center = None
                target_step_limited = False
                # SCANNING 복귀 시 칼만 필터 리셋 (이전 오탐 위치 기억 방지)
                if state.system_state == SystemState.SCANNING:
                    smooth_target_center = None
                    threat.reset()

            # ── 교전 프로토콜 상태 전환 ──────────────────────────
            decision.update_engagement_state(drone_visible, threat_info)

            sys_state = state.system_state

            # ── 모터 자동 추적 ────────────────────────────────────
            # 드론이 실제로 보일 때만 모터 이동 (예측 추적 제거 = 오탐 루프 방지)
            auto_control_active = False
            loop_time = time.time()
            if (motor and target_bbox is not None
                    and target_conf_ok
                    and loop_time >= manual_override_until
                    and sys_state not in (
                        SystemState.SCANNING, SystemState.NEUTRALIZED)):
                cx, cy = motor_target_center
                motor_info = motor.control(cx, cy, frame_w, frame_h)
                auto_control_active = True
            else:
                motor_info = motor.last_telemetry if motor else None

            # ── 시스템 상태에 따른 액션 (레이저는 하드웨어에서 처리) ──
            if sys_state == SystemState.ENGAGED:
                if target_bbox is not None:
                    tcx = (target_bbox[0] + target_bbox[2]) // 2
                    tcy = (target_bbox[1] + target_bbox[3]) // 2
                    ui.start_fire_animation(tcx, tcy)

            # ── 자동 교전 ─────────────────────────────────────────
            if (decision._auto_engage
                    and sys_state == SystemState.LOCKED
                    and threat_info
                    and threat_info["engagement_prob"] >= 75.0):
                decision.trigger_engage()

            # ── UI 버튼 처리 ──────────────────────────────────────
            clicked = ui.get_clicked_button()
            if clicked == "RESET":
                decision.reset()
                threat.reset()
                smooth_target_center = None
                motor_target_center = None
                target_step_limited = False
                if motor:
                    motor.center()
                state.log_event("SYSTEM RESET")

            # ── FPS 계산 + UI 렌더링 ──────────────────────────────
            curr_time = time.time()
            fps       = int(1.0 / max(curr_time - prev_time, 1e-5))
            prev_time = curr_time

            if (config.TRACK_LOG_ENABLED
                    and curr_time - last_track_log >= config.TRACK_LOG_INTERVAL_SEC):
                last_track_log = curr_time
                if (config.MOTOR_STATUS_LOG_ENABLED
                        and motor and curr_time - last_motor_status_log
                        >= config.MOTOR_STATUS_LOG_INTERVAL_SEC):
                    last_motor_status_log = curr_time
                    motor_info = motor.read_status()
                target = next((b for b in bboxes if b.get("is_target")), None)
                if target is not None:
                    x1, y1, x2, y2 = target["box"]
                    tcx = (x1 + x2) // 2
                    tcy = (y1 + y2) // 2
                    dx = 0 if last_target_center is None else tcx - last_target_center[0]
                    dy = 0 if last_target_center is None else tcy - last_target_center[1]
                    last_target_center = (tcx, tcy)
                    aim = threat_info["aim_accuracy"] if threat_info else 0.0
                    lock = threat_info["lock_duration"] if threat_info else 0.0
                    m = motor_info or {}
                    log_err_x = (
                        m.get("err_x", 0)
                        if auto_control_active
                        else (motor_target_center[0] if motor_target_center else tcx)
                        - frame_w // 2
                    )
                    log_err_y = (
                        m.get("err_y", 0)
                        if auto_control_active
                        else (motor_target_center[1] if motor_target_center else tcy)
                        - frame_h // 2
                    )
                    log_cmd_x = m.get("cmd_x", 0.0) if auto_control_active else 0.0
                    log_cmd_y = m.get("cmd_y", 0.0) if auto_control_active else 0.0
                    print(
                        "[TRACK] "
                        f"f={frame_count} fps={fps} state={sys_state.value} "
                        f"frame=({frame_w}x{frame_h}) "
                        f"model={vision._model_name} infer={vision._last_infer_ms:.1f}ms "
                        f"skip={int(vision._last_track_was_skipped)} boxes={vision._last_box_count} "
                        f"id={target.get('id', -1)} conf={target.get('conf', 0.0):.2f} "
                        f"bbox=({x1},{y1},{x2-x1},{y2-y1}) "
                        f"center=({tcx},{tcy}) dcenter=({dx},{dy}) "
                        f"motor_center=({motor_target_center[0] if motor_target_center else tcx},"
                        f"{motor_target_center[1] if motor_target_center else tcy}) "
                        f"limit={int(target_step_limited)} "
                        f"confok={int(target_conf_ok)} "
                        f"auto={int(auto_control_active)} "
                        f"err=({log_err_x},{log_err_y}) "
                        f"aim={aim:.1f} lock={lock:.2f}s "
                        f"motor_ready={int(bool(m.get('ready', False)))} "
                        f"cmd=({log_cmd_x:.1f},{log_cmd_y:.1f}) "
                        f"goal=({m.get('pan', 0)},{m.get('tilt', 0)}) "
                        f"hold=({int(bool(m.get('held_x', False)))},{int(bool(m.get('held_y', False)))})"
                    )
                else:
                    m = motor_info or {}
                    last_target_center = None
                    print(
                        "[TRACK] "
                        f"f={frame_count} fps={fps} state={sys_state.value} "
                        f"frame=({frame_w}x{frame_h}) "
                        f"model={vision._model_name} infer={vision._last_infer_ms:.1f}ms "
                        f"skip={int(vision._last_track_was_skipped)} boxes={vision._last_box_count} "
                        f"visible=0 absent={decision._drone_absent_frames} "
                        f"goal=({m.get('pan', 0)},{m.get('tilt', 0)})"
                    )

            ui.draw(frame.copy(), bboxes, fps, threat_info, decision, motor_info)

            # ── 키보드 입력 ───────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key == ord('r'):  # 리셋
                decision.reset()
                threat.reset()
                smooth_target_center = None
                motor_target_center = None
                target_step_limited = False
                if motor:
                    motor.center()
                state.log_event("RESET [KEY]")

            # 수동 모터 조작 (WASD, Q/E는 기존 좌우 조작 호환)
            if motor:
                manual = None
                if key == ord('w'):
                    manual = ("W", 0, 40)
                elif key == ord('s'):
                    manual = ("S", 0, -40)
                elif key in (ord('a'), ord('q')):
                    manual = ("A", -40, 0)
                elif key in (ord('d'), ord('e')):
                    manual = ("D", 40, 0)

                if manual:
                    key_name, dx, dy = manual
                    now = time.time()
                    if now - last_manual_move >= config.MANUAL_MOVE_INTERVAL_SEC:
                        last_manual_move = now
                        manual_override_until = now + config.MANUAL_OVERRIDE_SEC
                        info = motor.manual_move(dx, dy)
                        print(
                            f"[MANUAL] key={key_name} move=({dx},{dy}) "
                            f"goal=({info['pan']},{info['tilt']})"
                        )

    except KeyboardInterrupt:
        print("[INFO] Ctrl+C received.")
    finally:
        print("[INFO] 시스템 종료 중...")
        cam.stop()
        if motor:
            motor.stop()
        res_mon.stop()
        cv2.destroyAllWindows()
        print("[INFO] 종료 완료")


if __name__ == "__main__":
    main()
