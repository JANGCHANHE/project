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


def _maybe_switch_to_gui_python():
    if "--no-display" in sys.argv or os.environ.get("CRANE_NO_GUI_REEXEC") == "1":
        return
    gui_backend = ""
    try:
        for line in cv2.getBuildInformation().splitlines():
            if line.startswith("  GUI:") or line.startswith("GUI:"):
                gui_backend = line.strip()
                break
    except Exception:
        gui_backend = ""
    if "NONE" not in gui_backend:
        return

    gui_python = "/home/jetson/yubin/.venv/bin/python3"
    if sys.executable == gui_python or not os.path.exists(gui_python):
        return

    print(f"[INFO] Current OpenCV is headless ({gui_backend}); switching to GUI Python at {gui_python}")
    os.execv(gui_python, [gui_python] + sys.argv)


_maybe_switch_to_gui_python()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
gc.collect()
if os.environ.get("YOLO_DEVICE", "cuda:0").lower() != "cpu" and torch.cuda.is_available():
    try:
        torch.cuda.empty_cache()
    except RuntimeError as e:
        print(f"[WARN] CUDA cache cleanup skipped: {e}")

from src.core.state            import SharedState, SystemState
from src.core.decision          import DecisionMaker
from src.core.threat_analyzer   import ThreatAnalyzer
from src.vision.vision_tracker  import VisionDetector
from src.vision.laser_spot_detector import LaserSpotDetector
from src.control.motor          import MotorController
from src.control.async_motor    import AsyncMotorController
from src.control.fpga_usb       import FPGAUsbController
from src.control.ultra96_udp    import Ultra96UdpController
from src.control.camera         import CameraStream
from src.control.laser          import LaserController
from src.control.tello_land     import TelloLandController
from src.ui.display             import AntiDroneDisplay
from src.utils.resource_monitor import ResourceMonitor
from src.utils.dataset_recorder import DroneDatasetRecorder
from src.audio_pipeline_drone    import run as drone_audio_run
import src.config as config


def parse_camera_arg(value):
    if value in (None, "auto", "AUTO"):
        return "auto"
    text = str(value)
    if text.isdigit():
        return int(text)
    return text


class AsyncVisionWorker:
    """Run YOLO on the newest submitted frame without blocking display."""

    def __init__(self, detector):
        self.detector = detector
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._thread = None
        self._stopped = False
        self._latest_frame = None
        self._latest_frame_id = 0
        self._result = None
        self._result_frame_id = 0
        self._result_time = 0.0
        self._last_error = None

    @property
    def _model_name(self):
        return self.detector._model_name

    @property
    def _last_infer_ms(self):
        return self.detector._last_infer_ms

    @property
    def _last_track_was_skipped(self):
        return self.detector._last_track_was_skipped

    @property
    def _last_box_count(self):
        return self.detector._last_box_count

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def submit(self, frame, frame_id):
        if self._stopped:
            return
        with self._lock:
            self._latest_frame = frame.copy()
            self._latest_frame_id = int(frame_id)
            self._event.set()

    def latest(self, last_seen_frame_id):
        with self._lock:
            if self._result is None or self._result_frame_id == last_seen_frame_id:
                return None
            return self._result_frame_id, self._result, self._result_time

    def stop(self):
        self._stopped = True
        self._event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def _run(self):
        while not self._stopped:
            self._event.wait(timeout=0.1)
            if self._stopped:
                break
            with self._lock:
                frame = self._latest_frame
                frame_id = self._latest_frame_id
                self._latest_frame = None
                self._latest_frame_id = 0
                self._event.clear()
            if frame is None:
                continue
            try:
                result = self.detector.track(frame)
            except Exception as exc:
                self._last_error = exc
                print(f"[VISION] async worker error: {exc}")
                time.sleep(0.05)
                continue
            with self._lock:
                self._result = result
                self._result_frame_id = frame_id
                self._result_time = time.time()


class AsyncDisplayWorker:
    """Own OpenCV draw/imshow/waitKey on a dedicated UI thread."""

    def __init__(self, display):
        self.display = display
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._thread = None
        self._stopped = False
        self._latest = None
        self._key = 255
        self._raw_key = -1
        self._clicked = None
        self._last_draw_time = 0.0
        self._display_fps = 0
        self._last_draw_ms = 0.0
        self._error = None

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def submit(self, frame, bboxes, threat_info, decision, fire_status,
               motor_info, full_render):
        if self._stopped:
            return
        payload = {
            "frame": frame.copy(),
            "bboxes": [dict(b) for b in (bboxes or [])],
            "threat_info": dict(threat_info) if threat_info else None,
            "decision": decision,
            "fire_status": dict(fire_status) if fire_status else None,
            "motor_info": dict(motor_info) if motor_info else None,
            "full_render": bool(full_render),
        }
        with self._lock:
            self._latest = payload
            self._event.set()

    def get_input(self):
        with self._lock:
            raw_key = self._raw_key
            key = self._key
            clicked = self._clicked
            self._raw_key = -1
            self._key = 255
            self._clicked = None
            return raw_key, key, clicked

    def start_fire_animation(self, target_cx, target_cy):
        with self._lock:
            self.display.start_fire_animation(target_cx, target_cy)

    def stop(self):
        self._stopped = True
        self._event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    @property
    def last_draw_ms(self):
        return self._last_draw_ms

    def _take_latest(self):
        with self._lock:
            payload = self._latest
            self._latest = None
            self._event.clear()
            return payload

    def _store_input(self, raw_key, clicked):
        key = raw_key & 0xFF if raw_key >= 0 else 255
        with self._lock:
            if raw_key >= 0:
                self._raw_key = raw_key
                self._key = key
            if clicked:
                self._clicked = clicked

    def _run(self):
        while not self._stopped:
            self._event.wait(timeout=0.02)
            if self._stopped:
                break
            payload = self._take_latest()
            if payload is None:
                continue

            now = time.time()
            if self._last_draw_time > 0.0:
                self._display_fps = int(
                    1.0 / max(now - self._last_draw_time, 1e-5))
            self._last_draw_time = now

            started = time.perf_counter()
            try:
                if payload["full_render"]:
                    self.display.draw(
                        payload["frame"],
                        payload["bboxes"],
                        self._display_fps,
                        payload["threat_info"],
                        payload["decision"],
                        payload["fire_status"],
                        payload["motor_info"],
                    )
                else:
                    self.display.draw_light(
                        payload["frame"],
                        payload["bboxes"],
                        self._display_fps,
                        payload["threat_info"],
                        payload["fire_status"],
                        payload["motor_info"],
                    )
                raw_key = cv2.waitKeyEx(1)
                clicked = self.display.get_clicked_button()
                self._store_input(raw_key, clicked)
            except cv2.error as exc:
                self._error = exc
                print(f"[WARN] Async display disabled: {exc}")
                self._stopped = True
            finally:
                self._last_draw_ms = (time.perf_counter() - started) * 1000.0


def main():
    parser = argparse.ArgumentParser(description="CRANE Anti-Drone Defense System")
    parser.add_argument("--camera", type=parse_camera_arg, default=config.CAMERA_ID,
                        help="OpenCV 카메라 인덱스, auto, 또는 /dev/video* 경로")
    parser.add_argument("--no-motor",     action="store_true", help="모터 없이 실행 (디버그)")
    parser.add_argument("--control-backend",
                        choices=["ultra96-udp", "fpga-usb", "dynamixel"],
                        default=config.CONTROL_BACKEND,
                        help="모터/제어 백엔드")
    parser.add_argument("--motor-port",   default=config.PAN_TILT_PORT,
                        help="Jetson에 직접 연결된 Dynamixel 포트")
    parser.add_argument("--motor-baud",   type=int, default=config.PAN_TILT_BAUD,
                        help="Dynamixel baudrate")
    parser.add_argument("--fpga-port",    default=config.FPGA_USB_PORT,
                        help="Jetson에서 보는 Ultra96-V2 USB 포트")
    parser.add_argument("--fpga-baud",    type=int, default=config.FPGA_USB_BAUD,
                        help="Ultra96-V2 USB serial baudrate")
    parser.add_argument("--ultra96-host", default=config.ULTRA96_HOST,
                        help="Ultra96 USB Ethernet IP")
    parser.add_argument("--ultra96-port", type=int, default=config.ULTRA96_PORT,
                        help="Ultra96 UDP listen port")
    parser.add_argument("--no-display",   action="store_true",
                        help="OpenCV GUI 창 없이 추적/저장만 실행")
    parser.add_argument("--auto-engage",  action="store_true", help="자동 교전 모드")
    parser.add_argument("--no-laser",     action="store_true", help="레이저 비활성화")
    parser.add_argument("--record-dataset", action="store_true",
                        help="추적 중 원본 화면과 YOLO bbox 라벨 저장")
    parser.add_argument("--dataset-dir", default=config.DATASET_OUTPUT_DIR,
                        help="데이터셋 저장 디렉터리")
    parser.add_argument("--dataset-interval", type=float,
                        default=config.DATASET_SAVE_INTERVAL_SEC,
                        help="데이터셋 프레임 저장 최소 간격(초)")
    parser.add_argument("--dataset-min-conf", type=float,
                        default=config.DATASET_MIN_CONF,
                        help="저장할 target bbox 최소 confidence")
    parser.add_argument("--no-dataset-annotated", action="store_true",
                        help="확인용 bbox 오버레이 이미지를 저장하지 않음")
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
    parser.add_argument("--audio-verbose", action="store_true",
                        default=config.DRONE_AUDIO_VERBOSE,
                        help="오디오 점수/DOA를 매 청크 콘솔에 출력")
    parser.add_argument("--perf-log", action="store_true",
                        default=config.PERF_LOG_ENABLED,
                        help="루프 단계별 처리 시간 로그 출력")
    args = parser.parse_args()

    print("=" * 60)
    print("  CRANE ANTI-DRONE DEFENSE SYSTEM  v1.0")
    print("  6-Stage Engagement Protocol")
    print("=" * 60)
    if args.control_backend == "ultra96-udp":
        print(
            "[MODE] PL-less Ultra96 PS motor control: "
            f"Jetson YOLO -> UDP {args.ultra96_host}:{args.ultra96_port}"
        )
    elif args.control_backend == "fpga-usb":
        print(
            "[MODE] FPGA USB bridge selected. This requires receiver "
            "firmware/PL logic to drive the motor."
        )

    # ── 컴포넌트 초기화 ──────────────────────────────────────────
    state = SharedState()
    config.DRONE_AUDIO_DOA_SIGN = args.audio_doa_sign
    config.DRONE_AUDIO_SEARCH_TILT = args.audio_search_tilt

    # ── 메인 루프 변수 ────────────────────────────────────────────
    prev_time    = time.time()
    threat_info  = None
    frame_count  = 0
    last_vision_frame_id = 0
    last_vision_result_time = 0.0
    drone_ids = set()
    drone_visible = False
    bboxes = []
    target_drone = None
    target_bbox = None
    target_conf = 0.0
    target_conf_ok = False
    last_track_log = 0.0
    last_motor_status_log = 0.0
    last_motor_control_time = 0.0
    last_manual_move = 0.0
    manual_override_until = 0.0
    last_target_center = None
    smooth_target_center = None
    raw_target_center = None
    last_raw_target_center = None
    last_motor_target_center = None
    pending_jump_center = None
    motor_target_center = None
    target_step_limited = False
    target_jump_px = 0.0
    motor_hold_reason = "none"
    vision_result_age_ms = 0.0
    vision_frame_lag = 0
    fire_active = False
    fire_started_at = 0.0
    fire_hit_frames = 0
    fire_land_sent = False
    fire_last_result = None
    fire_baseline_frame = None
    fire_simulated = False
    fire_sim_hit = False
    fire_sim_spot_center = None
    laser_auto_enabled = bool(config.LASER_AUTO_ON_TARGET)
    laser_manual_forced = False
    last_fire_log = 0.0
    last_audio_turn = [0.0]
    last_perf_log = time.time()
    perf_sum = {
        "frame": 0.0,
        "vision": 0.0,
        "decision": 0.0,
        "motor": 0.0,
        "fire": 0.0,
        "dataset": 0.0,
        "ui": 0.0,
        "wait": 0.0,
        "loop": 0.0,
    }
    perf_count = 0

    decision = DecisionMaker(state)
    threat   = ThreatAnalyzer(config.CAMERA_WIDTH, config.CAMERA_HEIGHT)
    decision._auto_engage = args.auto_engage

    if args.no_motor:
        motor = None
        print("[INFO] Motor DISABLED (debug mode)")
    else:
        if args.control_backend == "ultra96-udp":
            motor = Ultra96UdpController(
                host=args.ultra96_host,
                port=args.ultra96_port,
            ).start()
        elif args.control_backend == "fpga-usb":
            motor = FPGAUsbController(
                port=args.fpga_port,
                baud=args.fpga_baud,
            ).start()
        else:
            motor = MotorController(
                port=args.motor_port,
                baud=args.motor_baud,
            ).start()
        if config.MOTOR_ASYNC_ENABLED:
            motor = AsyncMotorController(motor).start()
        time.sleep(0.5)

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
        vision_active = state.is_vision_active(
            hold_sec=config.DRONE_AUDIO_VISION_HOLD_SEC)
        if vision_active:
            state.update_audio_status(
                text="비전추적중",
                score=action.get("confidence", 0.0),
                rms=0.0,
                doa=doa,
                section=section,
                detected=True,
                add_log=True,
            )
            print(
                "\n[AUDIO->MOTOR] ignored: vision active "
                f"state={state.system_state.value} visible={int(drone_visible)} "
                f"vision_active={int(vision_active)} "
                f"hold={config.DRONE_AUDIO_VISION_HOLD_SEC:.2f}s "
                f"doa={doa:.1f}deg"
            )
            return

        state.update_audio_status(
            text="소리방향탐색",
            score=action.get("confidence", 0.0),
            rms=0.0,
            doa=doa,
            section=section,
            detected=True,
            add_log=True,
        )
        print(
            f"\n[AUDIO->MOTOR] search by sound "
            f"state={state.system_state.value} visible={int(drone_visible)} "
            f"doa={doa:.1f}deg section={section}"
        )
        now = time.time()
        if now - last_audio_turn[0] < config.DRONE_AUDIO_TURN_INTERVAL_SEC:
            print("[AUDIO->MOTOR] skipped: audio turn cooldown")
            return
        last_audio_turn[0] = now

        if motor:
            motor.turn_to_doa(doa)
        else:
            print("[AUDIO->MOTOR] motor disabled; DOA turn skipped")

    if args.audio_mode == "drone":
        def _run_audio_pipeline():
            try:
                drone_audio_run(
                    None,
                    args.audio_channels,
                    on_audio_detect,
                    config.DRONE_AUDIO_MODEL,
                    config_path=config.DRONE_AUDIO_CONFIG,
                    status_callback=on_audio_status,
                    threshold=args.audio_threshold,
                    consecutive=args.audio_consecutive,
                    cooldown=config.DRONE_AUDIO_COOLDOWN_SEC,
                    min_rms=config.DRONE_AUDIO_MIN_RMS,
                    doa_offset=args.audio_doa_offset,
                    doa_method=args.audio_doa_method,
                    mic_distance=config.DRONE_AUDIO_MIC_DISTANCE,
                    audio_backend=args.audio_backend,
                    alsa_device=args.audio_alsa_device,
                    highpass_hz=args.audio_highpass_hz,
                    min_prop_ratio=args.audio_min_prop_ratio,
                    verbose=args.audio_verbose,
                )
            except Exception as exc:
                print(f"[AUDIO-WARNING] audio disabled: {exc}")
                state.update_audio_status(
                    "오디오 장치 없음", 0.0, 0.0, None, None, False,
                    add_log=True,
                )

        audio_thread = threading.Thread(
            target=_run_audio_pipeline,
            daemon=True,
        )
        audio_thread.start()
        state.log_event("AUDIO ONLINE")
        print("[AUDIO] ReSpeaker audio detection started before camera/vision")
    else:
        state.update_audio_status("오디오 꺼짐", 0.0, 0.0, None, None, False, add_log=True)

    cam = CameraStream(args.camera)
    if cam.stream is None or not cam.grabbed:
        print("[FATAL] 카메라가 OS에 잡히지 않아 실행을 중단합니다.")
        print("        확인: lsusb / ls -l /dev/video* / v4l2-ctl --list-devices")
        print("        USB 카메라면 데이터 케이블, 포트, 허브 전원을 먼저 확인하세요.")
        cam.stop()
        if motor:
            motor.stop()
        return 2
    cam.start()
    time.sleep(0.2)

    vision_detector = VisionDetector(config.YOLO_MODEL_PATH)
    try:
        print("[VISION] TensorRT warmup after ReSpeaker audio startup ...")
        warmup_frame = cam.read()
        vision_detector.track(warmup_frame, persist=False)
        vision_detector._last_result = None
        vision_detector._last_box_count = 0
        vision_detector._last_infer_ms = 0.0
        print("[VISION] TensorRT warmup complete")
    except Exception as exc:
        print(f"[FATAL] TensorRT warmup failed before system startup: {exc}")
        print("        Close memory-heavy apps or reboot the Jetson, then retry.")
        cam.stop()
        if motor:
            motor.stop()
        return 2
    vision = AsyncVisionWorker(vision_detector).start()
    print("[VISION] Async inference worker enabled")

    laser = LaserController(config.LASER_PIN, enabled=(config.LASER_ENABLED and not args.no_laser))
    spot_detector = LaserSpotDetector()
    tello_land = TelloLandController()

    display_enabled = not args.no_display
    ui = AntiDroneDisplay(state) if display_enabled else None
    display = AsyncDisplayWorker(ui).start() if ui else None
    if display:
        print("[DISPLAY] Async UI worker enabled")
    res_mon = ResourceMonitor().start()
    dataset_recorder = None
    if args.record_dataset or config.DATASET_RECORD_ENABLED:
        dataset_recorder = DroneDatasetRecorder(
            output_dir=args.dataset_dir,
            min_conf=args.dataset_min_conf,
            save_interval_sec=args.dataset_interval,
            save_annotated=(
                config.DATASET_SAVE_ANNOTATED
                and not args.no_dataset_annotated
            ),
        ).start()

    print("[INFO] System Ready. Press ESC to exit.")
    print(f"[INFO] Auto-Engage: {'ON' if args.auto_engage else 'OFF'}")
    print(
        "[INFO] Laser: "
        f"GPIO_BCM={config.LASER_PIN} "
        f"enabled={'OFF' if args.no_laser else 'ON'} "
        f"auto_on_target={'ON' if laser_auto_enabled and not args.no_laser else 'OFF'} "
        "keys: L=auto toggle, O=manual on/off, F=pulse"
    )
    print(
        "[INFO] Tracking tune: "
        f"smooth={config.TARGET_CENTER_SMOOTHING:.2f} "
        f"max_step_px={config.TARGET_MAX_CENTER_STEP_PX:.0f} "
        f"center_deadband={config.TARGET_MOTOR_CENTER_DEAD_BAND_PX:.0f}px "
        f"motor_max_age={config.TRACK_MOTOR_MAX_VISION_AGE_MS:.0f}ms "
        f"motor_max_lag={config.TRACK_MOTOR_MAX_VISION_LAG_FRAMES}f "
        f"jump_hold={config.TRACK_MOTOR_JUMP_HOLD_PX:.0f}px "
        f"motor_deadzone={config.MOTOR_DEADZONE_PX}px "
        f"slow_zone={config.MOTOR_SLOW_ZONE_PX}px "
        f"motor_max_step={config.MOTOR_MAX_STEP} "
        f"motor_min_conf={config.TRACK_MOTOR_MIN_CONF:.2f} "
        f"track_in_scanning={int(config.TRACK_MOTOR_IN_SCANNING)} "
        f"direct_follow={int(config.TRACK_MOTOR_DIRECT_FOLLOW)} "
        f"direct_max_age={config.TRACK_MOTOR_DIRECT_MAX_AGE_MS:.0f}ms "
        f"motor_interval={config.MOTOR_CONTROL_INTERVAL_SEC:.3f}s"
    )
    print(
        "[INFO] Display tune: "
        f"hud_interval={config.UI_RENDER_INTERVAL_FRAMES} "
        f"camera_every_frame={int(config.UI_CAMERA_EVERY_FRAME)}"
    )
    if args.auto_engage:
        print("[INFO] Auto-Engage state trigger is disabled; press F to fire.")
    if args.no_laser:
        print("[INFO] No-laser simulation mode: F shows a center red dot and simulates neutralization only.")
    state.log_event("SYSTEM ONLINE")

    def _transition_after_miss():
        if target_bbox is None:
            state.transition(SystemState.SCANNING)
            return
        if (threat_info
                and threat_info.get("lock_duration", 0.0) >= config.LOCK_HOLD_SECONDS
                and threat_info.get("aim_accuracy", 0.0) >= config.LOCK_AIM_THRESHOLD):
            state.transition(SystemState.LOCKED)
        else:
            state.transition(SystemState.TRACKING)

    def _start_fire_sequence(baseline_frame, baseline_bbox):
        nonlocal fire_active, fire_started_at, fire_hit_frames, fire_land_sent
        nonlocal fire_last_result, fire_baseline_frame, last_fire_log
        nonlocal fire_simulated, fire_sim_hit, fire_sim_spot_center
        fire_active = True
        fire_started_at = time.time()
        fire_hit_frames = 0
        fire_land_sent = False
        fire_last_result = None
        fire_simulated = bool(args.no_laser)
        fire_sim_hit = False
        fire_sim_spot_center = None
        fire_baseline_frame = (
            None if fire_simulated
            else baseline_frame.copy() if baseline_bbox is not None
            else None
        )
        last_fire_log = 0.0
        if fire_simulated:
            h, w = baseline_frame.shape[:2]
            fire_sim_spot_center = (w // 2, h // 2)
            print(f"[FIRE] NO-LASER SIM DOT center={fire_sim_spot_center}")
        else:
            laser.fire(config.LASER_PULSE_DURATION_SEC)
        state.transition(SystemState.ENGAGED)
        state.total_engagements += 1
        state.log_event("NO-LASER SIM FIRE" if fire_simulated else "LASER PULSE")

    try:
        while True:
            loop_perf_start = time.perf_counter()
            perf_mark = loop_perf_start
            frame_count += 1
            frame = cam.read()
            if frame is None:
                continue
            frame_h, frame_w = frame.shape[:2]
            threat.set_frame_size(frame_w, frame_h)
            perf_frame = time.perf_counter() - perf_mark
            perf_mark = time.perf_counter()

            # ── 드론 탐지 + 추적 ──────────────────────────────────
            vision.submit(frame, frame_count)
            latest_vision = vision.latest(last_vision_frame_id)
            perf_vision = time.perf_counter() - perf_mark
            perf_mark = time.perf_counter()

            if latest_vision is not None:
                last_vision_frame_id, res, last_vision_result_time = latest_vision
                vision_result_age_ms = max(
                    0.0, (time.time() - last_vision_result_time) * 1000.0)
                vision_frame_lag = max(0, frame_count - last_vision_frame_id)
                drone_ids, drone_visible, bboxes = decision.process_tracking(frame, res)
                state.update_vision_status(drone_visible)

                # ── 위협 분석 ─────────────────────────────────────
                target_drone = None
                target_bbox = None
                target_conf = 0.0
                if drone_visible:
                    for b in bboxes:
                        if b.get("is_target"):
                            target_drone = b
                            target_bbox = b["box"]
                            target_conf = float(b.get("conf", 0.0))
                            break

                target_conf_ok = target_conf >= config.TRACK_MOTOR_MIN_CONF
                motor_hold_reason = "none"
                if target_bbox is not None:
                    threat_info = threat.update(target_bbox)
                    raw_cx = (target_bbox[0] + target_bbox[2]) // 2
                    raw_cy = (target_bbox[1] + target_bbox[3]) // 2
                    raw_target_center = (int(raw_cx), int(raw_cy))
                    if last_raw_target_center is None:
                        target_jump_px = 0.0
                    else:
                        target_jump_px = float(np.hypot(
                            raw_target_center[0] - last_raw_target_center[0],
                            raw_target_center[1] - last_raw_target_center[1],
                        ))
                    last_raw_target_center = raw_target_center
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
                    candidate_motor_center = (
                        int(round(smooth_target_center[0])),
                        int(round(smooth_target_center[1])),
                    )
                    prev_motor_target_center = last_motor_target_center
                    if prev_motor_target_center is not None:
                        mdx = candidate_motor_center[0] - last_motor_target_center[0]
                        mdy = candidate_motor_center[1] - last_motor_target_center[1]
                        if (float(np.hypot(mdx, mdy))
                                < float(config.TARGET_MOTOR_CENTER_DEAD_BAND_PX)):
                            candidate_motor_center = last_motor_target_center
                    jump_hold_px = float(config.TRACK_MOTOR_JUMP_HOLD_PX)
                    if (prev_motor_target_center is not None
                            and target_jump_px > jump_hold_px):
                        confirm_px = float(config.TRACK_MOTOR_JUMP_CONFIRM_PX)
                        confirmed_jump = (
                            pending_jump_center is not None
                            and float(np.hypot(
                                raw_target_center[0] - pending_jump_center[0],
                                raw_target_center[1] - pending_jump_center[1],
                            )) <= confirm_px
                        )
                        if confirmed_jump:
                            pending_jump_center = None
                        else:
                            pending_jump_center = raw_target_center
                            candidate_motor_center = prev_motor_target_center
                            smooth_target_center = (
                                float(prev_motor_target_center[0]),
                                float(prev_motor_target_center[1]),
                            )
                            motor_hold_reason = f"jump:{target_jump_px:.0f}"
                    else:
                        pending_jump_center = None
                    motor_target_center = candidate_motor_center
                    last_motor_target_center = candidate_motor_center
                else:
                    threat_info = None
                    raw_target_center = None
                    last_raw_target_center = None
                    pending_jump_center = None
                    target_jump_px = 0.0
                    motor_target_center = None
                    last_motor_target_center = None
                    target_step_limited = False
                    smooth_target_center = None
                    motor_hold_reason = "no_target"
                    # SCANNING 복귀 시 칼만 필터 리셋 (이전 오탐 위치 기억 방지)
                    if state.system_state == SystemState.SCANNING:
                        threat.reset()

                # ── 교전 프로토콜 상태 전환 ──────────────────────
                decision.update_engagement_state(drone_visible, threat_info)
            elif last_vision_result_time > 0.0:
                vision_result_age_ms = max(
                    0.0, (time.time() - last_vision_result_time) * 1000.0)
                vision_frame_lag = max(0, frame_count - last_vision_frame_id)

            sys_state = state.system_state
            motor_decision_state = sys_state
            perf_decision = time.perf_counter() - perf_mark
            perf_mark = time.perf_counter()

            # ── 모터 자동 추적 ────────────────────────────────────
            # 드론이 실제로 보일 때만 모터 이동 (예측 추적 제거 = 오탐 루프 방지)
            auto_control_active = False
            loop_time = time.time()
            vision_target_fresh = (
                last_vision_result_time > 0.0
                and loop_time - last_vision_result_time
                <= max(0.05, float(config.TRACK_MOTOR_MAX_VISION_AGE_MS) / 1000.0)
                and vision_frame_lag <= int(config.TRACK_MOTOR_MAX_VISION_LAG_FRAMES)
            )
            direct_follow_enabled = bool(config.TRACK_MOTOR_DIRECT_FOLLOW)
            direct_target_fresh = (
                last_vision_result_time > 0.0
                and loop_time - last_vision_result_time
                <= max(0.05, float(config.TRACK_MOTOR_DIRECT_MAX_AGE_MS) / 1000.0)
            )
            motor_vision_allows_tracking = (
                direct_target_fresh if direct_follow_enabled else vision_target_fresh
            )
            motor_follow_mode = "direct" if direct_follow_enabled else "state"
            if not motor_vision_allows_tracking and target_bbox is not None:
                motor_hold_reason = (
                    f"stale:{vision_result_age_ms:.0f}ms/{vision_frame_lag}f"
                )
            motor_state_allows_tracking = (
                motor_decision_state != SystemState.NEUTRALIZED
                and (
                    direct_follow_enabled
                    or
                    config.TRACK_MOTOR_IN_SCANNING
                    or motor_decision_state != SystemState.SCANNING
                )
            )
            if target_bbox is not None and not target_conf_ok:
                motor_hold_reason = f"conf:{target_conf:.2f}"
            elif target_bbox is not None and not motor_state_allows_tracking:
                motor_hold_reason = f"state:{motor_decision_state.value}"
            if (motor and target_bbox is not None
                    and motor_target_center is not None
                    and motor_vision_allows_tracking
                    and target_conf_ok
                    and loop_time >= manual_override_until
                    and motor_state_allows_tracking):
                auto_control_active = True
                cx, cy = motor_target_center
                if hasattr(motor, "submit_target"):
                    motor_info = motor.submit_target(
                        cx, cy, frame_w, frame_h, frame_count)
                    last_motor_control_time = loop_time
                elif (loop_time - last_motor_control_time
                        >= config.MOTOR_CONTROL_INTERVAL_SEC):
                    last_motor_control_time = loop_time
                    motor_info = motor.control(cx, cy, frame_w, frame_h)
                else:
                    motor_info = motor.last_telemetry
            else:
                if motor and hasattr(motor, "clear_target"):
                    motor_info = motor.clear_target()
                else:
                    motor_info = motor.last_telemetry if motor else None
            perf_motor = time.perf_counter() - perf_mark
            perf_mark = time.perf_counter()

            laser_target_active = (
                laser_auto_enabled
                and not args.no_laser
                and target_bbox is not None
                and target_conf_ok
                and motor_vision_allows_tracking
            )
            laser_forced_active = laser_manual_forced and not args.no_laser
            if fire_active and not laser_target_active:
                fire_active = False
                fire_hit_frames = 0
                fire_land_sent = False
                fire_baseline_frame = None
                fire_simulated = False
                fire_sim_hit = False
                fire_sim_spot_center = None
                laser.cease_fire()
                state.log_event("LASER OFF: TARGET LOST")
            elif not fire_active:
                laser.set_active(
                    laser_forced_active or laser_target_active,
                    reason="manual" if laser_forced_active else "vision-target",
                )

            # ── 시스템 상태에 따른 액션 (레이저는 하드웨어에서 처리) ──
            if sys_state == SystemState.ENGAGED:
                if target_bbox is not None:
                    tcx = (target_bbox[0] + target_bbox[2]) // 2
                    tcy = (target_bbox[1] + target_bbox[3]) // 2
                    if display:
                        display.start_fire_animation(tcx, tcy)

            # ── F 키 발사 세션 중 레이저 점 피격 판정 ───────────────
            if fire_active:
                fire_last_result = None
                physical_fire_sequence = not fire_simulated
                if fire_simulated:
                    if fire_sim_spot_center is None:
                        h, w = frame.shape[:2]
                        fire_sim_spot_center = (w // 2, h // 2)
                    sx, sy = fire_sim_spot_center
                    if target_bbox is not None and not fire_land_sent:
                        x1, y1, x2, y2 = target_bbox
                        if x1 <= sx <= x2 and y1 <= sy <= y2:
                            fire_land_sent = True
                            fire_sim_hit = True
                            print("[FIRE] NO-LASER SIM HIT CONFIRMED")
                            state.log_event("SIM HIT CONFIRMED")
                            state.transition(SystemState.NEUTRALIZED)
                            state.total_neutralized += 1
                    if time.time() - fire_started_at >= config.NO_LASER_SIM_DOT_DURATION_SEC:
                        if not fire_sim_hit:
                            print("[FIRE] NO-LASER SIM MISS")
                            state.log_event("SIM MISS")
                            _transition_after_miss()
                        fire_active = False
                        fire_simulated = False
                        fire_sim_hit = False
                        fire_sim_spot_center = None
                elif physical_fire_sequence and target_bbox is not None and fire_baseline_frame is not None:
                    fire_last_result = spot_detector.detect_new_spot(
                        frame, target_bbox, fire_baseline_frame
                    )
                    if fire_last_result.hit_detected:
                        fire_hit_frames += 1
                        now = time.time()
                        if now - last_fire_log >= 0.25:
                            last_fire_log = now
                            print(
                                "[FIRE] laser_spot "
                                f"center={fire_last_result.spot_center} "
                                f"area={fire_last_result.spot_area} "
                                f"frames={fire_hit_frames}/{config.LASER_HIT_REQUIRED_FRAMES}"
                            )
                    else:
                        fire_hit_frames = 0
                elif physical_fire_sequence:
                    fire_hit_frames = 0

                if (physical_fire_sequence
                        and fire_hit_frames >= config.LASER_HIT_REQUIRED_FRAMES
                        and not fire_land_sent):
                    fire_land_sent = True
                    fire_active = False
                    laser.cease_fire()
                    fire_baseline_frame = None
                    print("[FIRE] HIT CONFIRMED")
                    state.log_event("HIT CONFIRMED")
                    tello_land.land()
                    state.log_event("LAND SENT")
                    state.transition(SystemState.NEUTRALIZED)
                    state.total_neutralized += 1
                elif (physical_fire_sequence
                        and time.time() - fire_started_at >= config.LASER_HIT_DETECTION_WINDOW_SEC):
                    fire_active = False
                    laser.cease_fire()
                    fire_baseline_frame = None
                    print("[FIRE] MISS / NO LASER HIT")
                    state.log_event("MISS / NO LASER HIT")
                    _transition_after_miss()
                elif physical_fire_sequence:
                    laser.tick(config.LASER_PULSE_DURATION_SEC)
            sys_state = state.system_state
            perf_fire = time.perf_counter() - perf_mark
            perf_mark = time.perf_counter()

            # ── UI 버튼 처리 ──────────────────────────────────────
            raw_key, key, clicked = (
                display.get_input() if display else (-1, 255, None)
            )
            if clicked == "LASER_AUTO":
                if args.no_laser:
                    print("[LASER] auto button ignored (--no-laser)")
                else:
                    laser_auto_enabled = not laser_auto_enabled
                    if not laser_auto_enabled and not laser_manual_forced:
                        laser.set_active(False, reason="auto-disabled")
                    state.log_event(
                        f"LASER AUTO {'ON' if laser_auto_enabled else 'OFF'} [UI]"
                    )
                    print(f"[LASER] auto_on_target={'ON' if laser_auto_enabled else 'OFF'}")
            elif clicked == "LASER_MANUAL":
                if args.no_laser:
                    print("[LASER] manual button ignored (--no-laser)")
                else:
                    laser_manual_forced = not laser_manual_forced
                    laser.set_active(laser_manual_forced, reason="manual-button")
                    state.log_event(
                        f"LASER MANUAL {'ON' if laser_manual_forced else 'OFF'} [UI]"
                    )
            elif clicked == "RESET":
                decision.reset()
                threat.reset()
                fire_active = False
                fire_hit_frames = 0
                fire_land_sent = False
                fire_baseline_frame = None
                fire_simulated = False
                fire_sim_hit = False
                fire_sim_spot_center = None
                laser_manual_forced = False
                laser.cease_fire()
                smooth_target_center = None
                last_motor_target_center = None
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
                target = target_drone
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
                        f"motor_state={motor_decision_state.value} "
                        f"frame=({frame_w}x{frame_h}) "
                        f"model={vision._model_name} infer={vision._last_infer_ms:.1f}ms "
                        f"skip={int(vision._last_track_was_skipped)} boxes={vision._last_box_count} "
                        f"id={target.get('id', -1)} conf={target.get('conf', 0.0):.2f} "
                        f"reject={getattr(decision, 'last_reject_reason', '') or 'none'} "
                        f"bbox=({x1},{y1},{x2-x1},{y2-y1}) "
                        f"center=({tcx},{tcy}) dcenter=({dx},{dy}) "
                        f"raw=({raw_target_center[0] if raw_target_center else tcx},"
                        f"{raw_target_center[1] if raw_target_center else tcy}) "
                        f"jump={target_jump_px:.1f}px "
                        f"motor_center=({motor_target_center[0] if motor_target_center else tcx},"
                        f"{motor_target_center[1] if motor_target_center else tcy}) "
                        f"smooth=({int(round(smooth_target_center[0])) if smooth_target_center else tcx},"
                        f"{int(round(smooth_target_center[1])) if smooth_target_center else tcy}) "
                        f"step_limit={int(target_step_limited)} "
                        f"hold_reason={motor_hold_reason} "
                        f"follow={motor_follow_mode} "
                        f"confok={int(target_conf_ok)} "
                        f"auto={int(auto_control_active)} "
                        f"err=({log_err_x},{log_err_y}) "
                        f"vision_age={vision_result_age_ms:.1f}ms "
                        f"vision_lag={vision_frame_lag} "
                        f"aim={aim:.1f} lock={lock:.2f}s "
                        f"motor_ready={int(bool(m.get('ready', False)))} "
                        f"cmd=({log_cmd_x:.1f},{log_cmd_y:.1f}) "
                        f"step=({int(m.get('step_x', 0) or 0)},{int(m.get('step_y', 0) or 0)}) "
                        f"goal=({m.get('pan', 0)},{m.get('tilt', 0)}) "
                        f"goal_sent={int(bool(m.get('goal_sent', False)))} "
                        f"link={m.get('link_status', '')} "
                        f"sat=({int(bool(m.get('cmd_sat_x', False)))},{int(bool(m.get('cmd_sat_y', False)))}) "
                        f"lim=({int(bool(m.get('pan_limited', False)))},{int(bool(m.get('tilt_limited', False)))}) "
                        f"hold=({int(bool(m.get('held_x', False)))},{int(bool(m.get('held_y', False)))}) "
                        f"motor_mode={m.get('mode', 'sync')} "
                        f"motor_ms={float(m.get('motor_ms', 0.0)):.1f} "
                        f"target_age={float(m.get('target_age_ms', 0.0)):.1f}ms "
                        f"target_frame={int(m.get('target_frame', 0) or 0)} "
                        f"submit_frame={int(m.get('submit_frame', 0) or 0)} "
                        f"target_active={int(m.get('target_active', 0) or 0)} "
                        f"async=({int(m.get('async_submitted', 0) or 0)},"
                        f"{int(m.get('async_processed', 0) or 0)},"
                        f"{int(m.get('async_dropped', 0) or 0)},"
                        f"{int(m.get('async_pending', 0) or 0)})"
                    )
                else:
                    m = motor_info or {}
                    last_target_center = None
                    print(
                        "[TRACK] "
                        f"f={frame_count} fps={fps} state={sys_state.value} "
                        f"motor_state={motor_decision_state.value} "
                        f"frame=({frame_w}x{frame_h}) "
                        f"model={vision._model_name} infer={vision._last_infer_ms:.1f}ms "
                        f"skip={int(vision._last_track_was_skipped)} boxes={vision._last_box_count} "
                        f"visible=0 absent={decision._drone_absent_frames} "
                        f"reject={getattr(decision, 'last_reject_reason', '') or 'none'} "
                        f"vision_age={vision_result_age_ms:.1f}ms "
                        f"vision_lag={vision_frame_lag} "
                        f"goal=({m.get('pan', 0)},{m.get('tilt', 0)}) "
                        f"lim=({int(bool(m.get('pan_limited', False)))},{int(bool(m.get('tilt_limited', False)))}) "
                        f"motor_mode={m.get('mode', 'sync')} "
                        f"motor_ms={float(m.get('motor_ms', 0.0)):.1f} "
                        f"target_age={float(m.get('target_age_ms', 0.0)):.1f}ms "
                        f"target_active={int(m.get('target_active', 0) or 0)} "
                        f"async=({int(m.get('async_submitted', 0) or 0)},"
                        f"{int(m.get('async_processed', 0) or 0)},"
                        f"{int(m.get('async_dropped', 0) or 0)},"
                        f"{int(m.get('async_pending', 0) or 0)})"
                    )

            if dataset_recorder is not None:
                dataset_recorder.record(
                    frame,
                    target_drone,
                    frame_count,
                    telemetry=motor_info,
                    threat_info=threat_info,
                )
            perf_dataset = time.perf_counter() - perf_mark
            perf_mark = time.perf_counter()

            render_ui_this_frame = (
                display_enabled and display
                and frame_count % max(1, config.UI_RENDER_INTERVAL_FRAMES) == 0
            )
            display_frame_this_loop = bool(
                display_enabled and display
                and (render_ui_this_frame or config.UI_CAMERA_EVERY_FRAME)
            )
            if display_frame_this_loop:
                fire_status = {
                    "active": fire_active,
                    "simulated": fire_simulated,
                    "sim_hit": fire_sim_hit,
                    "spot_center": (
                        fire_sim_spot_center if fire_simulated else
                        fire_last_result.spot_center
                        if fire_last_result and fire_last_result.hit_detected
                        else None
                    ),
                    "spot_area": (
                        fire_last_result.spot_area
                        if fire_last_result and fire_last_result.hit_detected
                        else 0
                    ),
                    "hit_frames": fire_hit_frames,
                    "laser_available": not args.no_laser,
                    "laser_auto_enabled": laser_auto_enabled,
                    "laser_manual_forced": laser_manual_forced,
                    "laser_output": bool(laser.active and not args.no_laser),
                }
                display.submit(
                    frame, bboxes, threat_info, decision, fire_status,
                    motor_info, render_ui_this_frame,
                )
            perf_ui = time.perf_counter() - perf_mark
            perf_mark = time.perf_counter()

            # ── 키보드 입력 ───────────────────────────────────────
            if not display_enabled:
                time.sleep(0.001)
            perf_wait = time.perf_counter() - perf_mark
            if key == 27:  # ESC
                break
            elif key == ord('r'):  # 리셋
                decision.reset()
                threat.reset()
                fire_active = False
                fire_hit_frames = 0
                fire_land_sent = False
                fire_baseline_frame = None
                fire_simulated = False
                fire_sim_hit = False
                fire_sim_spot_center = None
                laser_manual_forced = False
                laser.cease_fire()
                smooth_target_center = None
                last_motor_target_center = None
                motor_target_center = None
                target_step_limited = False
                if motor:
                    motor.center()
                state.log_event("RESET [KEY]")
            elif key in (ord('f'), ord('F')):
                _start_fire_sequence(frame, target_bbox)
            elif key in (ord('l'), ord('L')):
                if args.no_laser:
                    print("[LASER] auto toggle ignored (--no-laser)")
                else:
                    laser_auto_enabled = not laser_auto_enabled
                    if not laser_auto_enabled and not laser_manual_forced:
                        laser.set_active(False, reason="auto-disabled")
                    state.log_event(
                        f"LASER AUTO {'ON' if laser_auto_enabled else 'OFF'} [KEY]"
                    )
                    print(f"[LASER] auto_on_target={'ON' if laser_auto_enabled else 'OFF'}")
            elif key in (ord('o'), ord('O')):
                if args.no_laser:
                    print("[LASER] manual toggle ignored (--no-laser)")
                else:
                    laser_manual_forced = not laser_manual_forced
                    laser.set_active(laser_manual_forced, reason="manual-toggle")
                    state.log_event(
                        f"LASER MANUAL {'ON' if laser_manual_forced else 'OFF'} [KEY]"
                    )
            elif key in (ord('v'), ord('V')):
                if dataset_recorder and dataset_recorder.approve_latest():
                    print(f"[DATASET] approved latest {dataset_recorder.status()}")
                else:
                    print("[DATASET] no pending sample to approve")
            elif key in (ord('x'), ord('X')):
                if dataset_recorder and dataset_recorder.reject_latest():
                    print(f"[DATASET] rejected latest {dataset_recorder.status()}")
                else:
                    print("[DATASET] no pending sample to reject")
            elif key in (ord('m'), ord('M')):
                if dataset_recorder:
                    path = dataset_recorder.record_missed(frame, frame_count)
                    print(f"[DATASET] missed frame saved: {path}")
                else:
                    print("[DATASET] recorder is not enabled")

            # 수동 모터 조작 (WASD, Q/E는 기존 좌우 조작 호환)
            if motor:
                manual = None
                if key in (ord('w'), ord('W')) or raw_key == 2490368:
                    manual = ("W", 0, 40)
                elif key in (ord('s'), ord('S')) or raw_key == 2621440:
                    manual = ("S", 0, -40)
                elif key in (ord('a'), ord('A'), ord('q'), ord('Q')) or raw_key == 2424832:
                    manual = ("A", -40, 0)
                elif key in (ord('d'), ord('D'), ord('e'), ord('E')) or raw_key == 2555904:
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

            target_loop_dt = 1.0 / max(float(config.CAMERA_FPS), 1.0)
            loop_elapsed = time.perf_counter() - loop_perf_start
            if loop_elapsed < target_loop_dt:
                time.sleep(target_loop_dt - loop_elapsed)

            if args.perf_log:
                perf_loop = time.perf_counter() - loop_perf_start
                perf_sum["frame"] += perf_frame
                perf_sum["vision"] += perf_vision
                perf_sum["decision"] += perf_decision
                perf_sum["motor"] += perf_motor
                perf_sum["fire"] += perf_fire
                perf_sum["dataset"] += perf_dataset
                perf_sum["ui"] += perf_ui
                perf_sum["wait"] += perf_wait
                perf_sum["loop"] += perf_loop
                perf_count += 1
                now_perf = time.time()
                if (now_perf - last_perf_log
                        >= config.PERF_LOG_INTERVAL_SEC and perf_count > 0):
                    scale = 1000.0 / perf_count
                    print(
                        "[PERF] "
                        f"fps_est={perf_count / max(now_perf - last_perf_log, 1e-6):.1f} "
                        f"loop={perf_sum['loop'] * scale:.1f}ms "
                        f"frame={perf_sum['frame'] * scale:.1f} "
                        f"vision={perf_sum['vision'] * scale:.1f} "
                        f"decision={perf_sum['decision'] * scale:.1f} "
                        f"motor={perf_sum['motor'] * scale:.1f} "
                        f"fire={perf_sum['fire'] * scale:.1f} "
                        f"dataset={perf_sum['dataset'] * scale:.1f} "
                        f"ui={perf_sum['ui'] * scale:.1f} "
                        f"ui_draw={(display.last_draw_ms if display else 0.0):.1f} "
                        f"wait={perf_sum['wait'] * scale:.1f} "
                        f"motor_actual={float((motor_info or {}).get('motor_ms', 0.0)):.1f} "
                        f"target_age={float((motor_info or {}).get('target_age_ms', 0.0)):.1f} "
                        f"target_active={int((motor_info or {}).get('target_active', 0) or 0)} "
                        f"async=({int((motor_info or {}).get('async_submitted', 0) or 0)},"
                        f"{int((motor_info or {}).get('async_processed', 0) or 0)},"
                        f"{int((motor_info or {}).get('async_dropped', 0) or 0)},"
                        f"{int((motor_info or {}).get('async_pending', 0) or 0)})"
                    )
                    last_perf_log = now_perf
                    for key_name in perf_sum:
                        perf_sum[key_name] = 0.0
                    perf_count = 0

    except KeyboardInterrupt:
        print("[INFO] Ctrl+C received.")
    finally:
        print("[INFO] 시스템 종료 중...")
        if display:
            display.stop()
        vision.stop()
        cam.stop()
        laser.cleanup()
        tello_land.close()
        if motor:
            motor.stop()
        res_mon.stop()
        if display_enabled:
            try:
                cv2.destroyAllWindows()
            except cv2.error as e:
                print(f"[WARN] destroyAllWindows skipped: {e}")
        if dataset_recorder is not None:
            print(f"[DATASET] Summary: {dataset_recorder.status()}")
        print("[INFO] 종료 완료")


if __name__ == "__main__":
    main()
