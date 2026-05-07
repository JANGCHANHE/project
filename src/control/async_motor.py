import threading
import time

import src.config as config


class AsyncMotorController:
    """Non-blocking latest-target wrapper around a MotorController.

    The vision loop submits the newest target only. The worker thread owns the
    blocking Dynamixel writes, so stale target positions cannot pile up.
    """

    def __init__(self, motor):
        self._motor = motor
        self._call_lock = threading.RLock()
        self._target_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._latest_target = None
        self._latest_seq = 0
        self._processed_seq = 0
        self._last_control_time = 0.0
        self._stats = {
            "submitted": 0,
            "processed": 0,
            "dropped": 0,
            "cleared": 0,
        }
        self._last_telemetry = dict(getattr(motor, "last_telemetry", {}))
        self._last_telemetry.update({
            "mode": "async",
            "motor_ms": 0.0,
            "target_age_ms": 0.0,
            "target_seq": 0,
            "target_frame": 0,
            "async_submitted": 0,
            "async_processed": 0,
            "async_dropped": 0,
            "async_pending": 0,
            "target_active": 0,
        })

    @property
    def ready(self):
        return bool(getattr(self._motor, "ready", False))

    @property
    def last_telemetry(self):
        with self._target_lock:
            return dict(self._last_telemetry)

    def start(self):
        print(
            "[INFO] Async motor control enabled "
            f"interval={config.MOTOR_CONTROL_INTERVAL_SEC:.3f}s "
            f"max_age={config.MOTOR_TARGET_MAX_AGE_SEC:.3f}s"
        )
        self._thread.start()
        return self

    def submit_target(self, cx, cy, frame_w, frame_h, frame_id=0):
        now = time.time()
        with self._target_lock:
            self._latest_seq += 1
            self._latest_target = {
                "seq": self._latest_seq,
                "cx": int(cx),
                "cy": int(cy),
                "frame_w": int(frame_w),
                "frame_h": int(frame_h),
                "frame_id": int(frame_id),
                "submitted_at": now,
            }
            self._stats["submitted"] += 1
            self._last_telemetry["async_submitted"] = self._stats["submitted"]
            self._last_telemetry["async_pending"] = 1
            self._last_telemetry["target_active"] = 1
            self._last_telemetry["submit_frame"] = int(frame_id)
            self._last_telemetry["submit_age_ms"] = 0.0
            self._last_telemetry["submit_cx"] = int(cx)
            self._last_telemetry["submit_cy"] = int(cy)
            return dict(self._last_telemetry)

    def clear_target(self):
        with self._target_lock:
            if self._latest_target is not None:
                self._stats["cleared"] += 1
            self._latest_target = None
            self._last_telemetry["async_pending"] = 0
            self._last_telemetry["async_cleared"] = self._stats["cleared"]
            self._last_telemetry["target_active"] = 0
            self._last_telemetry["target_age_ms"] = 0.0
            self._last_telemetry["target_frame"] = 0
            self._last_telemetry["submit_frame"] = 0
            return dict(self._last_telemetry)

    def _snapshot_target(self):
        with self._target_lock:
            if self._latest_target is None:
                return None
            return dict(self._latest_target)

    def _update_telemetry(self, telemetry, target, motor_ms, age_ms):
        with self._target_lock:
            merged = dict(telemetry or {})
            merged.update({
                "mode": "async",
                "motor_ms": float(motor_ms),
                "target_age_ms": float(age_ms),
                "target_seq": int(target["seq"]),
                "target_frame": int(target["frame_id"]),
                "async_submitted": self._stats["submitted"],
                "async_processed": self._stats["processed"],
                "async_dropped": self._stats["dropped"],
                "async_pending": int(
                    self._latest_target is not None
                    and self._latest_target.get("seq") != target["seq"]
                ),
                "target_active": 1,
            })
            self._last_telemetry = merged

    def _drop_stale_target(self, target, age_ms):
        with self._target_lock:
            if (self._latest_target is not None
                    and self._latest_target.get("seq") == target["seq"]):
                self._latest_target = None
            self._stats["dropped"] += 1
            self._last_telemetry.update({
                "mode": "async",
                "target_age_ms": float(age_ms),
                "target_seq": int(target["seq"]),
                "target_frame": int(target["frame_id"]),
                "async_dropped": self._stats["dropped"],
                "async_pending": 0,
                "target_active": 0,
            })

    def _run(self):
        interval = max(0.001, float(config.MOTOR_CONTROL_INTERVAL_SEC))
        max_age_ms = max(1.0, float(config.MOTOR_TARGET_MAX_AGE_SEC) * 1000.0)
        while not self._stop_event.is_set():
            target = self._snapshot_target()
            if target is None:
                self._stop_event.wait(0.003)
                continue

            now = time.time()
            elapsed = now - self._last_control_time
            if elapsed < interval:
                self._stop_event.wait(min(interval - elapsed, 0.005))
                continue

            age_ms = (now - target["submitted_at"]) * 1000.0
            if age_ms > max_age_ms:
                self._drop_stale_target(target, age_ms)
                continue

            control_started_at = time.time()
            started = time.perf_counter()
            with self._call_lock:
                telemetry = self._motor.control(
                    target["cx"],
                    target["cy"],
                    target["frame_w"],
                    target["frame_h"],
                )
            motor_ms = (time.perf_counter() - started) * 1000.0
            self._last_control_time = control_started_at
            with self._target_lock:
                self._processed_seq = target["seq"]
                self._stats["processed"] += 1
                if (self._latest_target is not None
                        and self._latest_target.get("seq") == target["seq"]):
                    self._latest_target = None
            self._update_telemetry(telemetry, target, motor_ms, age_ms)

    def read_status(self):
        with self._call_lock:
            telemetry = self._motor.read_status()
        with self._target_lock:
            self._last_telemetry.update(telemetry or {})
            return dict(self._last_telemetry)

    def turn_to_doa(self, doa):
        self.clear_target()
        with self._call_lock:
            telemetry = self._motor.turn_to_doa(doa)
        with self._target_lock:
            self._last_telemetry.update(telemetry or {})
            self._last_telemetry["mode"] = "async"
            return dict(self._last_telemetry)

    def manual_move(self, dx, dy):
        self.clear_target()
        with self._call_lock:
            telemetry = self._motor.manual_move(dx, dy)
        with self._target_lock:
            self._last_telemetry.update(telemetry or {})
            self._last_telemetry["mode"] = "async"
            return dict(self._last_telemetry)

    def center(self):
        self.clear_target()
        with self._call_lock:
            result = self._motor.center()
            telemetry = getattr(self._motor, "last_telemetry", {})
        with self._target_lock:
            self._last_telemetry.update(telemetry or {})
            self._last_telemetry["mode"] = "async"
        return result

    def stop(self):
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        with self._call_lock:
            return self._motor.stop()
