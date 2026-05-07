import socket
import time

import src.config as config


class Ultra96UdpController:
    """Jetson-side UDP goal sender for the Ultra96 Dynamixel bridge."""

    def __init__(self, host=None, port=None):
        self.host = host or config.ULTRA96_HOST
        self.port = int(port or config.ULTRA96_PORT)
        self.sock = None
        self.ready = False

        self.cur_pan = 2048
        self.cur_tilt = 2772
        self.last_err_x = 0
        self.last_err_y = 0
        self.last_cmd_x = 0.0
        self.last_cmd_y = 0.0

        self._last_sent_pan = None
        self._last_sent_tilt = None
        self._last_send_time = 0.0
        self._last_ping_time = 0.0
        self._last_rx_time = 0.0
        self._last_link_error_time = 0.0
        self._last_no_reply_log = 0.0
        self._tx_interval = 1.0 / max(1.0, float(config.ULTRA96_TX_HZ))
        self._min_delta = max(0, int(config.ULTRA96_MIN_TICK_DELTA))

        self.last_telemetry = {
            "ready": False,
            "backend": "ultra96-udp",
            "host": self.host,
            "port": self.port,
            "err_x": 0,
            "err_y": 0,
            "cmd_x": 0.0,
            "cmd_y": 0.0,
            "pan": self.cur_pan,
            "tilt": self.cur_tilt,
            "present_pan": None,
            "present_tilt": None,
            "link_status": "not-started",
            "last_rx_age_ms": None,
            "last_send_ok": False,
            "last_goal_sent": None,
        }

    def start(self):
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setblocking(False)
            self.sock.connect((self.host, self.port))
            self.ready = True
            self._send_line("PING", force=True)
            pong = None
            deadline = time.time() + 0.35
            while time.time() < deadline:
                pong = self._poll_reply()
                if pong:
                    break
                time.sleep(0.01)
            self._send_goal(self.cur_pan, self.cur_tilt, force=True)
            link_status = f"udp->{self.host}:{self.port}"
            if pong:
                link_status = f"{link_status} reply={pong}"
            else:
                link_status = f"{link_status} no-pong"
            self.last_telemetry.update({
                "ready": bool(pong),
                "link_status": link_status,
            })
            print(
                f"[ULTRA96] UDP motor link {self.host}:{self.port} "
                f"tx={1.0 / self._tx_interval:.0f}Hz"
            )
            if not pong:
                print(
                    "[WARN] Ultra96 UDP server did not reply to PING. "
                    "Start tools/ultra96_dynamixel_server.py on Ultra96 PS."
                )
                self.ready = False
        except OSError as exc:
            self.ready = False
            self.last_telemetry.update({
                "ready": False,
                "link_status": f"open-failed:{exc}",
            })
            print(f"[WARN] Ultra96 UDP init failed: {exc}")
        return self

    def _clamp_pan(self, value):
        return max(config.PAN_MIN, min(config.PAN_MAX, int(value)))

    def _clamp_tilt(self, value):
        return max(config.TILT_MIN, min(config.TILT_MAX, int(value)))

    def _send_line(self, line, force=False):
        if not self.ready or self.sock is None:
            return False
        now = time.monotonic()
        if not force and now - self._last_send_time < self._tx_interval:
            return False
        try:
            self.sock.send((line.rstrip() + "\n").encode("ascii"))
            self._last_send_time = now
            self.last_telemetry["last_send_ok"] = True
            self.last_telemetry["last_tx"] = line.rstrip()
            return True
        except OSError as exc:
            if time.time() - self._last_link_error_time > 2.0:
                self._last_link_error_time = time.time()
                print(f"[WARN] Ultra96 UDP send failed: {exc}")
            self.last_telemetry["link_status"] = f"send-failed:{exc}"
            self.last_telemetry["last_send_ok"] = False
            return False

    def _send_goal(self, pan, tilt, force=False):
        pan = self._clamp_pan(pan)
        tilt = self._clamp_tilt(tilt)
        pan_delta = abs(pan - (self._last_sent_pan if self._last_sent_pan is not None else pan))
        tilt_delta = abs(tilt - (self._last_sent_tilt if self._last_sent_tilt is not None else tilt))
        if not force and pan_delta < self._min_delta and tilt_delta < self._min_delta:
            return False
        line = f"G {pan} {tilt}"
        if not self._send_line(line, force=force):
            return False
        self.cur_pan = pan
        self.cur_tilt = tilt
        self._last_sent_pan = pan
        self._last_sent_tilt = tilt
        self.last_telemetry["last_goal_sent"] = line
        return True

    def _axis_command(self, err, last_err, last_cmd):
        abs_err = abs(err)
        if abs_err <= config.MOTOR_DEADZONE_PX:
            return 0.0
        raw = (err * config.MOTOR_KP) + ((err - last_err) * config.MOTOR_KD)
        raw *= min(1.0, abs_err / float(max(1, config.MOTOR_SLOW_ZONE_PX)))
        max_step = float(config.MOTOR_MAX_STEP)
        raw = max(-max_step, min(max_step, raw))
        alpha = float(config.MOTOR_CMD_SMOOTHING)
        return (raw * alpha) + (last_cmd * (1.0 - alpha))

    def _poll_reply(self):
        if not self.ready or self.sock is None:
            return None
        try:
            data = self.sock.recv(128)
        except BlockingIOError:
            return None
        except OSError:
            return None
        text = data.decode("ascii", errors="ignore").strip()
        if text:
            self._last_rx_time = time.time()
        return text or None

    def read_status(self):
        reply = self._poll_reply()
        now = time.time()
        if now - self._last_ping_time >= float(config.ULTRA96_PING_INTERVAL_SEC):
            if self._send_line("PING"):
                self._last_ping_time = now
        rx_age = None
        if self._last_rx_time > 0:
            rx_age = (now - self._last_rx_time) * 1000.0
        self.last_telemetry.update({
            "ready": self.ready,
            "backend": "ultra96-udp",
            "host": self.host,
            "port": self.port,
            "pan": int(self.cur_pan),
            "tilt": int(self.cur_tilt),
            "link_status": reply or self.last_telemetry.get("link_status"),
            "last_rx_age_ms": rx_age,
        })
        if (self.ready and rx_age is not None and rx_age > 3000.0
                and now - self._last_no_reply_log >= 3.0):
            self._last_no_reply_log = now
            print(
                "[WARN] Ultra96 UDP link has not replied recently "
                f"age={rx_age:.0f}ms status={self.last_telemetry.get('link_status')}"
            )
        return self.last_telemetry

    def control(self, cx, cy, img_width=1280, img_height=720):
        if not self.ready:
            self.last_telemetry["ready"] = False
            return self.last_telemetry

        img_width = max(1, int(img_width))
        img_height = max(1, int(img_height))
        err_x = int(cx) - img_width // 2
        err_y = int(cy) - img_height // 2
        move_x = self._axis_command(err_x, self.last_err_x, self.last_cmd_x)
        move_y = self._axis_command(err_y, self.last_err_y, self.last_cmd_y)

        pan = self.cur_pan
        tilt = self.cur_tilt
        step_x = int(round(move_x * config.PAN_DIR))
        step_y = int(round(move_y * config.TILT_DIR))
        requested_pan = pan + step_x
        requested_tilt = tilt + step_y
        pan_limited = requested_pan < config.PAN_MIN or requested_pan > config.PAN_MAX
        tilt_limited = requested_tilt < config.TILT_MIN or requested_tilt > config.TILT_MAX
        cmd_sat_x = abs(move_x) >= float(config.MOTOR_MAX_STEP) - 0.5
        cmd_sat_y = abs(move_y) >= float(config.MOTOR_MAX_STEP) - 0.5
        held_x = abs(err_x) <= config.MOTOR_DEADZONE_PX or step_x == 0
        held_y = abs(err_y) <= config.MOTOR_DEADZONE_PX or step_y == 0
        if not held_x:
            pan = requested_pan
        else:
            move_x = 0.0
        if not held_y:
            tilt = requested_tilt
        else:
            move_y = 0.0

        sent = self._send_goal(pan, tilt)
        self.last_err_x = err_x
        self.last_err_y = err_y
        self.last_cmd_x = move_x
        self.last_cmd_y = move_y
        self.last_telemetry.update({
            "ready": True,
            "err_x": err_x,
            "err_y": err_y,
            "cmd_x": float(move_x),
            "cmd_y": float(move_y),
            "step_x": int(step_x),
            "step_y": int(step_y),
            "pan": int(self.cur_pan),
            "tilt": int(self.cur_tilt),
            "pan_limited": bool(pan_limited),
            "tilt_limited": bool(tilt_limited),
            "cmd_sat_x": bool(cmd_sat_x),
            "cmd_sat_y": bool(cmd_sat_y),
            "held_x": bool(held_x),
            "held_y": bool(held_y),
            "goal_sent": bool(sent),
            "link_status": self.last_telemetry.get("link_status"),
            "last_goal_sent": self.last_telemetry.get("last_goal_sent"),
        })
        return self.last_telemetry

    def _signed_audio_angle(self, doa_angle):
        angle = float(doa_angle) % 360.0
        signed = ((angle + 180.0) % 360.0) - 180.0
        return signed * float(getattr(config, "DRONE_AUDIO_DOA_SIGN", 1) or 1)

    def turn_to_doa(self, doa_angle):
        if not self.ready:
            self.last_telemetry["ready"] = False
            return self.last_telemetry
        pan_half_range = (config.PAN_MAX - config.PAN_MIN) / 2.0
        pan_center = (config.PAN_MAX + config.PAN_MIN) / 2.0
        pan_limit_deg = max(1.0, float(getattr(config, "DRONE_AUDIO_PAN_LIMIT_DEG", 90.0)))
        pan_dir = float(config.PAN_DIR) if config.PAN_DIR else 1.0
        rel_angle = self._signed_audio_angle(doa_angle)
        target_angle = max(-pan_limit_deg, min(pan_limit_deg, rel_angle))
        pan = pan_center + (target_angle / pan_limit_deg) * pan_half_range / pan_dir
        tilt = int(getattr(config, "DRONE_AUDIO_SEARCH_TILT", self.cur_tilt))
        self.last_err_x = 0
        self.last_err_y = 0
        self.last_cmd_x = 0.0
        self.last_cmd_y = 0.0
        self._send_goal(pan, tilt, force=True)
        self.last_telemetry.update({
            "ready": True,
            "cmd_x": float(target_angle),
            "cmd_y": 0.0,
            "err_x": 0,
            "err_y": 0,
            "pan": int(self.cur_pan),
            "tilt": int(self.cur_tilt),
        })
        return self.last_telemetry

    def manual_move(self, dx, dy):
        if not self.ready:
            self.last_telemetry["ready"] = False
            return self.last_telemetry
        pan = self.cur_pan + int(dx) * config.PAN_DIR
        tilt = self.cur_tilt + int(dy) * config.TILT_DIR
        self._send_goal(pan, tilt, force=True)
        self.last_telemetry.update({
            "ready": True,
            "cmd_x": float(dx),
            "cmd_y": float(dy),
            "pan": int(self.cur_pan),
            "tilt": int(self.cur_tilt),
        })
        return self.last_telemetry

    def center(self):
        self.cur_pan = 2048
        self.cur_tilt = 2772
        self._send_goal(self.cur_pan, self.cur_tilt, force=True)
        self.last_telemetry.update({
            "ready": self.ready,
            "pan": int(self.cur_pan),
            "tilt": int(self.cur_tilt),
            "cmd_x": 0.0,
            "cmd_y": 0.0,
            "err_x": 0,
            "err_y": 0,
        })
        return self.last_telemetry

    def stop(self):
        if self.sock is None:
            return
        try:
            if self.ready:
                self._send_line("STOP", force=True)
        finally:
            self.sock.close()
            self.sock = None
            self.ready = False
            self.last_telemetry["ready"] = False
            self.last_telemetry["link_status"] = "closed"
            print("[INFO] Ultra96 UDP motor link closed.")
