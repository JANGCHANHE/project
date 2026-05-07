from dynamixel_sdk import *
import glob
import src.config as config


class MotorController:
    """Dynamixel XL330-M288-T Pan/Tilt — 드론 추적용 PD 제어"""

    ADDR_HARDWARE_ERROR = 70
    ADDR_PROFILE_ACCEL = 108
    ADDR_PROFILE_VELOCITY = 112
    ADDR_TORQUE_ENABLE = 64
    ADDR_GOAL_POSITION = 116
    ADDR_PRESENT_CURRENT = 126
    ADDR_PRESENT_VELOCITY = 128
    ADDR_PRESENT_POSITION = 132
    ADDR_PRESENT_INPUT_VOLTAGE = 144
    ADDR_PRESENT_TEMPERATURE = 146

    def __init__(self, port=None, baud=None):
        self.port_name     = self._resolve_port(port or config.PAN_TILT_PORT)
        self.baud          = int(baud or config.PAN_TILT_BAUD)
        self.portHandler   = PortHandler(self.port_name)
        self.packetHandler = PacketHandler(2.0)
        self.ready    = False
        self.cur_pan  = 2048
        self.cur_tilt = 2772
        self.last_err_x = 0
        self.last_err_y = 0
        self.last_cmd_x = 0.0
        self.last_cmd_y = 0.0
        self._last_goal_pan_written = None
        self._last_goal_tilt_written = None
        self.last_telemetry = {
            "ready": False,
            "err_x": 0,
            "err_y": 0,
            "cmd_x": 0.0,
            "cmd_y": 0.0,
            "pan": self.cur_pan,
            "tilt": self.cur_tilt,
            "present_pan": None,
            "present_tilt": None,
            "present_pan_current": None,
            "present_tilt_current": None,
            "present_pan_vel": None,
            "present_tilt_vel": None,
            "voltage": None,
            "temp": None,
            "hw_error": None,
            "held_x": False,
            "held_y": False,
        }

    def _resolve_port(self, configured_port):
        if configured_port and configured_port != "auto":
            return configured_port

        candidates = []
        candidates.extend(sorted(glob.glob("/dev/serial/by-id/*")))
        candidates.extend(sorted(glob.glob("/dev/serial/by-path/*")))
        candidates.extend(sorted(glob.glob("/dev/ttyUSB*")))
        candidates.extend(sorted(glob.glob("/dev/ttyACM*")))
        for path in candidates:
            label = path.lower()
            if "respeaker" in label or "array" in label:
                continue
            return path
        return "/dev/ttyUSB0"

    def start(self):
        try:
            if (self.portHandler.openPort()
                    and self.portHandler.setBaudRate(self.baud)):
                ok1 = self._enable_torque(config.DXL1_ID)
                ok2 = self._enable_torque(config.DXL2_ID)
                if not (ok1 and ok2):
                    print("[ERROR] 모터 무응답 — XL330 5V 전원/U2D2 연결 확인 필요")
                else:
                    self._configure_motion_profile()
                    self.packetHandler.write4ByteTxRx(
                        self.portHandler, config.DXL1_ID,
                        self.ADDR_GOAL_POSITION, int(self.cur_pan))
                    self.packetHandler.write4ByteTxRx(
                        self.portHandler, config.DXL2_ID,
                        self.ADDR_GOAL_POSITION, int(self.cur_tilt))
                    self._last_goal_pan_written = int(self.cur_pan)
                    self._last_goal_tilt_written = int(self.cur_tilt)
                    print("[INFO] Motor Connected & Centered.")
                    self.ready = True
            else:
                print(
                    "[WARN] 포트 열기 또는 baudrate 설정 실패. "
                    f"port={self.port_name} baud={self.baud}"
                )
        except Exception as e:
            print(f"[WARN] Motor init failed port={self.port_name}: {e}")
        return self

    def _enable_torque(self, dxl_id):
        result, error = self.packetHandler.write1ByteTxRx(
            self.portHandler, dxl_id, self.ADDR_TORQUE_ENABLE, 1)
        if result == COMM_SUCCESS and error == 0:
            return True

        hw_error = self._read1(dxl_id, self.ADDR_HARDWARE_ERROR)
        print(
            f"[WARN] Torque enable failed id={dxl_id} "
            f"result={result} error={error} hw_error={hw_error}"
        )
        if error == 128:
            print(f"[WARN] Dynamixel alert detected id={dxl_id}; rebooting motor")
            reboot_result, reboot_error = self.packetHandler.reboot(
                self.portHandler, dxl_id)
            if reboot_result != COMM_SUCCESS or reboot_error != 0:
                print(
                    f"[WARN] Reboot returned id={dxl_id} "
                    f"result={reboot_result} error={reboot_error}"
                )
            import time
            time.sleep(1.0)
            result, error = self.packetHandler.write1ByteTxRx(
                self.portHandler, dxl_id, self.ADDR_TORQUE_ENABLE, 1)
            if result == COMM_SUCCESS and error == 0:
                print(f"[INFO] Torque recovered id={dxl_id}")
                return True

        return False

    def _configure_motion_profile(self):
        for dxl_id in (config.DXL1_ID, config.DXL2_ID):
            self.packetHandler.write4ByteTxRx(
                self.portHandler, dxl_id, self.ADDR_PROFILE_ACCEL,
                int(config.MOTOR_PROFILE_ACCEL))
            self.packetHandler.write4ByteTxRx(
                self.portHandler, dxl_id, self.ADDR_PROFILE_VELOCITY,
                int(config.MOTOR_PROFILE_VELOCITY))

    def _axis_command(self, err, last_err, last_cmd):
        abs_err = abs(err)
        if abs_err <= config.MOTOR_DEADZONE_PX:
            return 0.0
        if (last_err != 0 and err * last_err < 0
                and abs_err <= config.MOTOR_REVERSAL_SETTLE_PX):
            return 0.0

        raw = (err * config.MOTOR_KP) + ((err - last_err) * config.MOTOR_KD)

        # 중심에 가까울수록 같은 오차라도 작게 움직여 지나침을 줄인다.
        slow_scale = min(1.0, abs_err / float(config.MOTOR_SLOW_ZONE_PX))
        raw *= slow_scale

        max_step = float(config.MOTOR_MAX_STEP)
        raw = max(-max_step, min(max_step, raw))

        alpha = float(config.MOTOR_CMD_SMOOTHING)
        return (raw * alpha) + (last_cmd * (1.0 - alpha))

    def _write_goal_if_changed(self, dxl_id, goal, axis):
        goal = int(goal)
        min_delta = max(1, int(getattr(config, "MOTOR_WRITE_MIN_DELTA_TICK", 1)))
        if axis == "pan":
            prev = self._last_goal_pan_written
        else:
            prev = self._last_goal_tilt_written

        if prev is not None and abs(goal - prev) < min_delta:
            return False

        self.packetHandler.write4ByteTxRx(
            self.portHandler, dxl_id, self.ADDR_GOAL_POSITION, goal)
        if axis == "pan":
            self._last_goal_pan_written = goal
        else:
            self._last_goal_tilt_written = goal
        return True

    def _hold_current_position(self, dxl_id, fallback_pos):
        try:
            pos, res, err = self.packetHandler.read4ByteTxRx(
                self.portHandler, dxl_id, self.ADDR_PRESENT_POSITION)
            if res == COMM_SUCCESS and err == 0:
                return pos
        except Exception:
            pass
        return fallback_pos

    def _read1(self, dxl_id, addr):
        try:
            value, res, err = self.packetHandler.read1ByteTxRx(
                self.portHandler, dxl_id, addr)
            if res == COMM_SUCCESS and err == 0:
                return int(value)
        except Exception:
            pass
        return None

    def _read2(self, dxl_id, addr):
        try:
            value, res, err = self.packetHandler.read2ByteTxRx(
                self.portHandler, dxl_id, addr)
            if res == COMM_SUCCESS and err == 0:
                return int(value)
        except Exception:
            pass
        return None

    def _read4(self, dxl_id, addr):
        try:
            value, res, err = self.packetHandler.read4ByteTxRx(
                self.portHandler, dxl_id, addr)
            if res == COMM_SUCCESS and err == 0:
                return int(value)
        except Exception:
            pass
        return None

    def _signed32(self, value):
        if value is None:
            return None
        if value >= 2**31:
            return value - 2**32
        return value

    def _signed16(self, value):
        if value is None:
            return None
        if value >= 2**15:
            return value - 2**16
        return value

    def read_status(self):
        """Read XL330 runtime diagnostics for low-rate tracking logs."""
        if not self.ready:
            return self.last_telemetry

        pan_pos = self._read4(config.DXL1_ID, self.ADDR_PRESENT_POSITION)
        tilt_pos = self._read4(config.DXL2_ID, self.ADDR_PRESENT_POSITION)
        pan_current = self._signed16(
            self._read2(config.DXL1_ID, self.ADDR_PRESENT_CURRENT))
        tilt_current = self._signed16(
            self._read2(config.DXL2_ID, self.ADDR_PRESENT_CURRENT))
        pan_vel = self._signed32(
            self._read4(config.DXL1_ID, self.ADDR_PRESENT_VELOCITY))
        tilt_vel = self._signed32(
            self._read4(config.DXL2_ID, self.ADDR_PRESENT_VELOCITY))
        pan_volt = self._read2(config.DXL1_ID, self.ADDR_PRESENT_INPUT_VOLTAGE)
        tilt_volt = self._read2(config.DXL2_ID, self.ADDR_PRESENT_INPUT_VOLTAGE)
        pan_temp = self._read1(config.DXL1_ID, self.ADDR_PRESENT_TEMPERATURE)
        tilt_temp = self._read1(config.DXL2_ID, self.ADDR_PRESENT_TEMPERATURE)
        pan_err = self._read1(config.DXL1_ID, self.ADDR_HARDWARE_ERROR)
        tilt_err = self._read1(config.DXL2_ID, self.ADDR_HARDWARE_ERROR)

        volts = [v / 10.0 for v in (pan_volt, tilt_volt) if v is not None]
        temps = [t for t in (pan_temp, tilt_temp) if t is not None]
        errors = [e for e in (pan_err, tilt_err) if e is not None]

        self.last_telemetry.update({
            "present_pan": pan_pos,
            "present_tilt": tilt_pos,
            "present_pan_current": pan_current,
            "present_tilt_current": tilt_current,
            "present_pan_vel": pan_vel,
            "present_tilt_vel": tilt_vel,
            "voltage": min(volts) if volts else None,
            "temp": max(temps) if temps else None,
            "hw_error": max(errors) if errors else None,
        })
        return self.last_telemetry

    def control(self, cx, cy, img_width=1280, img_height=720):
        if not self.ready:
            self.last_telemetry["ready"] = False
            return self.last_telemetry
        img_width = max(1, int(img_width))
        img_height = max(1, int(img_height))
        dz = config.MOTOR_DEADZONE_PX
        err_x = cx - img_width  // 2
        err_y = cy - img_height // 2
        move_x = self._axis_command(err_x, self.last_err_x, self.last_cmd_x)
        move_y = self._axis_command(err_y, self.last_err_y, self.last_cmd_y)
        held_x = False
        held_y = False
        step_x = int(round(move_x * config.PAN_DIR))
        step_y = int(round(move_y * config.TILT_DIR))
        requested_pan = self.cur_pan + step_x
        requested_tilt = self.cur_tilt + step_y
        pan_limited = requested_pan < config.PAN_MIN or requested_pan > config.PAN_MAX
        tilt_limited = requested_tilt < config.TILT_MIN or requested_tilt > config.TILT_MAX
        cmd_sat_x = abs(move_x) >= float(config.MOTOR_MAX_STEP) - 0.5
        cmd_sat_y = abs(move_y) >= float(config.MOTOR_MAX_STEP) - 0.5

        if abs(err_x) > dz and step_x != 0:
            self.cur_pan = max(config.PAN_MIN,
                               min(config.PAN_MAX,
                                   requested_pan))
            self._write_goal_if_changed(config.DXL1_ID, self.cur_pan, "pan")
        else:
            move_x = 0.0
            held_x = True

        if abs(err_y) > dz and step_y != 0:
            self.cur_tilt = max(config.TILT_MIN,
                                min(config.TILT_MAX,
                                    requested_tilt))
            self._write_goal_if_changed(config.DXL2_ID, self.cur_tilt, "tilt")
        else:
            move_y = 0.0
            held_y = True

        self.last_err_x = err_x
        self.last_err_y = err_y
        self.last_cmd_x = move_x
        self.last_cmd_y = move_y
        self.last_telemetry = {
            "ready": True,
            "err_x": int(err_x),
            "err_y": int(err_y),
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
            "present_pan": self.last_telemetry.get("present_pan"),
            "present_tilt": self.last_telemetry.get("present_tilt"),
            "present_pan_current": self.last_telemetry.get("present_pan_current"),
            "present_tilt_current": self.last_telemetry.get("present_tilt_current"),
            "present_pan_vel": self.last_telemetry.get("present_pan_vel"),
            "present_tilt_vel": self.last_telemetry.get("present_tilt_vel"),
            "voltage": self.last_telemetry.get("voltage"),
            "temp": self.last_telemetry.get("temp"),
            "hw_error": self.last_telemetry.get("hw_error"),
            "held_x": held_x,
            "held_y": held_y,
        }
        return self.last_telemetry

    def _signed_audio_angle(self, doa_angle):
        angle = float(doa_angle) % 360.0
        signed = ((angle + 180.0) % 360.0) - 180.0
        sign = float(getattr(config, "DRONE_AUDIO_DOA_SIGN", 1) or 1)
        return signed * sign

    def turn_to_doa(self, doa_angle):
        """ReSpeaker DOA angle, 0=front and 90=right, to pan goal."""
        if not self.ready:
            self.last_telemetry["ready"] = False
            return self.last_telemetry

        pan_half_range = (config.PAN_MAX - config.PAN_MIN) / 2.0
        pan_center = (config.PAN_MAX + config.PAN_MIN) / 2.0
        pan_dir = float(config.PAN_DIR) if config.PAN_DIR else 1.0
        pan_limit_deg = max(1.0, float(getattr(config, "DRONE_AUDIO_PAN_LIMIT_DEG", 90.0)))

        # ReSpeaker DOA is a coarse search cue. The gimbal can only pan across
        # its mechanical range, so rear/over-range sounds are clamped to the
        # nearest reachable edge instead of being mapped through a fake 180 deg
        # camera range.
        rel_angle = self._signed_audio_angle(doa_angle)
        target_angle = max(-pan_limit_deg, min(pan_limit_deg, rel_angle))

        pan_target = pan_center + (target_angle / pan_limit_deg) * pan_half_range / pan_dir
        pan_target = max(config.PAN_MIN, min(config.PAN_MAX, int(round(pan_target))))
        tilt_target = max(
            config.TILT_MIN,
            min(config.TILT_MAX, int(getattr(config, "DRONE_AUDIO_SEARCH_TILT", self.cur_tilt))),
        )
        self.cur_pan = pan_target
        self.cur_tilt = tilt_target
        self._write_goal_if_changed(config.DXL1_ID, self.cur_pan, "pan")
        self._write_goal_if_changed(config.DXL2_ID, self.cur_tilt, "tilt")
        self.last_err_x = 0
        self.last_err_y = 0
        self.last_cmd_x = 0.0
        self.last_cmd_y = 0.0

        self.last_telemetry.update({
            "ready": True,
            "pan": int(self.cur_pan),
            "tilt": int(self.cur_tilt),
            "cmd_x": float(target_angle),
            "cmd_y": 0.0,
            "err_x": 0,
            "err_y": 0,
        })
        print(
            f"[MOTOR] audio DOA raw={doa_angle:.1f}° rel={rel_angle:.1f}° "
            f"target={target_angle:.1f}° -> pan={self.cur_pan} tilt={self.cur_tilt}"
        )
        return self.last_telemetry

    def manual_move(self, dx, dy):
        if not self.ready:
            self.last_telemetry["ready"] = False
            return self.last_telemetry
        self.cur_pan  = max(config.PAN_MIN,
                            min(config.PAN_MAX,  self.cur_pan  + dx * config.PAN_DIR))
        self.cur_tilt = max(config.TILT_MIN,
                            min(config.TILT_MAX, self.cur_tilt + dy * config.TILT_DIR))
        self._write_goal_if_changed(config.DXL1_ID, self.cur_pan, "pan")
        self._write_goal_if_changed(config.DXL2_ID, self.cur_tilt, "tilt")
        self.last_telemetry = {
            "ready": True,
            "err_x": 0,
            "err_y": 0,
            "cmd_x": float(dx),
            "cmd_y": float(dy),
            "pan": int(self.cur_pan),
            "tilt": int(self.cur_tilt),
            "present_pan": self.last_telemetry.get("present_pan"),
            "present_tilt": self.last_telemetry.get("present_tilt"),
            "present_pan_current": self.last_telemetry.get("present_pan_current"),
            "present_tilt_current": self.last_telemetry.get("present_tilt_current"),
            "present_pan_vel": self.last_telemetry.get("present_pan_vel"),
            "present_tilt_vel": self.last_telemetry.get("present_tilt_vel"),
            "voltage": self.last_telemetry.get("voltage"),
            "temp": self.last_telemetry.get("temp"),
            "hw_error": self.last_telemetry.get("hw_error"),
            "held_x": False,
            "held_y": False,
        }
        return self.last_telemetry

    def center(self):
        """모터를 정면 중앙으로 복귀"""
        self.cur_pan  = 2048
        self.cur_tilt = 2772
        if self.ready:
            self._write_goal_if_changed(config.DXL1_ID, self.cur_pan, "pan")
            self._write_goal_if_changed(config.DXL2_ID, self.cur_tilt, "tilt")

    def get_pan_degrees(self) -> float:
        pan_center     = (config.PAN_MAX + config.PAN_MIN) / 2
        pan_half_range = (config.PAN_MAX - config.PAN_MIN) / 2
        if pan_half_range == 0:
            return 0.0
        offset = (self.cur_pan - pan_center) * config.PAN_DIR
        return float(max(-90.0, min(90.0, offset / pan_half_range * 90.0)))

    def stop(self):
        if self.ready:
            try:
                self.packetHandler.write1ByteTxRx(
                    self.portHandler, config.DXL1_ID, self.ADDR_TORQUE_ENABLE, 0)
                self.packetHandler.write1ByteTxRx(
                    self.portHandler, config.DXL2_ID, self.ADDR_TORQUE_ENABLE, 0)
            except Exception as e:
                print(f"[WARN] 토크 해제 실패: {e}")
            finally:
                try:
                    self.portHandler.closePort()
                    print("[INFO] Motor Disconnected.")
                except Exception:
                    pass
