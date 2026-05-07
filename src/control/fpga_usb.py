import json
import threading
import time

import serial

import src.config as config


class FPGAUsbController:
    """Jetson -> FPGA USB serial control bridge.

    Sends compact JSON line packets so the FPGA can run its own
    deterministic control loop and drive the motors locally.
    """

    def __init__(self, port=None, baud=None):
        self.port = port or config.FPGA_USB_PORT
        self.baud = int(baud or config.FPGA_USB_BAUD)
        self.serial = None
        self.ready = False

        self._tx_lock = threading.Lock()
        self._rx_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._cmd_event = threading.Event()
        self._stop_event = threading.Event()
        self._worker = None
        self._pending_packet = None
        self._last_sent_signature = None
        self._last_tx_time = 0.0
        self._rx_buffer = bytearray()
        self._last_write_error_log = 0.0
        self._tx_interval = 1.0 / max(
            1.0, float(getattr(config, "FPGA_USB_TX_HZ", 100.0))
        )
        self.last_telemetry = {
            "ready": False,
            "backend": "fpga-usb",
            "port": self.port,
            "baud": self.baud,
            "detected": False,
            "err_x": 0,
            "err_y": 0,
            "cmd_x": 0.0,
            "cmd_y": 0.0,
            "pan": None,
            "tilt": None,
            "confidence": 0.0,
            "doa": None,
            "state": None,
            "status": None,
        }

    def _start_worker(self):
        if self._worker and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(
            target=self._write_loop,
            name="fpga-usb-writer",
            daemon=True,
        )
        self._worker.start()

    def _packet_signature(self, packet):
        return tuple(
            sorted((key, value) for key, value in packet.items() if key != "ts")
        )

    def _queue_packet(self, packet, force=False):
        if not self.ready:
            return
        with self._state_lock:
            self._pending_packet = (packet, self._packet_signature(packet), force)
        self._cmd_event.set()

    def _write_packet(self, packet, flush=False):
        if not self.serial:
            return
        payload = (
            json.dumps(packet, separators=(",", ":"), ensure_ascii=True) + "\n"
        ).encode("ascii")
        with self._tx_lock:
            self.serial.write(payload)
            if flush:
                self.serial.flush()

    def _read_status_lines(self):
        if not self.serial:
            return None
        with self._rx_lock:
            try:
                waiting = int(getattr(self.serial, "in_waiting", 0))
                if waiting <= 0:
                    return None
                raw = self.serial.read(min(waiting, 4096))
            except Exception:
                return None
            if not raw:
                return None

            latest = None
            self._rx_buffer.extend(raw)
            while True:
                newline_at = self._rx_buffer.find(b"\n")
                if newline_at < 0:
                    if len(self._rx_buffer) > 8192:
                        del self._rx_buffer[:-1024]
                    break

                line = bytes(self._rx_buffer[:newline_at]).strip()
                del self._rx_buffer[:newline_at + 1]
                if not line:
                    continue
                try:
                    data = json.loads(line.decode("utf-8", errors="ignore"))
                except Exception:
                    continue
                if isinstance(data, dict):
                    latest = data
            return latest

    def _write_loop(self):
        while not self._stop_event.is_set():
            self._cmd_event.wait(timeout=0.1)
            self._cmd_event.clear()
            if self._stop_event.is_set():
                break

            now = time.monotonic()
            wait_sec = self._tx_interval - (now - self._last_tx_time)
            if wait_sec > 0 and self._stop_event.wait(wait_sec):
                break

            with self._state_lock:
                pending = self._pending_packet
            if pending is None:
                continue
            packet, signature, force = pending
            if not force and signature == self._last_sent_signature:
                continue

            try:
                self._write_packet(packet)
                self._last_sent_signature = signature
                self._last_tx_time = time.monotonic()
                status = self._read_status_lines()
                if status is not None:
                    self.last_telemetry.update(status)
            except Exception as exc:
                now = time.time()
                if now - self._last_write_error_log >= 2.0:
                    self._last_write_error_log = now
                    print(f"[WARN] FPGA USB write failed: {exc}")

    def start(self):
        try:
            print(
                f"[FPGA] USB bridge port={self.port} baud={self.baud} "
                f"tx={1.0 / self._tx_interval:.0f}Hz"
            )
            self.serial = serial.Serial(
                port=self.port,
                baudrate=self.baud,
                timeout=0.0,
                write_timeout=0.1,
            )
            self.ready = True
            self._start_worker()
            self._queue_packet({
                "type": "hello",
                "ts": time.time(),
                "source": "jetson",
            }, force=True)
            print("[INFO] FPGA USB connected.")
        except Exception as exc:
            self.ready = False
            print(f"[WARN] FPGA USB init failed: {exc}")
        return self

    def _base_packet(self):
        return {
            "backend": "fpga-usb",
            "ts": time.time(),
        }

    def control(self, cx, cy, img_width=1280, img_height=720):
        if not self.ready:
            self.last_telemetry["ready"] = False
            return self.last_telemetry

        img_width = max(1, int(img_width))
        img_height = max(1, int(img_height))
        err_x = int(cx - img_width // 2)
        err_y = int(cy - img_height // 2)
        packet = self._base_packet()
        packet.update({
            "type": "vision_track",
            "ready": True,
            "detected": True,
            "cx": int(cx),
            "cy": int(cy),
            "frame_w": img_width,
            "frame_h": img_height,
            "err_x": err_x,
            "err_y": err_y,
            "cmd_x": float(err_x),
            "cmd_y": float(err_y),
            "confidence": float(self.last_telemetry.get("confidence", 0.0)),
            "state": self.last_telemetry.get("state"),
        })
        self.last_telemetry.update({
            "ready": True,
            "detected": True,
            "err_x": err_x,
            "err_y": err_y,
            "cmd_x": float(err_x),
            "cmd_y": float(err_y),
            "pan": int(cx),
            "tilt": int(cy),
            "status": "vision_track",
            "backend": "fpga-usb",
            "port": self.port,
            "baud": self.baud,
        })
        self._queue_packet(packet)
        return self.last_telemetry

    def read_status(self):
        if not self.ready:
            return self.last_telemetry
        status = self._read_status_lines()
        if status is not None:
            self.last_telemetry.update(status)
        return self.last_telemetry

    def turn_to_doa(self, doa_angle):
        if not self.ready:
            self.last_telemetry["ready"] = False
            return self.last_telemetry
        packet = self._base_packet()
        packet.update({
            "type": "audio_turn",
            "doa": float(doa_angle),
        })
        self.last_telemetry.update({
            "ready": True,
            "doa": float(doa_angle),
            "status": "audio_turn",
        })
        self._queue_packet(packet, force=True)
        return self.last_telemetry

    def manual_move(self, dx, dy):
        if not self.ready:
            self.last_telemetry["ready"] = False
            return self.last_telemetry
        packet = self._base_packet()
        packet.update({
            "type": "manual_move",
            "dx": int(dx),
            "dy": int(dy),
        })
        self.last_telemetry.update({
            "ready": True,
            "cmd_x": float(dx),
            "cmd_y": float(dy),
            "status": "manual_move",
        })
        self._queue_packet(packet, force=True)
        return self.last_telemetry

    def center(self):
        if not self.ready:
            return
        packet = self._base_packet()
        packet.update({"type": "center"})
        self.last_telemetry.update({
            "ready": True,
            "status": "center",
        })
        self._queue_packet(packet, force=True)

    def stop(self):
        if not self.serial:
            return
        try:
            self._stop_event.set()
            self._cmd_event.set()
            if self._worker and self._worker.is_alive():
                self._worker.join(timeout=1.0)
            self._write_packet({
                "type": "stop",
                "ts": time.time(),
                "backend": "fpga-usb",
            }, flush=True)
        except Exception as exc:
            print(f"[WARN] FPGA USB stop failed: {exc}")
        finally:
            try:
                if self.serial and self.serial.is_open:
                    self.serial.close()
                    print("[INFO] FPGA USB disconnected.")
            except Exception:
                pass
            self.serial = None
            self.ready = False
            self.last_telemetry["ready"] = False
