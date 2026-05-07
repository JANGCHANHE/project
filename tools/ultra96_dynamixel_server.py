#!/usr/bin/env python3
"""
Ultra96 side Dynamixel bridge.

Jetson sends UDP ASCII commands:
  G <pan_tick> <tilt_tick>
  STOP
  PING

Run on Ultra96:
  python3 tools/ultra96_dynamixel_server.py --port /dev/ttyUSB1 --listen-port 5006
  python3 tools/ultra96_dynamixel_server.py --transport serial --serial-port /dev/ttyPS1

Run on Jetson:
  ./run.sh --control-backend ultra96-udp --ultra96-host 192.168.3.1
"""

from __future__ import annotations

import argparse
import signal
import socket
import sys
import time

try:
    import serial
except Exception as exc:  # pragma: no cover - optional transport dependency
    serial = None
    _SERIAL_IMPORT_ERROR = exc
else:
    _SERIAL_IMPORT_ERROR = None

try:
    from dynamixel_sdk import COMM_SUCCESS, PacketHandler, PortHandler
except Exception as exc:  # pragma: no cover - hardware dependency
    COMM_SUCCESS = 0
    PacketHandler = None
    PortHandler = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


ADDR_TORQUE_ENABLE = 64
ADDR_PROFILE_ACCEL = 108
ADDR_PROFILE_VELOCITY = 112
ADDR_GOAL_POSITION = 116


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, int(value)))


class DynamixelPanTilt:
    def __init__(self, args: argparse.Namespace):
        if PacketHandler is None or PortHandler is None:
            raise RuntimeError(f"dynamixel_sdk import failed: {_IMPORT_ERROR}")
        self.args = args
        self.port = PortHandler(args.port)
        self.packet = PacketHandler(2.0)
        self.last_pan = None
        self.last_tilt = None
        self.last_write = 0.0
        self.last_status = "not-started"

    def _write1(self, dxl_id, addr, value, label):
        res, err = self.packet.write1ByteTxRx(self.port, dxl_id, addr, int(value))
        if res != COMM_SUCCESS or err != 0:
            self.last_status = f"ERR {label} id={dxl_id} res={res} err={err}"
            print(f"[ULTRA96] {self.last_status}")
            return False
        return True

    def _write4(self, dxl_id, addr, value, label, tx_only=False):
        if tx_only:
            res = self.packet.write4ByteTxOnly(
                self.port, dxl_id, addr, int(value))
            err = 0
        else:
            res, err = self.packet.write4ByteTxRx(
                self.port, dxl_id, addr, int(value))
        if res != COMM_SUCCESS or err != 0:
            self.last_status = f"ERR {label} id={dxl_id} res={res} err={err}"
            print(f"[ULTRA96] {self.last_status}")
            return False
        return True

    def start(self):
        if not self.port.openPort():
            raise RuntimeError(f"failed to open {self.args.port}")
        if not self.port.setBaudRate(self.args.baud):
            raise RuntimeError(f"failed to set baud {self.args.baud}")
        ok = True
        ok &= self._write1(self.args.pan_id, ADDR_TORQUE_ENABLE, 1, "torque")
        ok &= self._write1(self.args.tilt_id, ADDR_TORQUE_ENABLE, 1, "torque")
        for dxl_id in (self.args.pan_id, self.args.tilt_id):
            ok &= self._write4(
                dxl_id, ADDR_PROFILE_ACCEL, self.args.profile_accel,
                "profile_accel")
            ok &= self._write4(
                dxl_id, ADDR_PROFILE_VELOCITY, self.args.profile_velocity,
                "profile_velocity")
        if not ok:
            raise RuntimeError(self.last_status)
        self.write_goal(self.args.pan_center, self.args.tilt_center, force=True)
        print(
            "[ULTRA96] Dynamixel ready "
            f"port={self.args.port} baud={self.args.baud} "
            f"pan_id={self.args.pan_id} tilt_id={self.args.tilt_id}"
        )

    def write_goal(self, pan: int, tilt: int, force: bool = False):
        now = time.time()
        if not force and now - self.last_write < 1.0 / max(self.args.max_hz, 1.0):
            self.last_status = "SKIP rate-limit"
            return False
        pan = clamp(pan, self.args.pan_min, self.args.pan_max)
        tilt = clamp(tilt, self.args.tilt_min, self.args.tilt_max)
        pan_delta = abs(pan - (self.last_pan if self.last_pan is not None else pan))
        tilt_delta = abs(tilt - (self.last_tilt if self.last_tilt is not None else tilt))
        if not force and pan_delta < self.args.min_delta and tilt_delta < self.args.min_delta:
            self.last_status = f"SKIP same {pan} {tilt}"
            return False
        if force or pan_delta >= self.args.min_delta:
            if not self._write4(
                    self.args.pan_id, ADDR_GOAL_POSITION, pan,
                    "goal_pan", tx_only=False):
                return False
        if force or tilt_delta >= self.args.min_delta:
            if not self._write4(
                    self.args.tilt_id, ADDR_GOAL_POSITION, tilt,
                    "goal_tilt", tx_only=False):
                return False
        self.last_pan = pan
        self.last_tilt = tilt
        self.last_write = now
        self.last_status = f"OK {pan} {tilt}"
        return True

    def stop(self):
        try:
            self._write1(self.args.pan_id, ADDR_TORQUE_ENABLE, 0, "torque_off")
            self._write1(self.args.tilt_id, ADDR_TORQUE_ENABLE, 0, "torque_off")
        finally:
            self.port.closePort()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ultra96 UDP to Dynamixel bridge")
    parser.add_argument("--transport", choices=("udp", "serial", "stdin"), default="udp")
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, default=5006)
    parser.add_argument("--serial-port", default="/dev/ttyPS1")
    parser.add_argument("--serial-baud", type=int, default=115200)
    parser.add_argument("--port", default="/dev/ttyUSB1")
    parser.add_argument("--baud", type=int, default=57600)
    parser.add_argument("--pan-id", type=int, default=1)
    parser.add_argument("--tilt-id", type=int, default=2)
    parser.add_argument("--pan-min", type=int, default=0)
    parser.add_argument("--pan-max", type=int, default=4095)
    parser.add_argument("--tilt-min", type=int, default=0)
    parser.add_argument("--tilt-max", type=int, default=4095)
    parser.add_argument("--pan-center", type=int, default=2048)
    parser.add_argument("--tilt-center", type=int, default=2772)
    parser.add_argument("--max-hz", type=float, default=100.0)
    parser.add_argument("--min-delta", type=int, default=1)
    parser.add_argument("--profile-accel", type=int, default=90)
    parser.add_argument("--profile-velocity", type=int, default=280)
    return parser.parse_args()


def handle_command(text: str, controller: DynamixelPanTilt, args: argparse.Namespace,
                   reply=None):
    parts = text.split()
    if not parts:
        return
    cmd = parts[0].upper()
    if cmd == "G" and len(parts) >= 3:
        try:
            controller.write_goal(int(parts[1]), int(parts[2]))
            if reply is not None:
                reply((controller.last_status + "\n").encode("ascii"))
        except ValueError:
            print(f"[ULTRA96] Bad goal: {text}")
            if reply is not None:
                reply(b"ERR bad-goal\n")
    elif cmd == "STOP":
        controller.write_goal(args.pan_center, args.tilt_center, force=True)
    elif cmd == "PING":
        if reply is not None:
            reply(b"PONG\n")
    else:
        print(f"[ULTRA96] Unknown command: {text}")


def run_udp(controller: DynamixelPanTilt, args: argparse.Namespace, running_ref):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.bind, args.listen_port))
    sock.settimeout(0.5)
    print(f"[ULTRA96] Listening UDP {args.bind}:{args.listen_port}")
    try:
        while running_ref():
            try:
                data, addr = sock.recvfrom(128)
            except socket.timeout:
                continue
            text = data.decode("ascii", errors="ignore").strip()
            if not text:
                continue
            handle_command(text, controller, args, reply=lambda data: sock.sendto(data, addr))
    finally:
        sock.close()


def run_serial(controller: DynamixelPanTilt, args: argparse.Namespace, running_ref):
    if serial is None:
        raise RuntimeError(f"pyserial import failed: {_SERIAL_IMPORT_ERROR}")
    link = serial.Serial(args.serial_port, args.serial_baud, timeout=0.2)
    print(f"[ULTRA96] Listening serial {args.serial_port}@{args.serial_baud}")
    try:
        while running_ref():
            raw = link.readline()
            if not raw:
                continue
            text = raw.decode("ascii", errors="ignore").strip()
            if text:
                handle_command(text, controller, args, reply=link.write)
    finally:
        link.close()


def run_stdin(controller: DynamixelPanTilt, args: argparse.Namespace, running_ref):
    print("[ULTRA96] Reading commands from stdin")
    while running_ref():
        line = sys.stdin.readline()
        if not line:
            time.sleep(0.1)
            continue
        handle_command(line.strip(), controller, args,
                       reply=lambda data: sys.stdout.buffer.write(data) or sys.stdout.flush())


def main() -> int:
    args = parse_args()
    controller = DynamixelPanTilt(args)
    controller.start()

    running = True

    def _handle_stop(_signum, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    try:
        running_ref = lambda: running
        if args.transport == "udp":
            run_udp(controller, args, running_ref)
        elif args.transport == "serial":
            run_serial(controller, args, running_ref)
        else:
            run_stdin(controller, args, running_ref)
    finally:
        controller.stop()
        print("[ULTRA96] Stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
