"""
tello_land.py — Tello SDK UDP 착륙 명령 전송
===========================================
Tello 기본 SDK 주소(192.168.10.1:8889)로 command, land를 순서대로 보낸다.
"""
import socket
import time
from typing import Tuple

import src.config as config


class TelloLandController:
    """Tello SDK UDP command/land 전송기."""

    def __init__(
        self,
        host: str = config.TELLO_IP,
        port: int = config.TELLO_PORT,
        timeout_sec: float = config.TELLO_COMMAND_TIMEOUT_SEC,
    ):
        self.address: Tuple[str, int] = (host, int(port))
        self.timeout_sec = float(timeout_sec)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.settimeout(self.timeout_sec)

    def land(self) -> bool:
        """SDK command 모드 진입 후 land 전송. 응답 timeout은 실패 로그만 남긴다."""
        command_ok = self._send_command("command")
        time.sleep(0.1)
        land_ok = self._send_command("land")
        print(
            "[TELLO] LAND SENT "
            f"address={self.address[0]}:{self.address[1]} "
            f"command_ack={int(command_ok)} land_ack={int(land_ok)}"
        )
        return land_ok

    def close(self):
        try:
            self._sock.close()
        except OSError:
            pass

    def _send_command(self, command: str) -> bool:
        data = command.encode("utf-8")
        try:
            self._sock.sendto(data, self.address)
            try:
                resp, _ = self._sock.recvfrom(1024)
                text = resp.decode("utf-8", errors="replace").strip()
                print(f"[TELLO] {command!r} response={text!r}")
                return text.lower() == "ok"
            except socket.timeout:
                print(f"[TELLO] {command!r} response timeout ({self.timeout_sec:.1f}s)")
                return False
        except OSError as e:
            print(f"[TELLO] {command!r} send failed: {e}")
            return False
