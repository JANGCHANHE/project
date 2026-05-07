#!/usr/bin/env python3
"""Small Ultra96 PS UDP motor smoke test.

This bypasses YOLO and sends direct goal ticks to the Ultra96 PS server.
Run it from Jetson after starting tools/ultra96_dynamixel_server.py on Ultra96.
"""
import argparse
import socket
import time


def send_line(sock, addr, text):
    print(f"TX {text}")
    sock.sendto((text.rstrip() + "\n").encode("ascii"), addr)


def recv_reply(sock, timeout):
    sock.settimeout(timeout)
    try:
        data, _addr = sock.recvfrom(128)
    except socket.timeout:
        print("RX timeout")
        return None
    text = data.decode("ascii", errors="ignore").strip()
    print(f"RX {text}")
    return text


def main():
    parser = argparse.ArgumentParser(description="Ultra96 UDP motor smoke test")
    parser.add_argument("--host", default="192.168.3.1")
    parser.add_argument("--port", type=int, default=5006)
    parser.add_argument("--pan-center", type=int, default=2048)
    parser.add_argument("--tilt-center", type=int, default=2772)
    parser.add_argument("--pan-step", type=int, default=120)
    parser.add_argument("--tilt-step", type=int, default=0)
    parser.add_argument("--hold", type=float, default=0.7)
    parser.add_argument("--no-move", action="store_true")
    args = parser.parse_args()

    addr = (args.host, args.port)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    send_line(sock, addr, "PING")
    recv_reply(sock, 1.0)

    if args.no_move:
        return 0

    send_line(
        sock,
        addr,
        f"G {args.pan_center + args.pan_step} {args.tilt_center + args.tilt_step}",
    )
    recv_reply(sock, 0.5)
    time.sleep(args.hold)
    send_line(sock, addr, f"G {args.pan_center} {args.tilt_center}")
    recv_reply(sock, 0.5)
    time.sleep(0.2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
