# FPGA_CHAN Ultra96 PS Run Notes

This is the PL-less runtime path.

Jetson runs camera input and YOLO detection. Jetson computes pan/tilt goal
ticks, sends them to Ultra96 over UDP, and the Ultra96 PS-side Python server
drives the Dynamixel motors. FPGA PL logic is not required for this mode.

## Ultra96

```bash
cd /path/to/FPGA_CHAN
python3 tools/ultra96_dynamixel_server.py --port /dev/ttyUSB1 --listen-port 5006 --pan-id 1 --tilt-id 2
```

If the Dynamixel adapter is on another Ultra96 port, replace `/dev/ttyUSB1`.

## Jetson

Default backend is Ultra96 UDP at `192.168.3.1:5006`. `./run.sh` now injects
this backend unless another `--control-backend` is explicitly provided:

```bash
cd /home/jetson/FPGA_CHAN
./run.sh
```

Explicit form:

```bash
./run.sh --control-backend ultra96-udp --ultra96-host 192.168.3.1 --ultra96-port 5006
```

Motor-only smoke test, bypassing YOLO:

```bash
cd /home/jetson/FPGA_CHAN
/home/jetson/yubin/.venv/bin/python3 tools/test_ultra96_udp_motor.py
```

The smoke test should print `RX PONG` and then `RX OK ...` for each `G`
command. If `PING` times out, the Ultra96 UDP server is not running on the
selected port.

Optional/debug backends:

```bash
./run.sh --control-backend fpga-usb --fpga-port /dev/ttyACM0
./run.sh --control-backend dynamixel --motor-port /dev/ttyUSB0
```

Use `fpga-usb` only when a matching receiver firmware/PL design is loaded on
the Ultra96 side.
