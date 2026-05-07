#!/bin/bash
# CRANE Anti-Drone Defense System — 실행 스크립트
cd "$(dirname "$0")"

PYTHON=/home/jetson/yubin/.venv/bin/python3

echo "========================================"
echo "  CRANE FPGA_CHAN ULTRA96 SYSTEM"
echo "========================================"

# 사용법:
#   ./run.sh                  기본 실행 (PL 미사용: Jetson YOLO -> Ultra96 PS UDP -> Dynamixel)
#   ./run.sh --no-motor       모터 없이 디버그
#   ./run.sh --control-backend ultra96-udp --ultra96-host 192.168.3.1 --ultra96-port 5006
#   ./run.sh --control-backend fpga-usb --fpga-port /dev/ttyACM0  PL/펌웨어 수신기가 있을 때만
#   ./run.sh --control-backend dynamixel --motor-port /dev/ttyUSB0 --motor-baud 57600
#   ./run.sh --motor-port /dev/ttyUSB0 --motor-baud 57600  Jetson 직결 Dynamixel
#   ./run.sh --motor-port /dev/ttyTHS1 --motor-baud 1000000 Jetson UART 직결
#   ./run.sh --auto-engage    자동 교전 모드
#   ./run.sh --no-laser       레이저 없이
#   ./run.sh --camera 1       CCTV/USB 카메라 번호 지정
#   ./run.sh --camera "rtsp://user:pass@ip/stream"  RTSP CCTV 사용
#   ./run.sh --record-dataset 데이터셋 저장 켜기
#   ./run.sh --dataset-dir /home/jetson/Desktop/date_set 저장 경로 지정
#   ./run.sh --audio-mode off 오디오 방향 트리거 끄기
#   ./run.sh --audio-threshold 0.55  드론소리 감지 민감도 테스트
#   ./run.sh --no-display --audio-mode off  GUI 없이 추적 실행
#   YOLO_MODEL_PATH=/home/jetson/FPGA_CHAN/drone_yolov8s_fromjunmo.pt YOLO_INFER_IMG_SIZE=320 ./run.sh
#   YOLO_DEVICE=cpu YOLO_FAST_DETECT=1 YOLO_INFER_IMG_SIZE=224 YOLO_SKIP_FRAMES=1 ./run.sh --ultra96-port 5006

DEFAULT_ARGS=()
HAS_BACKEND=0
for arg in "$@"; do
    if [[ "$arg" == "--control-backend" || "$arg" == --control-backend=* ]]; then
        HAS_BACKEND=1
        break
    fi
done

if [[ "$HAS_BACKEND" -eq 0 ]]; then
    DEFAULT_ARGS=(
        --control-backend ultra96-udp
        --ultra96-host "${ULTRA96_HOST:-${CRANE_ULTRA96_HOST:-192.168.3.1}}"
        --ultra96-port "${ULTRA96_PORT:-${CRANE_ULTRA96_PORT:-5006}}"
    )
fi

$PYTHON main.py "${DEFAULT_ARGS[@]}" "$@"
