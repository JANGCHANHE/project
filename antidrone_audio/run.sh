#!/bin/bash
# CRANE Anti-Drone Defense System — 실행 스크립트
cd "$(dirname "$0")"

PYTHON=/home/jetson/yubin/.venv/bin/python3

echo "========================================"
echo "  CRANE ANTI-DRONE DEFENSE SYSTEM"
echo "========================================"

# 사용법:
#   ./run.sh                  기본 실행 (카메라+모터+레이저)
#   ./run.sh --no-motor       모터 없이 디버그
#   ./run.sh --audio-mode off 오디오 방향 트리거 없이
#   ./run.sh --audio-threshold 0.55  드론소리 감지 민감도 테스트

$PYTHON main.py "$@"
