# CRANE Anti-Drone Defense System — Configuration
import os

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Camera ───────────────────────────────────────────────────────
CAMERA_ID     = "auto"
CAMERA_WIDTH  = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS    = 30
CAMERA_FLIP_VERTICAL = True # CCTV 구조물 뒤집힘 보정: 화면 상하 반전

# ── YOLO Model (drone detection) ─────────────────────────────────
# ★ drone_yolov8s_fromjunmo = 준모 Kaggle Tello 1800장 학습 모델 (1-class: tello drone quadcopter)
# ★ TensorRT .engine 우선 로딩 → 없으면 .pt fallback
_drone_engine = os.path.join(_BASE, "drone_yolov8s_fromjunmo.engine")
_drone_pt     = os.path.join(_BASE, "drone_yolov8s_fromjunmo.pt")

if os.path.exists(_drone_engine):
    YOLO_MODEL_PATH = _drone_engine
elif os.path.exists(_drone_pt):
    YOLO_MODEL_PATH = _drone_pt
else:
    raise FileNotFoundError(
        f"드론 탐지 모델을 찾을 수 없습니다!\n"
        f"  확인 경로: {_drone_engine}\n"
        f"            {_drone_pt}"
    )

YOLO_CONF_THRESHOLD = 0.35

# ── Tracking telemetry ───────────────────────────────────────────
TRACK_LOG_ENABLED = True
TRACK_LOG_INTERVAL_SEC = 1.0
MOTOR_STATUS_LOG_ENABLED = False
MOTOR_STATUS_LOG_INTERVAL_SEC = 1.0
MANUAL_MOVE_INTERVAL_SEC = 0.08
MANUAL_OVERRIDE_SEC = 0.30
TARGET_CENTER_SMOOTHING = 0.80
TARGET_MAX_CENTER_STEP_PX = 320
TRACK_MOTOR_MIN_CONF = float(os.getenv("TRACK_MOTOR_MIN_CONF", "0.45"))

# ── Audio trigger (ReSpeaker + local TFLite drone sound model) ───
DRONE_AUDIO_MODEL = os.path.join(_BASE, "drone_audio_detector.tflite")
DRONE_AUDIO_THRESHOLD = float(os.getenv("DRONE_AUDIO_THRESHOLD", "0.70"))
DRONE_AUDIO_CONSECUTIVE = int(os.getenv("DRONE_AUDIO_CONSECUTIVE", "2"))
DRONE_AUDIO_COOLDOWN_SEC = 2.0
DRONE_AUDIO_MIN_RMS = float(os.getenv("DRONE_AUDIO_MIN_RMS", "0.008"))
DRONE_AUDIO_CHANNELS = 4
DRONE_AUDIO_DOA_METHOD = "auto"  # auto|usb|gcc
DRONE_AUDIO_BACKEND = "arecord"
DRONE_AUDIO_ALSA_DEVICE = os.getenv("DRONE_AUDIO_ALSA_DEVICE", "auto")
DRONE_AUDIO_MIC_DISTANCE = 0.065
DRONE_AUDIO_DOA_OFFSET = 0
DRONE_AUDIO_DOA_SIGN = int(os.getenv("DRONE_AUDIO_DOA_SIGN", "1"))
DRONE_AUDIO_PAN_LIMIT_DEG = float(os.getenv("DRONE_AUDIO_PAN_LIMIT_DEG", "90"))
DRONE_AUDIO_SEARCH_TILT = int(os.getenv("DRONE_AUDIO_SEARCH_TILT", "2700"))
DRONE_AUDIO_STATUS_INTERVAL_SEC = 1.0
DRONE_AUDIO_TURN_INTERVAL_SEC = 1.2
DRONE_AUDIO_HIGHPASS_HZ = float(os.getenv("DRONE_AUDIO_HIGHPASS_HZ", "650.0"))
DRONE_AUDIO_MIN_PROP_RATIO = float(os.getenv("DRONE_AUDIO_MIN_PROP_RATIO", "0.42"))

# ── Pan/Tilt Dynamixel XL330-M288-T ──────────────────────────────
PAN_TILT_PORT = "/dev/ttyUSB0"
PAN_TILT_BAUD = 57600
DXL1_ID  = 1
DXL2_ID  = 2
PAN_MIN  = int(os.getenv("PAN_MIN", "0"))
PAN_MAX  = int(os.getenv("PAN_MAX", "4095"))
TILT_MIN = 2340
TILT_MAX = 3048
MOTOR_KP = float(os.getenv("MOTOR_KP", "0.24"))
MOTOR_KD = float(os.getenv("MOTOR_KD", "0.02"))
PAN_DIR  = int(os.getenv("PAN_DIR", "1"))    # +1/-1: pan 좌우 방향 보정
TILT_DIR = int(os.getenv("TILT_DIR", "1"))   # +1/-1: tilt 상하 방향 보정
MOTOR_DEADZONE_PX = 35
MOTOR_SLOW_ZONE_PX = 240
MOTOR_MAX_STEP = int(os.getenv("MOTOR_MAX_STEP", "48"))
MOTOR_CMD_SMOOTHING = 0.55
MOTOR_PROFILE_ACCEL = int(os.getenv("MOTOR_PROFILE_ACCEL", "35"))
MOTOR_PROFILE_VELOCITY = int(os.getenv("MOTOR_PROFILE_VELOCITY", "140"))

# ── Laser GPIO (Option A) ───────────────────────────────────────
LASER_PIN      = 18          # Jetson GPIO BCM pin (relay module)
LASER_ENABLED  = True

# ── Engagement Protocol ─────────────────────────────────────────
DETECT_CONFIRM_FRAMES  = 4
LOCK_HOLD_SECONDS      = 2.0  # 조준 안정 N초 유지 시 LOCKED
LOCK_AIM_THRESHOLD     = 80.0 # 조준 정확도(%) 이 이상이면 LOCK 판정
AUTO_ENGAGE_ENABLED    = False # 자동 교전 모드 (기본 OFF)
FIRE_DURATION_SEC      = 3.0  # 교전 지속 시간
NEUTRALIZED_HOLD_SEC   = 4.0  # 무력화 표시 유지 시간
DRONE_LOST_RESET_SEC   = 7.0  # 3.0→7.0 (드론이 일시적으로 안 보여도 타겟 고정 유지)
