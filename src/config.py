# CRANE Anti-Drone Defense System — Configuration
import os

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Camera ───────────────────────────────────────────────────────
CAMERA_ID     = "auto"
CAMERA_WIDTH  = 1280       # 원래 해상도 그대로 사용 (YOLO는 imgsz=320으로 별도 축소)
CAMERA_HEIGHT = 720
CAMERA_FPS    = 30
CAMERA_FOURCC = os.getenv("CAMERA_FOURCC", "MJPG")
CAMERA_FLIP_VERTICAL = True # CCTV 구조물 뒤집힘 보정: 화면 상하 반전

# ── YOLO Model (drone detection) ─────────────────────────────────
# ★ drone_yolov8s_fromjunmo = 준모 Kaggle Tello 1800장 학습 모델 (1-class: tello drone quadcopter)
# ★ TensorRT .engine 우선 로딩 → 없으면 .pt fallback
_drone_engine = os.path.join(_BASE, "drone_yolov8s_fromjunmo.engine")
_drone_pt     = os.path.join(_BASE, "drone_yolov8s_fromjunmo.pt")
_drone_override = os.getenv("YOLO_MODEL_PATH", "").strip()

if _drone_override:
    YOLO_MODEL_PATH = _drone_override
elif os.path.exists(_drone_engine):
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
TRACK_TUNING_LOG_ENABLED = os.getenv("TRACK_TUNING_LOG_ENABLED", "1") == "1"
PERF_LOG_ENABLED = os.getenv("PERF_LOG_ENABLED", "0") == "1"
PERF_LOG_INTERVAL_SEC = float(os.getenv("PERF_LOG_INTERVAL_SEC", "1.0"))
UI_RENDER_INTERVAL_FRAMES = int(os.getenv("UI_RENDER_INTERVAL_FRAMES", "2"))
UI_CAMERA_EVERY_FRAME = os.getenv("UI_CAMERA_EVERY_FRAME", "1") == "1"
MOTOR_STATUS_LOG_ENABLED = False
MOTOR_STATUS_LOG_INTERVAL_SEC = 1.0
MOTOR_ASYNC_ENABLED = os.getenv("MOTOR_ASYNC_ENABLED", "1") == "1"
MOTOR_TARGET_MAX_AGE_SEC = float(os.getenv("MOTOR_TARGET_MAX_AGE_SEC", "0.50"))
MANUAL_MOVE_INTERVAL_SEC = 0.08
MANUAL_OVERRIDE_SEC = 0.30
TARGET_CENTER_SMOOTHING = float(os.getenv("TARGET_CENTER_SMOOTHING", "0.92"))
TARGET_MAX_CENTER_STEP_PX = float(os.getenv("TARGET_MAX_CENTER_STEP_PX", "520"))
TARGET_MOTOR_CENTER_DEAD_BAND_PX = float(os.getenv("TARGET_MOTOR_CENTER_DEAD_BAND_PX", "8"))
TRACK_MOTOR_MAX_VISION_AGE_MS = float(os.getenv("TRACK_MOTOR_MAX_VISION_AGE_MS", "110"))
TRACK_MOTOR_MAX_VISION_LAG_FRAMES = int(os.getenv("TRACK_MOTOR_MAX_VISION_LAG_FRAMES", "4"))
TRACK_MOTOR_JUMP_HOLD_PX = float(os.getenv("TRACK_MOTOR_JUMP_HOLD_PX", "200"))
TRACK_MOTOR_JUMP_CONFIRM_PX = float(os.getenv("TRACK_MOTOR_JUMP_CONFIRM_PX", "90"))
TRACK_MOTOR_MIN_CONF = float(os.getenv("TRACK_MOTOR_MIN_CONF", "0.35"))
TRACK_MOTOR_IN_SCANNING = os.getenv("TRACK_MOTOR_IN_SCANNING", "1") == "1"
TRACK_MOTOR_DIRECT_FOLLOW = os.getenv("TRACK_MOTOR_DIRECT_FOLLOW", "1") == "1"
TRACK_MOTOR_DIRECT_MAX_AGE_MS = float(os.getenv("TRACK_MOTOR_DIRECT_MAX_AGE_MS", "700"))
TRACK_TARGET_MIN_CONF = float(os.getenv("TRACK_TARGET_MIN_CONF", "0.50"))
TRACK_TARGET_MIN_AREA = int(os.getenv("TRACK_TARGET_MIN_AREA", "700"))
TRACK_STICKY_MAX_DIST_PX = float(os.getenv("TRACK_STICKY_MAX_DIST_PX", "10000"))
TRACK_REACQUIRE_AFTER_ABSENT_FRAMES = int(os.getenv("TRACK_REACQUIRE_AFTER_ABSENT_FRAMES", "6"))
TRACK_REACQUIRE_MIN_CONF = float(os.getenv("TRACK_REACQUIRE_MIN_CONF", "0.75"))

# ── Fine-tuning dataset recording ────────────────────────────────
DATASET_RECORD_ENABLED = False
DATASET_OUTPUT_DIR = os.path.join(_BASE, "datasets", "drone_tracking")
DATASET_SAVE_INTERVAL_SEC = 0.20
DATASET_MIN_CONF = 0.55
DATASET_SAVE_ANNOTATED = True

# ── Audio trigger (ReSpeaker + local TFLite Tello sound model) ───
_tello_audio_model = os.path.join(_BASE, "tello_detector.tflite")
_legacy_audio_model = os.path.join(_BASE, "drone_audio_detector.tflite")
DRONE_AUDIO_MODEL = os.getenv(
    "DRONE_AUDIO_MODEL",
    _tello_audio_model if os.path.exists(_tello_audio_model) else _legacy_audio_model,
)
DRONE_AUDIO_CONFIG = os.getenv(
    "DRONE_AUDIO_CONFIG",
    os.path.join(_BASE, "config.json"),
)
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
DRONE_AUDIO_VISION_HOLD_SEC = float(os.getenv("DRONE_AUDIO_VISION_HOLD_SEC", "0.25"))
DRONE_AUDIO_HIGHPASS_HZ = float(os.getenv("DRONE_AUDIO_HIGHPASS_HZ", "650.0"))
DRONE_AUDIO_MIN_PROP_RATIO = float(os.getenv("DRONE_AUDIO_MIN_PROP_RATIO", "0.42"))
DRONE_AUDIO_VERBOSE = os.getenv("DRONE_AUDIO_VERBOSE", "0") == "1"

# ── Pan/Tilt Dynamixel XL330-M288-T ──────────────────────────────
CONTROL_BACKEND = os.getenv("CONTROL_BACKEND", "ultra96-udp")
# Primary PL-less path: ultra96-udp. Optional/debug: fpga-usb|dynamixel
PAN_TILT_PORT = os.getenv("PAN_TILT_PORT", "auto")
PAN_TILT_BAUD = 57600
DXL1_ID  = 1
DXL2_ID  = 2
PAN_MIN  = int(os.getenv("PAN_MIN", "0"))
PAN_MAX  = int(os.getenv("PAN_MAX", "4095"))
TILT_MIN = 2340
TILT_MAX = 3048
MOTOR_KP = float(os.getenv("MOTOR_KP", "0.18"))
MOTOR_KD = float(os.getenv("MOTOR_KD", "0.025"))
PAN_DIR  = int(os.getenv("PAN_DIR", "1"))    # +1/-1: pan 좌우 방향 보정
TILT_DIR = int(os.getenv("TILT_DIR", "1"))   # +1/-1: tilt 상하 방향 보정
MOTOR_DEADZONE_PX = 24     # 중앙 근처에서는 정지해서 지나침 방지
MOTOR_SLOW_ZONE_PX = 210   # 이 범위 안에서는 오차가 줄수록 자동 감속
MOTOR_MAX_STEP = int(os.getenv("MOTOR_MAX_STEP", "34"))
MOTOR_CMD_SMOOTHING = 0.92 # 이전 명령 잔류를 줄여 과도 흔들림 억제
MOTOR_REVERSAL_SETTLE_PX = int(os.getenv("MOTOR_REVERSAL_SETTLE_PX", "130"))
MOTOR_CONTROL_INTERVAL_SEC = float(os.getenv("MOTOR_CONTROL_INTERVAL_SEC", "0.020"))
MOTOR_WRITE_MIN_DELTA_TICK = int(os.getenv("MOTOR_WRITE_MIN_DELTA_TICK", "1"))
MOTOR_PROFILE_ACCEL = int(os.getenv("MOTOR_PROFILE_ACCEL", "90"))
MOTOR_PROFILE_VELOCITY = int(os.getenv("MOTOR_PROFILE_VELOCITY", "280"))

FPGA_USB_PORT = os.getenv("FPGA_USB_PORT", "/dev/ttyACM0")
FPGA_USB_BAUD = int(os.getenv("FPGA_USB_BAUD", "115200"))
FPGA_USB_TX_HZ = float(os.getenv("FPGA_USB_TX_HZ", "100"))

# Jetson -> Ultra96 UDP motor bridge.
# Ultra96 USB Ethernet is currently seen from Jetson as 192.168.3.1.
ULTRA96_HOST = os.getenv(
    "ULTRA96_HOST",
    os.getenv("CRANE_ULTRA96_HOST", "192.168.3.1"),
)
ULTRA96_PORT = int(os.getenv(
    "ULTRA96_PORT",
    os.getenv("CRANE_ULTRA96_PORT", "5006"),
))
ULTRA96_TX_HZ = float(os.getenv("ULTRA96_TX_HZ", "80"))
ULTRA96_MIN_TICK_DELTA = int(os.getenv("ULTRA96_MIN_TICK_DELTA", "1"))
ULTRA96_PING_INTERVAL_SEC = float(os.getenv("ULTRA96_PING_INTERVAL_SEC", "2.0"))

# ── Laser GPIO (Option A) ───────────────────────────────────────
LASER_PIN      = 18          # Jetson GPIO BCM pin (relay module)
LASER_ENABLED  = True
LASER_AUTO_ON_TARGET = os.getenv("LASER_AUTO_ON_TARGET", "1") == "1"

# ── Laser hit detection ─────────────────────────────────────────
LASER_PULSE_DURATION_SEC = 0.18
LASER_HIT_DETECTION_WINDOW_SEC = 0.55
LASER_HIT_REQUIRED_FRAMES = 2
LASER_HIT_MIN_AREA = 2
LASER_HIT_MAX_AREA = 300
LASER_RED_MIN_V = 180
LASER_RED_MIN_S = 80
LASER_FRAME_DIFF_MIN = 25
LASER_BASELINE_RED_DILATE_PX = 9
NO_LASER_SIM_DOT_DURATION_SEC = 0.65

# ── Tello SDK landing command ───────────────────────────────────
TELLO_IP = "192.168.10.1"
TELLO_PORT = 8889
TELLO_COMMAND_TIMEOUT_SEC = 2.0

# ── Engagement Protocol ─────────────────────────────────────────
DETECT_CONFIRM_FRAMES  = 4    # 빠른 Tello 진입을 놓치지 않도록 확인 프레임 완화
LOCK_HOLD_SECONDS      = 2.0  # 조준 안정 N초 유지 시 LOCKED
LOCK_AIM_THRESHOLD     = 80.0 # 조준 정확도(%) 이 이상이면 LOCK 판정
AUTO_ENGAGE_ENABLED    = False # 자동 교전 모드 (기본 OFF)
FIRE_DURATION_SEC      = 3.0  # 교전 지속 시간
NEUTRALIZED_HOLD_SEC   = 4.0  # 무력화 표시 유지 시간
DRONE_LOST_RESET_SEC   = 7.0  # 3.0→7.0 (드론이 일시적으로 안 보여도 타겟 고정 유지)
