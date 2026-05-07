"""
laser.py — GPIO 레이저 포인터 제어 (Option A)
==============================================
Jetson Orin Nano GPIO → 릴레이 모듈 → 5mW 레이저 포인터
GPIO 미사용 환경에서도 안전하게 폴백 (소프트웨어 시뮬레이션)
"""
import time

_GPIO_AVAILABLE = False
try:
    import Jetson.GPIO as GPIO
    _GPIO_AVAILABLE = True
except ImportError:
    pass


class LaserController:
    """레이저 포인터 ON/OFF 제어"""

    def __init__(self, pin: int = 18, enabled: bool = True):
        self.pin     = pin
        self.enabled = enabled and _GPIO_AVAILABLE
        self.active  = False
        self._fire_start = 0.0

        if self.enabled:
            try:
                GPIO.setmode(GPIO.BCM)
                GPIO.setup(self.pin, GPIO.OUT, initial=GPIO.LOW)
                print(f"[LASER] GPIO pin {self.pin} initialized")
            except Exception as e:
                print(f"[LASER] GPIO init failed: {e} → software-only mode")
                self.enabled = False
        else:
            mode = "GPIO unavailable" if not _GPIO_AVAILABLE else "disabled in config"
            print(f"[LASER] Software-only mode ({mode})")

    def fire(self, duration: float = 3.0):
        """레이저 발사 시작"""
        self.active = True
        self._fire_start = time.time()
        if self.enabled:
            try:
                GPIO.output(self.pin, GPIO.HIGH)
            except Exception:
                pass
        print(f"[LASER] ★ FIRING ({duration:.1f}s) ★")

    def tick(self, duration: float = 3.0) -> bool:
        """매 프레임 호출. 발사 시간 초과 시 자동 OFF. 반환: 아직 발사 중이면 True"""
        if not self.active:
            return False
        if time.time() - self._fire_start >= duration:
            self.cease_fire()
            return False
        return True

    def cease_fire(self):
        """레이저 OFF"""
        self.active = False
        if self.enabled:
            try:
                GPIO.output(self.pin, GPIO.LOW)
            except Exception:
                pass

    def set_active(self, active: bool, reason: str = "target"):
        """객체 인식 상태에 맞춰 레이저를 직접 ON/OFF."""
        active = bool(active)
        if self.active == active:
            return

        self.active = active
        if self.enabled:
            try:
                GPIO.output(self.pin, GPIO.HIGH if active else GPIO.LOW)
            except Exception:
                pass
        print(f"[LASER] {'ON' if active else 'OFF'} ({reason})")

    def cleanup(self):
        self.cease_fire()
        if self.enabled:
            try:
                GPIO.cleanup(self.pin)
            except Exception:
                pass
