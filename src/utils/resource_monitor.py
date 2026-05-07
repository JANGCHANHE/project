"""
Resource Monitor — Jetson Orin Nano 메모리/CPU 모니터링
"""
import time
import threading

try:
    import psutil
    _PSUTIL_AVAILABLE = True
except ImportError:
    _PSUTIL_AVAILABLE = False

LOW_MEMORY_THRESHOLD_MB = 400
LOG_INTERVAL_SEC        = 30


class ResourceMonitor:
    def __init__(self):
        self.low_memory  = False
        self._stop_event = threading.Event()
        self._thread     = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop_event.set()

    def _run(self):
        if not _PSUTIL_AVAILABLE:
            return
        while not self._stop_event.is_set():
            try:
                vm       = psutil.virtual_memory()
                avail_mb = vm.available // (1024 * 1024)
                self.low_memory = avail_mb < LOW_MEMORY_THRESHOLD_MB
                if self.low_memory:
                    print(f"[WARN] Low memory! avail={avail_mb}MB")
            except Exception:
                pass
            self._stop_event.wait(LOG_INTERVAL_SEC)
