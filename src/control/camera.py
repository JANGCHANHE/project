import cv2
import glob
import time
from threading import Thread
import numpy as np
import src.config as config


class CameraStream:
    """CCTV 카메라 스트림 (스레드 분리 + 워치독 재연결)."""

    def __init__(self, camera_id=0):
        self.camera_id       = camera_id
        self.active_source   = None
        self.stream          = None
        self.frame           = None
        self.grabbed         = False
        self.stopped         = False
        self.max_retries     = 5
        self.last_frame_time = time.time()
        self._miss_count     = 0
        self._connect()

    def _candidate_sources(self):
        if self.camera_id not in (None, "auto", "AUTO"):
            return [self.camera_id]

        candidates = []
        candidates.extend(sorted(glob.glob("/dev/v4l/by-id/*Camera*video-index0")))
        candidates.extend(sorted(glob.glob("/dev/v4l/by-path/*video-index0")))
        candidates.extend(sorted(glob.glob("/dev/video*")))
        candidates.extend([0, 1, 2, 3])

        seen = set()
        deduped = []
        for item in candidates:
            key = str(item)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)
        return deduped

    def _open_source(self, source):
        if isinstance(source, str) and not source.isdigit():
            return cv2.VideoCapture(source, cv2.CAP_V4L2)
        return cv2.VideoCapture(int(source), cv2.CAP_V4L2)

    def _connect(self):
        for i in range(self.max_retries):
            if self.stream is not None:
                try:
                    self.stream.release()
                except Exception:
                    pass
            for source in self._candidate_sources():
                print(f"[INFO] 카메라 {source} 연결 시도 중... ({i+1}/{self.max_retries})")
                stream = self._open_source(source)
                if stream.isOpened():
                    if config.CAMERA_FOURCC:
                        fourcc = cv2.VideoWriter_fourcc(*config.CAMERA_FOURCC)
                        stream.set(cv2.CAP_PROP_FOURCC, fourcc)
                    stream.set(cv2.CAP_PROP_FRAME_WIDTH,  config.CAMERA_WIDTH)
                    stream.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
                    stream.set(cv2.CAP_PROP_FPS,          config.CAMERA_FPS)
                    stream.set(cv2.CAP_PROP_BUFFERSIZE,   1)
                    grabbed, frame = stream.read()
                    if grabbed and frame is not None:
                        self.stream = stream
                        self.frame = frame
                        self.grabbed = True
                        self.active_source = source
                        self._miss_count = 0
                        h, w = self.frame.shape[:2]
                        actual_fps = stream.get(cv2.CAP_PROP_FPS)
                        actual_fourcc = int(stream.get(cv2.CAP_PROP_FOURCC))
                        actual_fourcc = "".join(
                            chr((actual_fourcc >> 8 * j) & 0xFF)
                            for j in range(4)
                        ).strip()
                        print(
                            f"[INFO] 카메라 연결 성공 source={source} "
                            f"({w}x{h}) fps={actual_fps:.1f} "
                            f"fourcc={actual_fourcc or 'unknown'}"
                        )
                        self.last_frame_time = time.time()
                        return True
                try:
                    stream.release()
                except Exception:
                    pass
            print(f"[WARN] 카메라 {self.camera_id} 연결 실패. 1.5초 후 재시도...")
            time.sleep(1.5)
        print(f"[ERROR] 카메라 {self.camera_id} 최종 연결 실패.")
        return False

    def start(self):
        Thread(target=self.update, args=(), daemon=True).start()
        return self

    def update(self):
        while not self.stopped:
            if (self.stream is None or not self.stream.isOpened()
                    or (time.time() - self.last_frame_time > 3.0)):
                if not self.stopped:
                    print("[WARN] 카메라 응답 없음 → 재연결...")
                    self._connect()
                    self.last_frame_time = time.time()
                time.sleep(1.0)
                continue
            grabbed, frame = self.stream.read()
            if grabbed and frame is not None:
                self.frame           = frame
                self.grabbed         = True
                self.last_frame_time = time.time()
                self._miss_count     = 0
            else:
                self.grabbed = False
                self._miss_count += 1
                if self._miss_count < 30:
                    time.sleep(0.02)
                    continue
            time.sleep(0.01)

    def read(self):
        if self.frame is None:
            return np.zeros((config.CAMERA_HEIGHT, config.CAMERA_WIDTH, 3), np.uint8)
        frame = self.frame.copy()
        if config.CAMERA_FLIP_VERTICAL:
            frame = cv2.flip(frame, 0)
        return frame

    def stop(self):
        self.stopped = True
        if self.stream and self.stream.isOpened():
            self.stream.release()
