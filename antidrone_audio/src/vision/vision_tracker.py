"""
vision_tracker.py — 드론 전용 YOLO 탐지기 (속도 최적화)
========================================================
FPS 향상 3가지:
  1. botsort → bytetrack (옵티컬 플로우 제거 → CPU 부하 대폭 감소)
  2. 입력 해상도 imgsz=320 (640 대비 4배 빠름)
  3. 프레임 스킵 (매 N프레임만 추론, 중간은 이전 결과 재사용)
"""
import os
import gc
import time
import torch
import numpy as np
from ultralytics import YOLO

MIN_BOX_HEIGHT = 5
FORCE_CONF_THR = 0.35    # 가장자리/부분 박스도 놓치지 않도록 완화
INFER_IMG_SIZE = 640      # TensorRT 엔진이 640으로 빌드됨 (변경 불가)
SKIP_FRAMES    = 1        # TensorRT 엔진 사용 시 매 프레임 추론해서 빠른 이동 지연 최소화


class VisionDetector:
    def __init__(self, engine_path=None, tracker='bytetrack'):
        # ── CUDA 워밍업 ──
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.zeros(1).cuda()

        self.tracker_type = tracker
        # ★ bytetrack 사용 (botsort는 옵티컬플로우 때문에 느림)
        self._tracker_cfg = "bytetrack.yaml"

        # ── 모델 탐색 ──
        _project = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))  # antidrone_yubin/
        default_candidates = [
            os.path.join(_project, "drone_yolov8s.engine"),             # 1순위: 기존 모델 TensorRT 엔진
            os.path.join(_project, "drone_yolov8s.pt"),                 # 2순위: 친구 모델 PyTorch
            os.path.join(_project, "models", "weight", "best.pt"),      # 3순위: 같은 친구 모델 백업
            os.path.join(_project, "models", "weight", "best.engine"),  # 4순위: 검증 전 엔진 fallback
        ]
        candidates = []
        if engine_path:
            candidates.append(engine_path)
        for path in default_candidates:
            if path not in candidates:
                candidates.append(path)

        self.model = None
        self._model_name = "unknown"

        for path in candidates:
            real = os.path.realpath(path)
            if not os.path.exists(real):
                continue
            name = os.path.basename(path)
            try:
                print(f"[VISION] Loading: {name} ...")
                gc.collect()
                torch.cuda.empty_cache()
                self.model = YOLO(path, task='detect')
                self._model_name = name
                print(f"[VISION] ✓ Loaded: {name}")
                break
            except Exception as e:
                print(f"[VISION] ✗ Failed ({name}): {e}")
                self.model = None
                gc.collect()
                torch.cuda.empty_cache()

        if self.model is None:
            raise RuntimeError("[VISION] 모델을 하나도 로드할 수 없습니다!")

        self._frame_count = 0
        self._last_result = None
        self._last_infer_ms = 0.0
        self._last_track_was_skipped = False
        self._last_box_count = 0

        print(f"[VISION] Conf>={FORCE_CONF_THR} | imgsz={INFER_IMG_SIZE} | "
              f"Skip={SKIP_FRAMES} | Tracker={tracker}")

    def track(self, frame, persist=True):
        self._frame_count += 1
        
        # ★ 프레임 스킵 부활: 130MB 대형 모델의 끔찍한 랙 방지 (2프레임당 1번만 추론)
        if self._frame_count % SKIP_FRAMES != 0 and self._last_result is not None:
            self._last_track_was_skipped = True
            return self._last_result

        started = time.perf_counter()
        res = self.model.track(
            frame,
            persist=persist,
            tracker=self._tracker_cfg,
            verbose=False,
            conf=FORCE_CONF_THR,
            device='cuda:0',
            imgsz=INFER_IMG_SIZE,
            classes=[0],
        )[0]
        self._last_infer_ms = (time.perf_counter() - started) * 1000.0
        self._last_track_was_skipped = False
        
        filtered_res = self._filter_boxes(res)
        self._last_box_count = (
            0 if filtered_res.boxes is None else len(filtered_res.boxes)
        )
        self._last_result = filtered_res
        return filtered_res

    def _filter_boxes(self, res):
        if res.boxes is None or len(res.boxes) == 0:
            return res
        boxes = res.boxes.xyxy.cpu().numpy()
        keep = []
        for i, box in enumerate(boxes):
            h = float(box[3] - box[1])
            if h < MIN_BOX_HEIGHT:
                continue
            keep.append(i)

        if len(keep) == len(boxes):
            return res
        idx = torch.tensor(keep, dtype=torch.long)
        if len(idx) == 0:
            res.boxes = None
        else:
            res.boxes = res.boxes[idx]
        return res
