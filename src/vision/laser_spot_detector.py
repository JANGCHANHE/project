"""
laser_spot_detector.py — bbox 내부 빨간 레이저 점 검출
=======================================================
드론 target bbox 안에서만 밝은 빨간 소형 connected component를 피격 후보로 본다.
"""
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

import src.config as config


@dataclass
class LaserSpotResult:
    hit_detected: bool
    spot_center: Optional[Tuple[int, int]]
    spot_area: int
    debug_info: Dict[str, object]


class LaserSpotDetector:
    """HSV red mask + connected component 기반 레이저 점 검출기."""

    def __init__(
        self,
        min_area: int = config.LASER_HIT_MIN_AREA,
        max_area: int = config.LASER_HIT_MAX_AREA,
        min_v: int = config.LASER_RED_MIN_V,
        min_s: int = config.LASER_RED_MIN_S,
    ):
        self.min_area = int(min_area)
        self.max_area = int(max_area)
        self.min_v = int(min_v)
        self.min_s = int(min_s)

    def detect(self, frame: np.ndarray, target_bbox: Sequence[int]) -> LaserSpotResult:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = self._clamp_bbox(target_bbox, w, h)
        debug = {
            "bbox": (x1, y1, x2, y2),
            "candidate_count": 0,
            "mask_pixels": 0,
            "reject_reason": None,
        }

        if x2 <= x1 or y2 <= y1:
            debug["reject_reason"] = "empty_bbox"
            return LaserSpotResult(False, None, 0, debug)

        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            debug["reject_reason"] = "empty_roi"
            return LaserSpotResult(False, None, 0, debug)

        mask = self._red_mask(roi)
        mask = self._expand_spot_mask(mask)
        debug["mask_pixels"] = int(cv2.countNonZero(mask))
        return self._result_from_mask(mask, x1, y1, x2, y2, debug)

    def detect_new_spot(
        self,
        frame: np.ndarray,
        target_bbox: Sequence[int],
        baseline_frame: np.ndarray,
    ) -> LaserSpotResult:
        """발사 전 baseline에는 없고 현재 프레임에 새로 생긴 빨간 spot만 검출."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = self._clamp_bbox(target_bbox, w, h)
        debug = {
            "bbox": (x1, y1, x2, y2),
            "candidate_count": 0,
            "mask_pixels": 0,
            "new_mask_pixels": 0,
            "diff_pixels": 0,
            "reject_reason": None,
        }

        if x2 <= x1 or y2 <= y1:
            debug["reject_reason"] = "empty_bbox"
            return LaserSpotResult(False, None, 0, debug)
        if baseline_frame is None or baseline_frame.shape[:2] != frame.shape[:2]:
            debug["reject_reason"] = "invalid_baseline"
            return LaserSpotResult(False, None, 0, debug)

        roi = frame[y1:y2, x1:x2]
        base_roi = baseline_frame[y1:y2, x1:x2]
        if roi.size == 0 or base_roi.size == 0:
            debug["reject_reason"] = "empty_roi"
            return LaserSpotResult(False, None, 0, debug)

        current_red = self._red_mask(roi)
        baseline_red = self._red_mask(base_roi)
        debug["mask_pixels"] = int(cv2.countNonZero(current_red))

        baseline_red = self._dilate_baseline_red(baseline_red)
        new_red = cv2.bitwise_and(current_red, cv2.bitwise_not(baseline_red))

        diff = cv2.absdiff(roi, base_roi)
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        _, diff_mask = cv2.threshold(
            diff_gray, int(config.LASER_FRAME_DIFF_MIN), 255, cv2.THRESH_BINARY
        )
        debug["diff_pixels"] = int(cv2.countNonZero(diff_mask))

        new_red = cv2.bitwise_and(new_red, diff_mask)
        new_red = self._expand_spot_mask(new_red)
        debug["new_mask_pixels"] = int(cv2.countNonZero(new_red))
        return self._result_from_mask(new_red, x1, y1, x2, y2, debug)

    def _result_from_mask(
        self,
        mask: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        debug: Dict[str, object],
    ) -> LaserSpotResult:
        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
        best_area = 0
        best_center = None
        candidate_count = 0
        for label_idx in range(1, num_labels):
            area = int(stats[label_idx, cv2.CC_STAT_AREA])
            if self.min_area <= area <= self.max_area:
                candidate_count += 1
                if area > best_area:
                    cx, cy = centroids[label_idx]
                    best_area = area
                    best_center = (int(round(x1 + cx)), int(round(y1 + cy)))

        debug["candidate_count"] = candidate_count
        if best_center is None:
            debug["reject_reason"] = "no_component_in_area_range"
            return LaserSpotResult(False, None, 0, debug)

        return LaserSpotResult(True, best_center, best_area, debug)

    def _red_mask(self, roi: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        lower_red_1 = np.array([0, self.min_s, self.min_v], dtype=np.uint8)
        upper_red_1 = np.array([10, 255, 255], dtype=np.uint8)
        lower_red_2 = np.array([170, self.min_s, self.min_v], dtype=np.uint8)
        upper_red_2 = np.array([179, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower_red_1, upper_red_1)
        mask |= cv2.inRange(hsv, lower_red_2, upper_red_2)
        return mask

    @staticmethod
    def _expand_spot_mask(mask: np.ndarray) -> np.ndarray:
        kernel = np.ones((3, 3), dtype=np.uint8)
        return cv2.dilate(mask, kernel, iterations=1)

    @staticmethod
    def _dilate_baseline_red(mask: np.ndarray) -> np.ndarray:
        size = max(1, int(config.LASER_BASELINE_RED_DILATE_PX))
        if size % 2 == 0:
            size += 1
        kernel = np.ones((size, size), dtype=np.uint8)
        return cv2.dilate(mask, kernel, iterations=1)

    @staticmethod
    def _clamp_bbox(bbox: Sequence[int], frame_w: int, frame_h: int) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = [int(round(v)) for v in bbox[:4]]
        x1 = max(0, min(frame_w, x1))
        x2 = max(0, min(frame_w, x2))
        y1 = max(0, min(frame_h, y1))
        y2 = max(0, min(frame_h, y2))
        return x1, y1, x2, y2
