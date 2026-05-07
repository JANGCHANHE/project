"""Utilities for saving tracked drone frames as YOLO fine-tuning data."""

import json
import os
import time
from datetime import datetime

import cv2


class DroneDatasetRecorder:
    """Save camera frames and YOLO labels while the drone target is visible."""

    def __init__(
            self,
            output_dir,
            class_id=0,
            min_conf=0.0,
            save_interval_sec=0.20,
            save_annotated=True):
        self.output_dir = os.path.abspath(output_dir)
        self.class_id = int(class_id)
        self.min_conf = float(min_conf)
        self.save_interval_sec = float(save_interval_sec)
        self.save_annotated = bool(save_annotated)
        self.images_dir = os.path.join(self.output_dir, "images")
        self.labels_dir = os.path.join(self.output_dir, "labels")
        self.annotated_dir = os.path.join(self.output_dir, "annotated")
        self.pending_images_dir = os.path.join(self.output_dir, "pending", "images")
        self.pending_labels_dir = os.path.join(self.output_dir, "pending", "labels")
        self.pending_annotated_dir = os.path.join(self.output_dir, "pending", "annotated")
        self.rejected_dir = os.path.join(self.output_dir, "rejected")
        self.missed_dir = os.path.join(self.output_dir, "missed")
        self.meta_dir = os.path.join(self.output_dir, "meta")
        self._last_save_time = 0.0
        self._last_pending = None
        self.saved_count = 0
        self.approved_count = 0
        self.rejected_count = 0
        self.missed_count = 0

    def start(self):
        os.makedirs(self.images_dir, exist_ok=True)
        os.makedirs(self.labels_dir, exist_ok=True)
        os.makedirs(self.meta_dir, exist_ok=True)
        os.makedirs(self.pending_images_dir, exist_ok=True)
        os.makedirs(self.pending_labels_dir, exist_ok=True)
        os.makedirs(self.pending_annotated_dir, exist_ok=True)
        os.makedirs(self.rejected_dir, exist_ok=True)
        os.makedirs(self.missed_dir, exist_ok=True)
        if self.save_annotated:
            os.makedirs(self.annotated_dir, exist_ok=True)
        self._write_dataset_yaml()
        print(f"[DATASET] Recording enabled: {self.output_dir}")
        return self

    def record(self, frame, target, frame_index, telemetry=None, threat_info=None):
        if target is None:
            return False
        conf = float(target.get("conf", 0.0))
        if conf < self.min_conf:
            return False

        now = time.time()
        if now - self._last_save_time < self.save_interval_sec:
            return False

        h, w = frame.shape[:2]
        box = self._clip_box(target.get("box"), w, h)
        if box is None:
            return False

        self._last_save_time = now
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        stem = f"drone_{stamp}_f{int(frame_index):06d}"

        image_path = os.path.join(self.pending_images_dir, f"{stem}.jpg")
        label_path = os.path.join(self.pending_labels_dir, f"{stem}.txt")
        meta_path = os.path.join(self.meta_dir, f"{stem}.json")
        annotated_path = os.path.join(self.pending_annotated_dir, f"{stem}.jpg")

        cv2.imwrite(image_path, frame)
        with open(label_path, "w", encoding="utf-8") as f:
            f.write(self._to_yolo_line(box, w, h))

        meta = {
            "image": os.path.relpath(image_path, self.output_dir),
            "label": os.path.relpath(label_path, self.output_dir),
            "frame_index": int(frame_index),
            "timestamp": now,
            "bbox_xyxy": box,
            "confidence": conf,
            "track_id": int(target.get("id", -1)),
            "class_id": self.class_id,
            "frame_width": int(w),
            "frame_height": int(h),
            "telemetry": telemetry or {},
            "threat": threat_info or {},
            "status": "pending",
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        if self.save_annotated:
            annotated = frame.copy()
            self._draw_annotation(annotated, box, conf, target.get("id", -1))
            cv2.imwrite(annotated_path, annotated)

        self.saved_count += 1
        self._last_pending = {
            "stem": stem,
            "image_path": image_path,
            "label_path": label_path,
            "annotated_path": annotated_path,
            "meta_path": meta_path,
        }
        return True

    def approve_latest(self):
        if self._last_pending is None:
            return False
        item = self._last_pending
        stem = item["stem"]
        image_dst = os.path.join(self.images_dir, f"{stem}.jpg")
        label_dst = os.path.join(self.labels_dir, f"{stem}.txt")
        annotated_dst = os.path.join(self.annotated_dir, f"{stem}.jpg")
        self._move_if_exists(item["image_path"], image_dst)
        self._move_if_exists(item["label_path"], label_dst)
        self._move_if_exists(item["annotated_path"], annotated_dst)
        self._update_meta_status(item["meta_path"], "approved")
        self.approved_count += 1
        self._last_pending = None
        return True

    def reject_latest(self):
        if self._last_pending is None:
            return False
        item = self._last_pending
        reject_stem_dir = os.path.join(self.rejected_dir, item["stem"])
        os.makedirs(reject_stem_dir, exist_ok=True)
        self._move_if_exists(item["image_path"], os.path.join(reject_stem_dir, "image.jpg"))
        self._move_if_exists(item["label_path"], os.path.join(reject_stem_dir, "label.txt"))
        self._move_if_exists(item["annotated_path"], os.path.join(reject_stem_dir, "annotated.jpg"))
        self._update_meta_status(item["meta_path"], "rejected")
        self.rejected_count += 1
        self._last_pending = None
        return True

    def record_missed(self, frame, frame_index):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        stem = f"missed_{stamp}_f{int(frame_index):06d}"
        image_path = os.path.join(self.missed_dir, f"{stem}.jpg")
        cv2.imwrite(image_path, frame)
        self.missed_count += 1
        return image_path

    def status(self):
        return {
            "pending_saved": self.saved_count,
            "approved": self.approved_count,
            "rejected": self.rejected_count,
            "missed": self.missed_count,
        }

    def _write_dataset_yaml(self):
        dataset_yaml = os.path.join(self.output_dir, "dataset.yaml")
        if os.path.exists(dataset_yaml):
            return
        with open(dataset_yaml, "w", encoding="utf-8") as f:
            f.write(
                "path: .\n"
                "train: images\n"
                "val: images\n"
                "names:\n"
                f"  {self.class_id}: drone\n"
            )

    def _clip_box(self, box, width, height):
        if not box or len(box) != 4:
            return None
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))
        if x2 <= x1 or y2 <= y1:
            return None
        return [x1, y1, x2, y2]

    def _to_yolo_line(self, box, width, height):
        x1, y1, x2, y2 = box
        cx = ((x1 + x2) / 2.0) / float(width)
        cy = ((y1 + y2) / 2.0) / float(height)
        bw = (x2 - x1) / float(width)
        bh = (y2 - y1) / float(height)
        return f"{self.class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"

    def _draw_annotation(self, frame, box, conf, track_id):
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
        label = f"drone id={track_id} conf={conf:.2f}"
        cv2.putText(
            frame,
            label,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    def _move_if_exists(self, src, dst):
        if not src or not os.path.exists(src):
            return
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.replace(src, dst)

    def _update_meta_status(self, meta_path, status):
        if not meta_path or not os.path.exists(meta_path):
            return
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["status"] = status
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
