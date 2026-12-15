"""Pure-ONNX 1-thread person detector for shelf occlusion masking.

Supports SSDLite320 (default, BSD-3) and D-FINE-Nano (optional, Apache-2.0).
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from shared.contracts import PersonDetectorType


def box_overlap_ratio(
    slot_xyxy: tuple[int, int, int, int],
    person_xyxy: tuple[int, int, int, int],
) -> float:
    """Return the fraction of slot area covered by the person box."""
    ax1, ay1, ax2, ay2 = slot_xyxy
    bx1, by1, bx2, by2 = person_xyxy
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter_area = (ix2 - ix1) * (iy2 - iy1)
    slot_area = max(1, (ax2 - ax1) * (ay2 - ay1))
    return float(inter_area / slot_area)


class PersonOnnxDetector:
    """Single-thread pure-ONNX person detector for stationary and moving shoppers."""

    def __init__(
        self,
        onnx_path: Path | str,
        detector_type: PersonDetectorType | str = PersonDetectorType.SSDLITE320,
        conf_threshold: float = 0.35,
        nms_iou_threshold: float = 0.45,
        pad_ratio: float = 0.14,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"Person ONNX file does not exist: {self.onnx_path}.")

        os.environ.setdefault("OMP_NUM_THREADS", "1")
        self.detector_type = (
            detector_type
            if isinstance(detector_type, PersonDetectorType)
            else PersonDetectorType(detector_type)
        )
        self.conf_threshold = float(conf_threshold)
        self.nms_iou_threshold = float(nms_iou_threshold)
        self.pad_ratio = float(pad_ratio)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def detect_persons(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: float | None = None,
    ) -> list[tuple[int, int, int, int, float]]:
        """Return padded person boxes [(x1, y1, x2, y2, score)] in frame coordinates."""
        thresh = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        raw_boxes: list[tuple[float, float, float, float, float]] = []

        if self.detector_type == PersonDetectorType.DFINE_NANO:
            small = cv2.resize(rgb, (640, 640), interpolation=cv2.INTER_LINEAR)
            x_np = np.transpose(small, (2, 0, 1))[None, ...].astype(np.float32) / 255.0
            boxes_cxcywh, scores = self.session.run(None, {self.input_name: x_np})
            for idx in np.where(scores >= thresh)[0]:
                cx, cy, bw, bh = boxes_cxcywh[idx]
                raw_boxes.append(
                    (
                        (cx - 0.5 * bw) * width,
                        (cy - 0.5 * bh) * height,
                        (cx + 0.5 * bw) * width,
                        (cy + 0.5 * bh) * height,
                        float(scores[idx]),
                    )
                )
            scale_x, scale_y = 1.0, 1.0
        else:
            small = cv2.resize(rgb, (320, 320), interpolation=cv2.INTER_AREA)
            scale_x, scale_y = width / 320.0, height / 320.0
            x_np = np.transpose(small, (2, 0, 1))[None, ...].astype(np.float32) / 255.0
            boxes_320, scores = self.session.run(None, {self.input_name: x_np})
            keep = np.where(scores >= thresh)[0]
            if keep.size > 0:
                kept_boxes = boxes_320[keep]
                kept_scores = scores[keep]
                xywh = [
                    [float(box[0]), float(box[1]), float(box[2] - box[0]), float(box[3] - box[1])]
                    for box in kept_boxes
                ]
                nms_idxs = cv2.dnn.NMSBoxes(
                    xywh,
                    kept_scores.tolist(),
                    thresh,
                    self.nms_iou_threshold,
                )
                if len(nms_idxs) > 0:
                    for idx in np.array(nms_idxs).reshape(-1):
                        box = kept_boxes[int(idx)]
                        raw_boxes.append(
                            (
                                float(box[0]),
                                float(box[1]),
                                float(box[2]),
                                float(box[3]),
                                float(kept_scores[int(idx)]),
                            )
                        )

        padded_boxes: list[tuple[int, int, int, int, float]] = []
        for x1, y1, x2, y2, score in raw_boxes:
            fx1, fy1 = x1 * scale_x, y1 * scale_y
            fx2, fy2 = x2 * scale_x, y2 * scale_y
            pad_x = (fx2 - fx1) * self.pad_ratio
            pad_y = (fy2 - fy1) * self.pad_ratio
            ix1 = max(0, int(round(fx1 - pad_x)))
            iy1 = max(0, int(round(fy1 - pad_y)))
            ix2 = min(width, int(round(fx2 + pad_x)))
            iy2 = min(height, int(round(fy2 + pad_y)))
            padded_boxes.append((ix1, iy1, ix2, iy2, score))
        return padded_boxes
