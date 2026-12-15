"""Slow-path slot proposer CLI wrapping basic_det (DETR-SKU110K + SAHI).

This is the ONLY module allowed to import torch, transformers, or sahi.
Run as a subprocess: uv run python -m stock_system.slot_proposer --image <jpg>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from shared.contracts import FacingMode, SlotSpec, make_utc_timestamp, write_json_atomic
from stock_system.encoder_onnx import DinoOnnxEncoder, l2_normalize


def suppress_nested_boxes(
    boxes: list[tuple[int, int, int, int, float]],
    ioa_thresh: float = 0.65,
) -> list[tuple[int, int, int, int, float]]:
    """Remove duplicate or nested detections using intersection-over-area."""
    if not boxes:
        return []
    ordered = sorted(
        boxes,
        key=lambda box: (box[4], (box[2] - box[0]) * (box[3] - box[1])),
        reverse=True,
    )
    kept: list[tuple[int, int, int, int, float]] = []
    for cand in ordered:
        cx1, cy1, cx2, cy2, _ = cand
        cand_area = max(1, (cx2 - cx1) * (cy2 - cy1))
        suppressed = False
        for ref in kept:
            kx1, ky1, kx2, ky2, _ = ref
            ix1, iy1 = max(cx1, kx1), max(cy1, ky1)
            ix2, iy2 = min(cx2, kx2), min(cy2, ky2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                ref_area = max(1, (kx2 - kx1) * (ky2 - ky1))
                if inter / min(cand_area, ref_area) >= ioa_thresh:
                    suppressed = True
                    break
        if not suppressed:
            kept.append(cand)
    return kept


def cluster_items_to_slots(
    frame_bgr: np.ndarray,
    item_boxes: list[tuple[int, int, int, int, float]],
    encoder: DinoOnnxEncoder,
    roi_polygon: list[tuple[int, int]] | None = None,
    sim_threshold: float = 0.78,
    max_slots: int = 64,
    pad_px: int = 4,
    max_slot_width_frac: float = 0.34,
) -> list[SlotSpec]:
    """Cluster detected item boxes into row-bounded SlotSpec objects."""
    height, width = frame_bgr.shape[:2]
    poly_arr = np.array(roi_polygon, dtype=np.float32) if roi_polygon else None
    filtered: list[tuple[int, int, int, int, float]] = []
    for x1, y1, x2, y2, score in item_boxes:
        box_w, box_h = x2 - x1, y2 - y1
        if box_w < 16 or box_h < 16 or box_w > 0.35 * width or box_h > 0.35 * height:
            continue
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        if poly_arr is not None and cv2.pointPolygonTest(poly_arr, (cx, cy), False) < 0:
            continue
        filtered.append((x1, y1, x2, y2, score))

    filtered = suppress_nested_boxes(filtered, ioa_thresh=0.65)
    if not filtered:
        return []

    embeddings: list[np.ndarray] = []
    for x1, y1, x2, y2, _ in filtered:
        cls_vec, _ = encoder.encode_crop(frame_bgr[y1:y2, x1:x2])
        embeddings.append(cls_vec)
    emb_matrix = np.stack(embeddings, axis=0)

    order_y = sorted(range(len(filtered)), key=lambda idx: 0.5 * (filtered[idx][1] + filtered[idx][3]))
    rows: list[list[int]] = []
    row_meta: list[tuple[float, float]] = []

    for idx in order_y:
        _, y1, _, y2, _ = filtered[idx]
        cy = 0.5 * (y1 + y2)
        box_h = float(y2 - y1)
        placed = False
        for row_idx, (row_cy, row_h) in enumerate(row_meta):
            if abs(cy - row_cy) <= 0.48 * max(row_h, box_h):
                rows[row_idx].append(idx)
                count = len(rows[row_idx])
                row_meta[row_idx] = (
                    (row_cy * (count - 1) + cy) / count,
                    (row_h * (count - 1) + box_h) / count,
                )
                placed = True
                break
        if not placed:
            rows.append([idx])
            row_meta.append((cy, box_h))

    raw_slots: list[tuple[int, int, int, int, int, int]] = []
    max_slot_w = int(width * max_slot_width_frac)

    for row in rows:
        row.sort(key=lambda idx: 0.5 * (filtered[idx][0] + filtered[idx][2]))
        clusters: list[dict] = []
        for idx in row:
            x1, y1, x2, y2, _ = filtered[idx]
            box_w = x2 - x1
            emb = emb_matrix[idx]

            best_cluster = None
            best_sim = -1.0
            for cluster in reversed(clusters[-3:]):
                h_gap = max(0, x1 - cluster["x2"])
                cand_w = max(cluster["x2"], x2) - min(cluster["x1"], x1)
                if h_gap > 0.45 * max(box_w, cluster["avg_w"]) or cand_w > max_slot_w:
                    continue
                sim = float(np.dot(emb, cluster["centroid"]))
                if sim >= sim_threshold and sim > best_sim:
                    best_sim = sim
                    best_cluster = cluster

            if best_cluster is not None:
                best_cluster["idxs"].append(idx)
                best_cluster["x1"] = min(best_cluster["x1"], x1)
                best_cluster["y1"] = min(best_cluster["y1"], y1)
                best_cluster["x2"] = max(best_cluster["x2"], x2)
                best_cluster["y2"] = max(best_cluster["y2"], y2)
                best_cluster["avg_w"] = float(
                    np.mean([filtered[k][2] - filtered[k][0] for k in best_cluster["idxs"]])
                )
                best_cluster["centroid"] = l2_normalize(
                    np.mean(emb_matrix[best_cluster["idxs"]], axis=0)
                )
            else:
                clusters.append(
                    {
                        "idxs": [idx],
                        "centroid": emb,
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "avg_w": float(box_w),
                    }
                )

        for cluster in clusters:
            sx1 = max(0, cluster["x1"] - pad_px)
            sy1 = max(0, cluster["y1"] - pad_px)
            sx2 = min(width, cluster["x2"] + pad_px)
            sy2 = min(height, cluster["y2"] + pad_px)
            area = (sx2 - sx1) * (sy2 - sy1)
            raw_slots.append((area, sx1, sy1, sx2, sy2, len(cluster["idxs"])))

    raw_slots.sort(key=lambda item: -item[0])
    raw_slots = raw_slots[:max_slots]
    raw_slots.sort(key=lambda item: (item[2] // 55, item[1]))

    ts_now = make_utc_timestamp()
    slots: list[SlotSpec] = []
    for index, (_, x1, y1, x2, y2, count) in enumerate(raw_slots, start=1):
        slots.append(
            SlotSpec(
                slot_id=f"S{index:02d}",
                sku_id=f"SKU_{index:02d}",
                sku_name=f"Slot {index:02d}",
                xyxy=(x1, y1, x2, y2),
                facing_mode=FacingMode.BINARY if count <= 1 else FacingMode.THREE_STATE,
                n_items_full=count,
                anchor_version=1,
                anchored_at=ts_now,
                enabled=True,
            )
        )
    return slots


class SlotProposer:
    """Slow-path slot proposer using basic_det (DETR-SKU110K + SAHI) and DINOv3 ONNX."""

    def __init__(
        self,
        basic_det_dir: Path | str,
        dino_onnx_path: Path | str,
        conf_threshold: float = 0.65,
        num_threads: int = 1,
    ) -> None:
        self.basic_det_dir = Path(basic_det_dir)
        self.encoder = DinoOnnxEncoder(dino_onnx_path)
        self.conf_threshold = float(conf_threshold)
        self.num_threads = int(num_threads)
        self._det_model = None

    def _ensure_detector(self) -> None:
        """Load PyTorch DETR-SKU110K and SAHI wrapper on demand."""
        if self._det_model is not None:
            return
        import torch
        from sahi import AutoDetectionModel
        from transformers import DetrForObjectDetection, DetrImageProcessor

        torch.set_num_threads(self.num_threads)
        processor = DetrImageProcessor.from_pretrained(
            str(self.basic_det_dir),
            local_files_only=True,
        )
        model = DetrForObjectDetection.from_pretrained(
            str(self.basic_det_dir),
            local_files_only=True,
        )
        model.eval()
        self._det_model = AutoDetectionModel.from_pretrained(
            model_type="huggingface",
            model=model,
            processor=processor,
            confidence_threshold=self.conf_threshold,
            device="cpu",
        )

    def detect_items(
        self,
        frame_bgr: np.ndarray,
        slice_size: int = 512,
        overlap: float = 0.25,
        max_width: int = 1400,
    ) -> list[tuple[int, int, int, int, float]]:
        """Run SAHI-sliced DETR-SKU110K and return item bounding boxes."""
        self._ensure_detector()
        from sahi.predict import get_sliced_prediction

        height, width = frame_bgr.shape[:2]
        scale = 1.0
        img_for_det = frame_bgr
        if width > max_width:
            scale = max_width / float(width)
            img_for_det = cv2.resize(
                frame_bgr,
                (int(width * scale), int(height * scale)),
                interpolation=cv2.INTER_AREA,
            )

        pil_img = Image.fromarray(cv2.cvtColor(img_for_det, cv2.COLOR_BGR2RGB))
        res = get_sliced_prediction(
            pil_img,
            self._det_model,
            slice_height=slice_size,
            slice_width=slice_size,
            overlap_height_ratio=overlap,
            overlap_width_ratio=overlap,
            verbose=0,
        )
        inv = 1.0 / scale
        boxes: list[tuple[int, int, int, int, float]] = []
        for pred in res.object_prediction_list:
            x1, y1, x2, y2 = pred.bbox.to_xyxy()
            ix1 = max(0, min(width - 1, int(round(x1 * inv))))
            iy1 = max(0, min(height - 1, int(round(y1 * inv))))
            ix2 = max(ix1 + 1, min(width, int(round(x2 * inv))))
            iy2 = max(iy1 + 1, min(height, int(round(y2 * inv))))
            boxes.append((ix1, iy1, ix2, iy2, float(pred.score.value)))
        return boxes

    def propose(
        self,
        frame_bgr: np.ndarray,
        roi_polygon: list[tuple[int, int]] | None = None,
    ) -> list[SlotSpec]:
        """Detect shelf items and cluster them into SlotSpec candidates."""
        item_boxes = self.detect_items(frame_bgr)
        return cluster_items_to_slots(
            frame_bgr=frame_bgr,
            item_boxes=item_boxes,
            encoder=self.encoder,
            roi_polygon=roi_polygon,
        )


def main() -> None:
    """CLI entrypoint for slow-path slot proposal."""
    parser = argparse.ArgumentParser(description="Propose shelf SlotSpec JSON from one image.")
    parser.add_argument("--image", required=True, help="Path to the input shelf JPEG or PNG.")
    parser.add_argument("--dino-onnx", required=True, help="Path to dinov3_vits16_fp32.onnx.")
    parser.add_argument("--basic-det", required=True, help="Path to the local basic_det directory.")
    parser.add_argument("--roi-json", default=None, help="Optional JSON string of ROI polygon points.")
    parser.add_argument("--out", default=None, help="Optional output JSON path.")
    args = parser.parse_args()

    frame_bgr = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if frame_bgr is None:
        raise FileNotFoundError(f"Failed to read image: {args.image}")

    roi_polygon = None
    if args.roi_json:
        raw_pts = json.loads(args.roi_json)
        roi_polygon = [(int(pt[0]), int(pt[1])) for pt in raw_pts]

    proposer = SlotProposer(basic_det_dir=args.basic_det, dino_onnx_path=args.dino_onnx)
    slots = proposer.propose(frame_bgr=frame_bgr, roi_polygon=roi_polygon)
    payload = {"slots": [slot.to_dict() for slot in slots]}

    if args.out:
        write_json_atomic(args.out, payload)
    else:
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
