"""Pure-ONNX DINOv3 ViT-S/16 dense patch encoder and Sobel gradient math.

This module runs strictly on onnxruntime, OpenCV, and NumPy with 1 thread.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def compute_file_sha256(file_path: Path | str) -> str:
    """Return the hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def l2_normalize(array: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    """Normalize vectors along one axis with L2 norm."""
    norm = np.linalg.norm(array, axis=axis, keepdims=True)
    return array / np.maximum(norm, eps)


def preprocess_crop_bgr(crop_bgr: np.ndarray, size: int = 224) -> np.ndarray:
    """Resize a BGR crop to ImageNet-normalized NCHW float32 tensor."""
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    arr = resized.astype(np.float32) / 255.0
    nchw = np.transpose(arr, (2, 0, 1))[None, ...]
    return (nchw - IMAGENET_MEAN) / IMAGENET_STD


def compute_grad_descriptor(crop_bgr: np.ndarray, size: int = 48) -> np.ndarray:
    """Return an L2-normalized Sobel gradient magnitude map of shape (size, size)."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    norm = float(np.linalg.norm(mag)) + 1e-6
    return (mag / norm).astype(np.float32)


def grad_distance(grad_a: np.ndarray, grad_b: np.ndarray) -> float:
    """Return cosine distance between two L2-normalized gradient maps."""
    sim = float(np.sum(grad_a * grad_b))
    return float(np.clip(1.0 - sim, 0.0, 2.0))


def compute_patch_distance(
    ref_patches: np.ndarray,
    cur_patches: np.ndarray,
    radius: int = 0,
    patch_thresh: float = 0.23,
) -> dict[str, float | np.ndarray]:
    """Compute dense patch cosine distance with exact r=0 or local matching."""
    height, width, _ = ref_patches.shape
    if radius <= 0:
        sim_map = np.sum(ref_patches * cur_patches, axis=-1)
    else:
        padded = np.pad(
            ref_patches,
            ((radius, radius), (radius, radius), (0, 0)),
            mode="edge",
        )
        sim_map = np.full((height, width), -1.0, dtype=np.float32)
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                shifted = padded[
                    radius + dy : radius + dy + height,
                    radius + dx : radius + dx + width,
                    :,
                ]
                sim = np.sum(shifted * cur_patches, axis=-1)
                sim_map = np.maximum(sim_map, sim)

    dist_map = np.clip(1.0 - sim_map, 0.0, 2.0)
    return {
        "mean_dist": float(dist_map.mean()),
        "p90_dist": float(np.percentile(dist_map, 90)),
        "changed_frac": float((dist_map > patch_thresh).mean()),
        "dist_map": dist_map,
    }


class DinoOnnxEncoder:
    """Single-thread pure-ONNX DINOv3 ViT-S/16 encoder."""

    def __init__(
        self,
        onnx_path: Path | str,
        model_id: str = "dinov3_vits16",
        input_size: int = 224,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"ONNX model file does not exist: {self.onnx_path}.")

        os.environ.setdefault("OMP_NUM_THREADS", "1")
        self.model_id = model_id
        self.input_size = int(input_size)
        self.model_sha256 = compute_file_sha256(self.onnx_path)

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

    def encode_tensor(self, tensor_nchw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run ONNX inference and return L2-normalized global and patch arrays."""
        cls_out, patch_out = self.session.run(None, {self.input_name: tensor_nchw})
        cls_vec = l2_normalize(np.asarray(cls_out[0], dtype=np.float32))
        patches = l2_normalize(np.asarray(patch_out[0], dtype=np.float32))
        return cls_vec, patches

    def encode_crop(self, crop_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Encode one BGR crop into global (384,) and patch (14, 14, 384) vectors."""
        tensor_nchw = preprocess_crop_bgr(crop_bgr, size=self.input_size)
        return self.encode_tensor(tensor_nchw)
