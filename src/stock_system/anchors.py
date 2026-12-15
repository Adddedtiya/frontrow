"""Durable RGB anchor crops and rebuildable float16 safetensors caches.

This module never holds persistent mmap handles open on .safetensors files.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from shared.contracts import make_utc_timestamp, replace_file_with_retry
from stock_system.encoder_onnx import DinoOnnxEncoder, compute_grad_descriptor


@dataclass(frozen=True)
class SlotAnchor:
    """In-memory float32 tensors for one slot reference anchor."""

    slot_id: str
    ref_full_global: np.ndarray
    ref_full_patches: np.ndarray
    ref_grad: np.ndarray
    anchor_version: int
    anchored_at: str


def _write_jpeg_atomic(target_path: Path, crop_bgr: np.ndarray, quality: int = 92) -> None:
    """Encode a BGR image to JPEG and replace target_path atomically."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"Failed to encode JPEG for {target_path}.")
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(encoded.tobytes())
            handle.flush()
            os.fsync(handle.fileno())
            tmp_path = Path(handle.name)
        replace_file_with_retry(tmp_path, target_path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _write_safetensors_atomic(
    target_path: Path,
    tensors: dict[str, np.ndarray],
    metadata: dict[str, str],
) -> None:
    """Write a safetensors file and replace target_path atomically."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target_path.parent),
        prefix=f".{target_path.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        save_file(tensors, str(tmp_path), metadata=metadata)
        replace_file_with_retry(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class AnchorStore:
    """Manage refs/*.jpg and cache/*.safetensors under data/anchors/<camera_id>/."""

    def __init__(self, data_dir: Path | str) -> None:
        self.data_dir = Path(data_dir)
        self.anchors_root = self.data_dir / "anchors"

    def camera_dir(self, camera_id: str) -> Path:
        """Return the root anchor directory for one camera."""
        return self.anchors_root / camera_id

    def ref_crop_path(self, camera_id: str, slot_id: str) -> Path:
        """Return the durable JPEG crop path for one slot."""
        return self.camera_dir(camera_id) / "refs" / f"{slot_id}.jpg"

    def cache_path(self, camera_id: str, slot_id: str) -> Path:
        """Return the rebuildable safetensors cache path for one slot."""
        return self.camera_dir(camera_id) / "cache" / f"{slot_id}.safetensors"

    def ref_frame_path(self, camera_id: str) -> Path:
        """Return the full-shelf reference frame path for one camera."""
        return self.camera_dir(camera_id) / "ref_frame.jpg"

    def save_ref_frame(self, camera_id: str, frame_bgr: np.ndarray) -> Path:
        """Atomically save ref_frame.jpg for one camera."""
        path = self.ref_frame_path(camera_id)
        _write_jpeg_atomic(path, frame_bgr, quality=90)
        return path

    def load_or_build_slot_anchor(
        self,
        camera_id: str,
        slot_id: str,
        encoder: DinoOnnxEncoder,
        expected_version: int = 1,
        fallback_crop_bgr: np.ndarray | None = None,
    ) -> SlotAnchor:
        """Load a valid cached anchor or rebuild it from refs/<slot_id>.jpg."""
        c_path = self.cache_path(camera_id, slot_id)
        cached = self._try_load_cache(c_path, slot_id, encoder.model_sha256, expected_version)
        if cached is not None:
            return cached

        r_path = self.ref_crop_path(camera_id, slot_id)
        crop_bgr: np.ndarray | None = None
        if r_path.is_file():
            crop_bgr = cv2.imread(str(r_path), cv2.IMREAD_COLOR)
        if crop_bgr is None and fallback_crop_bgr is not None:
            _write_jpeg_atomic(r_path, fallback_crop_bgr)
            crop_bgr = fallback_crop_bgr
        if crop_bgr is None:
            raise FileNotFoundError(
                f"Missing durable anchor crop for {camera_id}/{slot_id}: {r_path}."
            )

        return self._build_and_save_cache(
            camera_id=camera_id,
            slot_id=slot_id,
            crop_bgr=crop_bgr,
            encoder=encoder,
            anchor_version=expected_version,
            anchored_at=make_utc_timestamp(),
        )

    def reanchor_slot(
        self,
        camera_id: str,
        slot_id: str,
        crop_bgr: np.ndarray,
        encoder: DinoOnnxEncoder,
        anchor_version: int,
    ) -> SlotAnchor:
        """Atomically update refs/<slot_id>.jpg and cache/<slot_id>.safetensors."""
        _write_jpeg_atomic(self.ref_crop_path(camera_id, slot_id), crop_bgr)
        return self._build_and_save_cache(
            camera_id=camera_id,
            slot_id=slot_id,
            crop_bgr=crop_bgr,
            encoder=encoder,
            anchor_version=anchor_version,
            anchored_at=make_utc_timestamp(),
        )

    def load_or_build_empty_anchor(
        self,
        camera_id: str,
        encoder: DinoOnnxEncoder,
        fallback_crop_bgr: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Load or rebuild the empty-shelf reference global vector."""
        r_path = self.ref_crop_path(camera_id, "empty_shelf")
        if not r_path.is_file() and fallback_crop_bgr is None:
            return None
        anchor = self.load_or_build_slot_anchor(
            camera_id=camera_id,
            slot_id="empty_shelf",
            encoder=encoder,
            expected_version=1,
            fallback_crop_bgr=fallback_crop_bgr,
        )
        return anchor.ref_full_global

    def _try_load_cache(
        self,
        cache_file: Path,
        slot_id: str,
        expected_sha256: str,
        expected_version: int,
    ) -> SlotAnchor | None:
        """Load tensors into memory and close the safetensors handle immediately."""
        if not cache_file.is_file():
            return None
        try:
            with safe_open(str(cache_file), framework="numpy", device="cpu") as handle:
                meta = handle.metadata() or {}
                if meta.get("model_sha256") != expected_sha256:
                    return None
                if int(meta.get("anchor_version", -1)) != int(expected_version):
                    return None
                ref_global = np.array(
                    handle.get_tensor("ref_full_global"),
                    dtype=np.float32,
                    copy=True,
                )
                ref_patches = np.array(
                    handle.get_tensor("ref_full_patches"),
                    dtype=np.float32,
                    copy=True,
                )
                ref_grad = np.array(
                    handle.get_tensor("ref_grad"),
                    dtype=np.float32,
                    copy=True,
                )
                anchored_at = str(meta.get("anchored_at", ""))
            return SlotAnchor(
                slot_id=slot_id,
                ref_full_global=ref_global,
                ref_full_patches=ref_patches,
                ref_grad=ref_grad,
                anchor_version=int(expected_version),
                anchored_at=anchored_at,
            )
        except Exception:
            return None

    def _build_and_save_cache(
        self,
        camera_id: str,
        slot_id: str,
        crop_bgr: np.ndarray,
        encoder: DinoOnnxEncoder,
        anchor_version: int,
        anchored_at: str,
    ) -> SlotAnchor:
        """Compute DINOv3 and Sobel descriptors and write float16 safetensors."""
        ref_global, ref_patches = encoder.encode_crop(crop_bgr)
        ref_grad = compute_grad_descriptor(crop_bgr, size=48)
        tensors = {
            "ref_full_global": ref_global.astype(np.float16),
            "ref_full_patches": ref_patches.astype(np.float16),
            "ref_grad": ref_grad.astype(np.float16),
        }
        metadata = {
            "model_id": encoder.model_id,
            "model_sha256": encoder.model_sha256,
            "anchor_version": str(int(anchor_version)),
            "anchored_at": anchored_at,
        }
        _write_safetensors_atomic(self.cache_path(camera_id, slot_id), tensors, metadata)
        return SlotAnchor(
            slot_id=slot_id,
            ref_full_global=ref_global.astype(np.float32),
            ref_full_patches=ref_patches.astype(np.float32),
            ref_grad=ref_grad.astype(np.float32),
            anchor_version=int(anchor_version),
            anchored_at=anchored_at,
        )
