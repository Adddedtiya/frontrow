"""Pure-ONNX stock inference engine, anchor store, and Stock FSM."""

from stock_system.anchors import AnchorStore, SlotAnchor
from stock_system.encoder_onnx import (
    DinoOnnxEncoder,
    compute_file_sha256,
    compute_grad_descriptor,
    compute_patch_distance,
    grad_distance,
    l2_normalize,
    preprocess_crop_bgr,
)
from stock_system.person_onnx import PersonOnnxDetector, box_overlap_ratio
from stock_system.state_store import PersistedSlotRow, RuntimeStateStore
from stock_system.stock_fsm import SlotRuntimeState, StockFSM, TransitionResult
from stock_system.worker import StockSystem, run_worker_process

__all__ = [
    "AnchorStore",
    "DinoOnnxEncoder",
    "PersistedSlotRow",
    "PersonOnnxDetector",
    "RuntimeStateStore",
    "SlotAnchor",
    "SlotRuntimeState",
    "StockFSM",
    "StockSystem",
    "TransitionResult",
    "box_overlap_ratio",
    "compute_file_sha256",
    "compute_grad_descriptor",
    "compute_patch_distance",
    "grad_distance",
    "l2_normalize",
    "preprocess_crop_bgr",
    "run_worker_process",
]
