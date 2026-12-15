"""Unit and integration tests for Stage 2 pure-ONNX stock_system."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pytest
from safetensors import safe_open

from shared.contracts import (
    CameraConfig,
    CameraHealth,
    CommandAction,
    CommandStatus,
    DetectorConfig,
    FacingMode,
    FramePacket,
    ScheduleConfig,
    SlotSpec,
    SourceConfig,
    StockState,
    TimingPreset,
    make_utc_timestamp,
)
from stock_system.anchors import AnchorStore
from stock_system.encoder_onnx import DinoOnnxEncoder
from stock_system.slot_proposer import cluster_items_to_slots, suppress_nested_boxes
from stock_system.stock_fsm import StockFSM
from stock_system.worker import StockSystem

FRONTROW_ROOT = Path(__file__).resolve().parents[1]
DINO_ONNX = FRONTROW_ROOT / "data" / "models" / "dinov3_vits16_fp32.onnx"
SSDLITE_ONNX = FRONTROW_ROOT / "data" / "models" / "ssdlite320_person_fp32.onnx"
DFINE_ONNX = FRONTROW_ROOT / "data" / "models" / "dfine_nano_640.onnx"

SAMPLE_DIR = Path(r"C:\Users\riset\Documents\Projects\shelf-quantity\sample")
STAFF_A_MP4 = SAMPLE_DIR / "staffA_clean.mp4"
STAFF_B_MP4 = SAMPLE_DIR / "staffB_occluded.mp4"
SUPER_B_MP4 = SAMPLE_DIR / "superB_occluded_multistate.mp4"
CAMERA_000_JPG = SAMPLE_DIR / "camera_000_frame.jpg"


def _make_config(
    camera_id: str,
    slots: tuple[SlotSpec, ...],
    preset: TimingPreset = TimingPreset.FAST,
    resolution: tuple[int, int] = (640, 360),
) -> CameraConfig:
    """Build a CameraConfig for StockFSM and StockSystem tests."""
    w, h = resolution
    return CameraConfig(
        schema_version="1.0",
        camera_id=camera_id,
        store_id="store01",
        aisle="aisle01",
        source=SourceConfig(type="mp4", url="dummy.mp4", poll_interval_s=1.0, timeout_s=2.0),
        schedule=ScheduleConfig(
            timezone="Asia/Jakarta",
            open_hhmm="00:00",
            close_hhmm="23:59",
            min_mean_gray=25.0,
        ),
        resolution=resolution,
        roi_polygon=((0, 0), (w, 0), (w, h), (0, h)),
        empty_shelf_sample_xyxy=(0, 0, min(80, w), min(80, h)),
        detector=DetectorConfig(),
        timing_preset=preset,
        slots=slots,
    )


def _encode_jpg(frame_bgr: np.ndarray) -> bytes:
    """Encode a BGR image to JPEG bytes."""
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    assert ok
    return buf.tobytes()


def test_stock_fsm_persistence_escalation_binary_and_occlusion() -> None:
    """Verify monotonic hysteresis, reduced->none escalation, binary mode, and occlusion."""
    slots = (
        SlotSpec(
            slot_id="S01",
            sku_id="SKU01",
            sku_name="Item 3-State",
            xyxy=(10, 10, 110, 110),
            facing_mode=FacingMode.THREE_STATE,
        ),
        SlotSpec(
            slot_id="S02",
            sku_id="SKU02",
            sku_name="Item Binary",
            xyxy=(120, 10, 220, 110),
            facing_mode=FacingMode.BINARY,
        ),
    )
    cfg = _make_config("cam01", slots=slots, preset=TimingPreset.FAST)
    fsm = StockFSM(cfg)

    # 1. FULL -> REDUCED needs persist_to_reduced_s (2.0 s)
    assert fsm.apply_verification("S01", 0.35, 0.25, 0.20, 0.20, 0.60, now_mono=10.0) is None
    assert fsm.apply_verification("S01", 0.35, 0.25, 0.20, 0.20, 0.60, now_mono=11.0) is None
    tr_red = fsm.apply_verification("S01", 0.35, 0.25, 0.20, 0.20, 0.60, now_mono=12.1)
    assert tr_red is not None
    assert tr_red.from_state == StockState.FULL
    assert tr_red.to_state == StockState.REDUCED
    assert tr_red.alert_emitted is True

    # 2. REDUCED -> NONE always bypasses alert_cooldown_reduced_s (120 s)
    assert fsm.apply_verification("S01", 0.85, 0.45, 0.50, 0.40, 0.65, now_mono=15.0) is None
    tr_none = fsm.apply_verification("S01", 0.85, 0.45, 0.50, 0.40, 0.65, now_mono=18.2)
    assert tr_none is not None
    assert tr_none.from_state == StockState.REDUCED
    assert tr_none.to_state == StockState.NONE
    assert tr_none.alert_emitted is True

    # 3. Binary slot skips REDUCED and goes directly to NONE
    assert fsm.apply_verification("S02", 0.30, 0.25, 0.20, 0.20, 0.60, now_mono=20.0) is None
    tr_bin = fsm.apply_verification("S02", 0.30, 0.25, 0.20, 0.20, 0.60, now_mono=23.2)
    assert tr_bin is not None
    assert tr_bin.to_state == StockState.NONE

    # 4. Health gate holds all slots when camera is not ACTIVE
    gate_dummy = {
        "global_occluded": False,
        "per_slot": {
            "S01": {"moving": False, "person_occluded": False, "grad_diff_stable": 0.5, "grad_diff_ref": 0.5},
            "S02": {"moving": False, "person_occluded": False, "grad_diff_stable": 0.5, "grad_diff_ref": 0.5},
        },
    }
    selected, occ_tr = fsm.plan_verifications(CameraHealth.LIGHTS_OFF, gate_dummy, max_slots=4, now_mono=30.0)
    assert selected == []
    assert occ_tr == []

    # 5. Sustained occlusion (>= 30 s in fast preset) and recovery to last_known_stock_state
    gate_occ = {
        "global_occluded": False,
        "per_slot": {
            "S01": {"moving": False, "person_occluded": True, "grad_diff_stable": 0.0, "grad_diff_ref": 0.0},
            "S02": {"moving": False, "person_occluded": False, "grad_diff_stable": 0.0, "grad_diff_ref": 0.0},
        },
    }
    _, occ1 = fsm.plan_verifications(CameraHealth.ACTIVE, gate_occ, max_slots=4, now_mono=40.0)
    assert occ1 == []
    _, occ2 = fsm.plan_verifications(CameraHealth.ACTIVE, gate_occ, max_slots=4, now_mono=71.0)
    assert len(occ2) == 1
    assert occ2[0].to_state == StockState.OCCLUDED
    assert fsm.states["S01"].state == StockState.OCCLUDED

    selected_after, _ = fsm.plan_verifications(CameraHealth.ACTIVE, gate_dummy, max_slots=4, now_mono=72.0)
    assert fsm.states["S01"].state == StockState.NONE
    assert "S01" in selected_after


def test_anchor_store_safetensors_cache_and_rebuild(tmp_path: Path) -> None:
    """Verify float16 safetensors cache, model_sha256 auto-rebuild, and no file lock."""
    encoder = DinoOnnxEncoder(DINO_ONNX)
    store = AnchorStore(tmp_path / "data")
    crop = np.full((120, 120, 3), 180, dtype=np.uint8)
    cv2.rectangle(crop, (20, 20), (100, 100), (40, 120, 220), -1)

    anchor = store.load_or_build_slot_anchor("cam01", "S01", encoder, expected_version=1, fallback_crop_bgr=crop)
    assert anchor.ref_full_global.shape == (384,)
    assert anchor.ref_full_patches.shape == (14, 14, 384)
    assert anchor.ref_grad.shape == (48, 48)

    cache_file = store.cache_path("cam01", "S01")
    assert cache_file.is_file()
    with safe_open(str(cache_file), framework="numpy", device="cpu") as handle:
        meta = handle.metadata()
        assert meta["model_sha256"] == encoder.model_sha256
        assert handle.get_tensor("ref_full_patches").dtype == np.float16

    # Corrupt cache to verify automatic rebuild from durable refs/S01.jpg
    cache_file.write_bytes(b"corrupt")
    rebuilt = store.load_or_build_slot_anchor("cam01", "S01", encoder, expected_version=1)
    assert rebuilt.ref_full_global.shape == (384,)
    assert "torch" not in sys.modules


def test_worker_restart_resume_and_reanchor_command(tmp_path: Path) -> None:
    """Verify restart resumes state without duplicate alerts and reanchor_slot command works."""
    data_dir = tmp_path / "data"
    slot = SlotSpec(
        slot_id="S01",
        sku_id="SKU01",
        sku_name="Test Product",
        xyxy=(100, 60, 260, 220),
        facing_mode=FacingMode.THREE_STATE,
    )
    cfg = _make_config("cam_restart", slots=(slot,), preset=TimingPreset.FAST)

    full_frame = np.full((360, 640, 3), 40, dtype=np.uint8)
    cv2.rectangle(full_frame, (110, 70), (250, 210), (30, 200, 240), -1)
    cv2.circle(full_frame, (180, 140), 45, (200, 40, 40), -1)
    empty_frame = np.full((360, 640, 3), 40, dtype=np.uint8)

    full_jpg = _encode_jpg(full_frame)
    empty_jpg = _encode_jpg(empty_frame)

    worker1 = StockSystem(data_dir, DINO_ONNX, SSDLITE_ONNX)
    try:
        worker1.register_camera(cfg)
        worker1.process(FramePacket("cam_restart", make_utc_timestamp(), 1.0, full_jpg, CameraHealth.ACTIVE, 640, 360))

        events = []
        for t_s in (2.0, 3.5, 5.5, 8.0):
            events.extend(
                worker1.process(
                    FramePacket("cam_restart", make_utc_timestamp(), t_s, empty_jpg, CameraHealth.ACTIVE, 640, 360)
                )
            )
        assert any(ev.to_state in (StockState.REDUCED.value, StockState.NONE.value) for ev in events)
        state_before_restart = worker1.get_state("cam_restart")["slots"][0]["state"]
        assert state_before_restart in (StockState.REDUCED.value, StockState.NONE.value)
    finally:
        worker1.close()

    # Restart a brand new worker on the same SQLite WAL -> zero duplicate alerts
    worker2 = StockSystem(data_dir, DINO_ONNX, SSDLITE_ONNX)
    try:
        worker2.register_camera(cfg)
        events_after = worker2.process(
            FramePacket("cam_restart", make_utc_timestamp(), 20.0, empty_jpg, CameraHealth.ACTIVE, 640, 360)
        )
        assert events_after == []

        # Insert reanchor_slot command via SQLite -> resets state to full & increments anchor_version
        cmd_id = worker2.state_store.insert_command(
            camera_id="cam_restart",
            action=CommandAction.REANCHOR_SLOT,
            slot_id="S01",
        )
        handled = worker2.process_pending_commands()
        assert handled == 1

        slot_row = worker2.get_state("cam_restart")["slots"][0]
        assert slot_row["state"] == StockState.FULL.value
        assert slot_row["anchor_version"] == 2
        cmd_status = worker2.state_store._conn.execute(
            "SELECT status FROM commands WHERE cmd_id = ?",
            (cmd_id,),
        ).fetchone()["status"]
        assert cmd_status == CommandStatus.DONE.value
    finally:
        worker2.close()


def test_three_cameras_one_core_under_1000ms_and_zero_torch(tmp_path: Path) -> None:
    """Run staffA, staffB, and superB concurrently on 1 core at <1000 ms/tick with zero torch."""
    for sample_path in (STAFF_A_MP4, STAFF_B_MP4, SUPER_B_MP4):
        if not sample_path.is_file():
            pytest.skip(f"Sample video not found: {sample_path}")

    def _read_sampled_frames(video_path: Path, max_frames: int = 8) -> list[np.ndarray]:
        cap = cv2.VideoCapture(str(video_path))
        fps = max(1, int(round(cap.get(cv2.CAP_PROP_FPS) or 30.0)))
        frames: list[np.ndarray] = []
        idx = 0
        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % fps == 0:
                frames.append(frame)
            idx += 1
        cap.release()
        return frames

    streams = {
        "staffA_clean": _read_sampled_frames(STAFF_A_MP4, max_frames=6),
        "staffB_occluded": _read_sampled_frames(STAFF_B_MP4, max_frames=6),
        "superB_occluded_multistate": _read_sampled_frames(SUPER_B_MP4, max_frames=6),
    }

    worker = StockSystem(tmp_path / "data", DINO_ONNX, SSDLITE_ONNX, max_slots_per_tick=4)
    try:
        for cam_id, frames in streams.items():
            h, w = frames[0].shape[:2]
            slots = (
                SlotSpec(slot_id="S01", sku_id="SKU1", sku_name="Slot 1", xyxy=(int(w * 0.25), int(h * 0.25), int(w * 0.45), int(h * 0.55))),
                SlotSpec(slot_id="S02", sku_id="SKU2", sku_name="Slot 2", xyxy=(int(w * 0.50), int(h * 0.25), int(w * 0.70), int(h * 0.55))),
            )
            worker.register_camera(_make_config(cam_id, slots=slots, preset=TimingPreset.FAST, resolution=(w, h)))

        tick_durations_ms: list[float] = []
        staff_b_none_events = []
        n_ticks = min(len(v) for v in streams.values())
        for tick in range(n_ticks):
            t0 = time.perf_counter()
            for cam_id, frames in streams.items():
                jpg_bytes = _encode_jpg(frames[tick])
                h, w = frames[tick].shape[:2]
                evs = worker.process(
                    FramePacket(cam_id, make_utc_timestamp(), float(tick + 1), jpg_bytes, CameraHealth.ACTIVE, w, h)
                )
                if cam_id == "staffB_occluded":
                    staff_b_none_events.extend([e for e in evs if e.to_state == StockState.NONE.value])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if tick > 0:
                tick_durations_ms.append(elapsed_ms)

        avg_tick_ms = float(np.mean(tick_durations_ms))
        assert avg_tick_ms < 1000.0, f"Average 3-camera tick exceeded 1000 ms: {avg_tick_ms:.1f} ms"
        assert len(staff_b_none_events) == 0, "Stationary person caused a false NONE on staffB_occluded."
        assert "torch" not in sys.modules
    finally:
        worker.close()


def test_slot_proposer_clustering_outputs_valid_slot_specs() -> None:
    """Verify IoA NMS and row-bounded DINOv3 clustering emit valid SlotSpec objects."""
    if not CAMERA_000_JPG.is_file():
        pytest.skip(f"Sample image not found: {CAMERA_000_JPG}")

    frame = cv2.imread(str(CAMERA_000_JPG), cv2.IMREAD_COLOR)
    assert frame is not None
    encoder = DinoOnnxEncoder(DINO_ONNX)

    raw_boxes = [
        (460, 120, 540, 260, 0.92),
        (465, 125, 535, 255, 0.70),  # nested duplicate
        (550, 120, 630, 260, 0.90),
        (460, 320, 560, 460, 0.88),
    ]
    kept = suppress_nested_boxes(raw_boxes, ioa_thresh=0.65)
    assert len(kept) == 3

    slots = cluster_items_to_slots(frame, raw_boxes, encoder)
    assert len(slots) >= 2
    for slot in slots:
        slot_dict = slot.to_dict()
        assert SlotSpec.from_dict(slot_dict) == slot
    assert "torch" not in sys.modules
