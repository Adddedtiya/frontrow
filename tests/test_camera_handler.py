"""Unit and integration tests for Stage 1 camera_handler."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest

from camera_handler.handler import CameraHandler
from camera_handler.health import CameraHealthMonitor, HealthPolicy
from shared.contracts import (
    CameraConfig,
    CameraHealth,
    DetectorConfig,
    ScheduleConfig,
    SourceConfig,
)
from shared.db_schema import open_runtime_db

FRONTROW_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_MP4 = FRONTROW_ROOT / "sample" / "staffA_clean.mp4"


def _make_textured_frame(seed: int = 1, shift_x: int = 0) -> np.ndarray:
    """Create a synthetic textured BGR frame for deterministic ORB tests."""
    rng = np.random.default_rng(seed)
    canvas = np.full((360, 640, 3), 120, dtype=np.uint8)
    for _ in range(120):
        x = int(rng.integers(20, 620))
        y = int(rng.integers(20, 340))
        w = int(rng.integers(10, 45))
        h = int(rng.integers(10, 45))
        color = tuple(int(v) for v in rng.integers(30, 230, size=3))
        cv2.rectangle(canvas, (x, y), (min(639, x + w), min(359, y + h)), color, -1)
    if shift_x != 0:
        matrix = np.float32([[1.0, 0.0, float(shift_x)], [0.0, 1.0, 0.0]])
        canvas = cv2.warpAffine(canvas, matrix, (640, 360), borderMode=cv2.BORDER_REPLICATE)
    return canvas


def _make_camera_config(camera_id: str, source_type: str, url: str) -> CameraConfig:
    """Build a minimal valid CameraConfig for tests."""
    return CameraConfig(
        schema_version="1.0",
        camera_id=camera_id,
        store_id="store01",
        aisle="aisle01",
        source=SourceConfig(type=source_type, url=url, poll_interval_s=1.0, timeout_s=2.0),
        schedule=ScheduleConfig(
            timezone="Asia/Jakarta",
            open_hhmm="00:00",
            close_hhmm="23:59",
            min_mean_gray=25.0,
        ),
        resolution=(640, 360),
        roi_polygon=((0, 0), (640, 0), (640, 360), (0, 360)),
        empty_shelf_sample_xyxy=(0, 0, 64, 64),
        detector=DetectorConfig(),
    )


def test_health_lights_off_darkness_and_schedule() -> None:
    """Check lights_off transitions from low brightness and closed hours."""
    schedule = ScheduleConfig(
        timezone="Asia/Jakarta",
        open_hhmm="07:00",
        close_hhmm="22:00",
        min_mean_gray=25.0,
    )
    monitor = CameraHealthMonitor(schedule=schedule, start_mono=0.0)
    bright_frame = _make_textured_frame(seed=10)
    dark_frame = np.full((360, 640, 3), 5, dtype=np.uint8)

    open_utc = datetime(2026, 12, 15, 3, 0, tzinfo=timezone.utc)  # 10:00 Asia/Jakarta
    closed_utc = datetime(2026, 12, 15, 16, 0, tzinfo=timezone.utc)  # 23:00 Asia/Jakarta

    eval_open = monitor.on_frame(bright_frame, now_mono=1.0, now_utc=open_utc)
    assert eval_open.health_state == CameraHealth.ACTIVE

    eval_dark = monitor.on_frame(dark_frame, now_mono=2.0, now_utc=open_utc)
    assert eval_dark.health_state == CameraHealth.LIGHTS_OFF

    eval_closed = monitor.on_frame(bright_frame, now_mono=3.0, now_utc=closed_utc)
    assert eval_closed.health_state == CameraHealth.LIGHTS_OFF

    eval_recovered = monitor.on_frame(bright_frame, now_mono=4.0, now_utc=open_utc)
    assert eval_recovered.health_state == CameraHealth.ACTIVE


def test_health_frozen_and_recovery() -> None:
    """Check frozen transition after >60 s identical hash and recovery on change."""
    schedule = ScheduleConfig(
        timezone="UTC",
        open_hhmm="00:00",
        close_hhmm="23:59",
        min_mean_gray=25.0,
    )
    monitor = CameraHealthMonitor(
        schedule=schedule,
        policy=HealthPolicy(frozen_timeout_s=60.0),
        start_mono=0.0,
    )
    frame_a = _make_textured_frame(seed=1)
    frame_b = _make_textured_frame(seed=2)

    assert monitor.on_frame(frame_a, now_mono=0.0).health_state == CameraHealth.ACTIVE
    assert monitor.on_frame(frame_a, now_mono=1.0).health_state == CameraHealth.ACTIVE
    assert monitor.on_frame(frame_a, now_mono=59.0).health_state == CameraHealth.ACTIVE
    assert monitor.on_frame(frame_a, now_mono=62.0).health_state == CameraHealth.FROZEN
    assert monitor.on_frame(frame_b, now_mono=63.0).health_state == CameraHealth.ACTIVE


def test_health_offline_and_recovery() -> None:
    """Check offline transition after >30 s failure and recovery on valid frame."""
    schedule = ScheduleConfig(
        timezone="UTC",
        open_hhmm="00:00",
        close_hhmm="23:59",
        min_mean_gray=25.0,
    )
    monitor = CameraHealthMonitor(
        schedule=schedule,
        policy=HealthPolicy(offline_timeout_s=30.0),
        start_mono=0.0,
    )
    frame_a = _make_textured_frame(seed=3)

    assert monitor.on_frame(frame_a, now_mono=10.0).health_state == CameraHealth.ACTIVE
    assert monitor.on_failure(now_mono=25.0).health_state == CameraHealth.ACTIVE
    assert monitor.on_failure(now_mono=41.0).health_state == CameraHealth.OFFLINE
    assert monitor.on_frame(frame_a, now_mono=42.0).health_state == CameraHealth.ACTIVE


def test_health_camera_moved_and_recalibration() -> None:
    """Check camera_moved after 3 shifted frames and recovery after recalibration."""
    schedule = ScheduleConfig(
        timezone="UTC",
        open_hhmm="00:00",
        close_hhmm="23:59",
        min_mean_gray=25.0,
    )
    ref_frame = _make_textured_frame(seed=42, shift_x=0)
    shifted_frame = _make_textured_frame(seed=42, shift_x=30)

    monitor = CameraHealthMonitor(
        schedule=schedule,
        policy=HealthPolicy(
            drift_shift_px_thresh=12.0,
            drift_angle_deg_thresh=1.5,
            drift_confirm_checks=3,
            drift_check_interval_s=0.0,
        ),
        ref_frame_bgr=ref_frame,
        start_mono=0.0,
    )

    assert monitor.on_frame(ref_frame, now_mono=1.0).health_state == CameraHealth.ACTIVE
    assert monitor.on_frame(shifted_frame, now_mono=2.0).health_state == CameraHealth.ACTIVE
    assert monitor.on_frame(shifted_frame, now_mono=3.0).health_state == CameraHealth.ACTIVE
    eval_moved = monitor.on_frame(shifted_frame, now_mono=4.0)
    assert eval_moved.health_state == CameraHealth.CAMERA_MOVED
    assert abs(eval_moved.drift_dx) > 12.0

    assert monitor.set_reference_frame(shifted_frame)
    assert monitor.state == CameraHealth.ACTIVE
    assert monitor.on_frame(shifted_frame, now_mono=5.0).health_state == CameraHealth.ACTIVE


def test_replay_sample_mp4_writes_live_jpeg_and_sqlite_state(tmp_path: Path) -> None:
    """Replay sample MP4 at 1 Hz and verify FramePacket, live JPEG, and SQLite state."""
    if not SAMPLE_MP4.is_file():
        pytest.skip(f"Sample video not found: {SAMPLE_MP4}")

    data_dir = tmp_path / "data"
    config = _make_camera_config("cam_staffA", "mp4", str(SAMPLE_MP4))
    handler = CameraHandler(data_dir=data_dir)
    try:
        handler.add_camera(config)
        packet1 = handler.poll_once("cam_staffA")
        packet2 = handler.poll_once("cam_staffA")

        assert packet1 is not None
        assert packet2 is not None
        assert packet1.camera_id == "cam_staffA"
        assert packet1.health_state == CameraHealth.ACTIVE
        assert packet1.frame_bytes.startswith(b"\xff\xd8")
        assert packet1.width > 0 and packet1.height > 0
        assert packet2.monotonic_ts >= packet1.monotonic_ts

        live_jpg = data_dir / "live" / "cam_staffA.jpg"
        assert live_jpg.is_file()
        assert live_jpg.read_bytes().startswith(b"\xff\xd8")

        conn = open_runtime_db(data_dir / "state" / "runtime_state.sqlite")
        try:
            row = conn.execute(
                "SELECT camera_id, health_state, last_frame_hash FROM camera_state WHERE camera_id = ?",
                ("cam_staffA",),
            ).fetchone()
            assert row is not None
            assert row["health_state"] == CameraHealth.ACTIVE.value
            assert len(row["last_frame_hash"]) == 16
        finally:
            conn.close()
    finally:
        handler.stop()
