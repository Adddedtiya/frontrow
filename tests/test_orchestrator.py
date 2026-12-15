"""Tests for Stage 3 multi-core spawn orchestrator and drop-oldest queues."""

from __future__ import annotations

from pathlib import Path
import queue
import time

import cv2
import numpy as np

from orchestrator import Orchestrator, push_drop_oldest, shard_camera_paths
from shared.contracts import (
    CameraConfig,
    DetectorConfig,
    ScheduleConfig,
    SlotSpec,
    SourceConfig,
    TimingPreset,
    save_camera_config,
)

FRONTROW_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = FRONTROW_ROOT / "data" / "models"


def test_drop_oldest_queue_prevents_lag_buildup() -> None:
    """Verify maxsize=1 drop-oldest queue drops stale items and keeps the latest."""
    q: queue.Queue[int] = queue.Queue(maxsize=1)
    assert push_drop_oldest(q, 1) is False
    assert push_drop_oldest(q, 2) is True
    assert push_drop_oldest(q, 3) is True
    assert q.qsize() == 1
    assert q.get_nowait() == 3


def test_shard_camera_paths_balances_workers() -> None:
    """Verify camera config paths shard evenly across W workers."""
    paths = [Path(f"cam_{i}.json") for i in range(5)]
    shards = shard_camera_paths(paths, num_workers=2)
    assert len(shards) == 2
    assert len(shards[0]) == 3
    assert len(shards[1]) == 2


def test_orchestrator_spawns_two_workers_and_shuts_down_cleanly(tmp_path: Path) -> None:
    """Start 2 spawned workers on 2 cameras, verify heartbeats, and stop cleanly."""
    data_dir = tmp_path / "data"
    img_path = tmp_path / "shelf.jpg"
    canvas = np.full((360, 640, 3), 140, dtype=np.uint8)
    cv2.rectangle(canvas, (80, 60), (240, 220), (40, 180, 220), -1)
    cv2.imwrite(str(img_path), canvas)

    for cam_id in ("cam_01", "cam_02"):
        cfg = CameraConfig(
            schema_version="1.0",
            camera_id=cam_id,
            store_id="store01",
            aisle="aisle01",
            source=SourceConfig(type="image_file", url=str(img_path), poll_interval_s=0.3, timeout_s=2.0),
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
            timing_preset=TimingPreset.FAST,
            slots=(
                SlotSpec(slot_id="S01", sku_id="SKU01", sku_name="Test Item", xyxy=(80, 60, 240, 220)),
            ),
        )
        save_camera_config(data_dir / "configs" / "cameras" / f"{cam_id}.json", cfg)

    orch = Orchestrator(
        data_dir=data_dir,
        num_workers=2,
        models_dir=MODELS_DIR,
        dispatch_interval_s=0.1,
    )
    orch.start()
    try:
        hb0 = data_dir / "state" / "heartbeat_worker_0.json"
        hb1 = data_dir / "state" / "heartbeat_worker_1.json"
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            orch.dispatch_once()
            if hb0.is_file() and hb1.is_file():
                break
            time.sleep(0.15)
        assert hb0.is_file(), "Worker 0 did not write a heartbeat."
        assert hb1.is_file(), "Worker 1 did not write a heartbeat."
    finally:
        orch.stop(timeout_s=10.0)

    assert len(orch._workers) == 0
