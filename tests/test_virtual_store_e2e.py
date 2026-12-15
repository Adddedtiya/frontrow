"""Stage 5 E2E test: 2-camera, 2-core Virtual Store soak and accuracy scoring."""

from __future__ import annotations

from pathlib import Path
import sys
import time

from orchestrator import Orchestrator

FRONTROW_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = FRONTROW_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from score_virtual_store import load_emitted_events, score_virtual_store
from virtual_store import ScriptedEvent, VirtualStoreServer

MODELS_DIR = FRONTROW_ROOT / "data" / "models"


def test_virtual_store_two_cameras_two_cores_e2e(tmp_path: Path) -> None:
    """Run 2 virtual cameras on 2 spawned cores and score emitted transitions."""
    data_dir = tmp_path / "data"
    scripted = [
        ScriptedEvent(start_s=0.5, end_s=40.0, camera_id="vcam_001", slot_id="S01", kind="none"),
        ScriptedEvent(start_s=0.5, end_s=40.0, camera_id="vcam_002", slot_id="S02", kind="reduced"),
    ]
    server = VirtualStoreServer(
        host="127.0.0.1",
        port=0,
        num_cameras=2,
        events=scripted,
    )
    gt_path = server.write_configs_and_ground_truth(data_dir)
    server.start(start_timeline=False)

    orch = Orchestrator(
        data_dir=data_dir,
        num_workers=2,
        models_dir=MODELS_DIR,
        dispatch_interval_s=0.1,
    )
    try:
        orch.start()
        hb0 = data_dir / "state" / "heartbeat_worker_0.json"
        hb1 = data_dir / "state" / "heartbeat_worker_1.json"
        ready_deadline = time.monotonic() + 25.0
        while time.monotonic() < ready_deadline:
            orch.dispatch_once()
            if hb0.is_file() and hb1.is_file():
                break
            time.sleep(0.15)
        assert hb0.is_file() and hb1.is_file(), "Workers did not initialize FULL baseline."

        server.start_timeline()
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            orch.dispatch_once()
            report = score_virtual_store(data_dir, gt_path)
            if report["matched"] == report["total_expected"]:
                break
            time.sleep(0.15)
    finally:
        orch.stop(timeout_s=10.0)
        server.stop()

    report = score_virtual_store(data_dir, gt_path)
    emitted = load_emitted_events(data_dir)
    assert report["total_expected"] == 2
    assert report["matched"] == 2, f"Expected all 2 scripted events to match, got: {report}, emitted: {emitted}"
    assert report["recall"] == 1.0
    assert (data_dir / "state" / "heartbeat_worker_0.json").is_file()
    assert (data_dir / "state" / "heartbeat_worker_1.json").is_file()
