"""Tests for Stage 4 FastAPI user_interface endpoints and SQLite command flow."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from shared.contracts import (
    CameraConfig,
    CommandAction,
    DetectorConfig,
    EventPayload,
    EventSeverity,
    ScheduleConfig,
    SlotSpec,
    SourceConfig,
    TimingPreset,
    make_utc_timestamp,
    save_camera_config,
)
from shared.db_schema import initialize_runtime_db
from user_interface.api import create_app


def _seed_camera_env(tmp_path: Path) -> Path:
    """Create a sample camera config, SQLite state, and event JSONL under tmp_path/data."""
    data_dir = tmp_path / "data"
    cfg = CameraConfig(
        schema_version="1.0",
        camera_id="cam_ui_01",
        store_id="store01",
        aisle="beverages",
        source=SourceConfig(type="http_jpeg", url="http://localhost:9000/cam01/snap.jpg"),
        schedule=ScheduleConfig(
            timezone="Asia/Jakarta",
            open_hhmm="07:00",
            close_hhmm="22:00",
            min_mean_gray=25.0,
        ),
        resolution=(640, 360),
        roi_polygon=((10, 10), (630, 10), (630, 350), (10, 350)),
        empty_shelf_sample_xyxy=(20, 20, 80, 80),
        detector=DetectorConfig(),
        timing_preset=TimingPreset.FAST,
        slots=(
            SlotSpec(
                slot_id="S01",
                sku_id="8990001",
                sku_name="Water 600ml",
                xyxy=(100, 80, 260, 220),
            ),
        ),
    )
    save_camera_config(data_dir / "configs" / "cameras" / "cam_ui_01.json", cfg)

    conn = initialize_runtime_db(data_dir / "state" / "runtime_state.sqlite")
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO camera_state (camera_id, health_state, last_frame_ts, last_frame_hash)
                VALUES (?, ?, ?, ?)
                """,
                ("cam_ui_01", "active", 100.0, "0123456789abcdef"),
            )
            conn.execute(
                """
                INSERT INTO slot_state (
                    camera_id, slot_id, state, last_known_stock_state,
                    last_changed_frac, anchor_version
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                ("cam_ui_01", "S01", "reduced", "reduced", 0.42, 1),
            )
    finally:
        conn.close()

    ev_path = data_dir / "events" / "2026-12-15" / "cam_ui_01.jsonl"
    ev_path.parent.mkdir(parents=True, exist_ok=True)
    event = EventPayload(
        event_id="evt_TEST001",
        ts_utc="2026-12-15T08:14:22Z",
        store_id="store01",
        camera_id="cam_ui_01",
        event_type="slot_transition",
        slot_id="S01",
        sku_id="8990001",
        from_state="full",
        to_state="reduced",
        severity=EventSeverity.ACTION,
        metrics={"changed_frac": 0.42},
        evidence_crop="snapshots/cam_ui_01/20261215T081422Z_S01_reduced.jpg",
        alert_emitted=True,
    )
    ev_path.write_text(event.to_json_line() + "\n", encoding="utf-8")
    return data_dir


def test_ui_read_and_command_endpoints(tmp_path: Path) -> None:
    """Verify dashboard HTML, camera state, event filters, config save, and reanchor commands."""
    data_dir = _seed_camera_env(tmp_path)
    app = create_app(data_dir=data_dir)
    client = TestClient(app)

    # 1. Dashboard HTML serves cleanly
    index_res = client.get("/")
    assert index_res.status_code == 200
    assert "Frontrow" in index_res.text
    assert "Restocked / Re-Anchor" in index_res.text

    # 2. Cameras list & state read from SQLite WAL
    cams_res = client.get("/api/cameras")
    assert cams_res.status_code == 200
    cams = cams_res.json()["cameras"]
    assert len(cams) == 1
    assert cams[0]["camera_id"] == "cam_ui_01"
    assert cams[0]["health_state"] == "active"

    state_res = client.get("/api/cameras/cam_ui_01/state")
    assert state_res.status_code == 200
    state_body = state_res.json()
    assert state_body["slots"][0]["slot_id"] == "S01"
    assert state_body["slots"][0]["state"] == "reduced"

    # 3. Events feed filtering
    ev_action = client.get("/api/events?severity=action").json()["events"]
    ev_info = client.get("/api/events?severity=info").json()["events"]
    assert len(ev_action) == 1
    assert ev_action[0]["event_id"] == "evt_TEST001"
    assert len(ev_info) == 0

    # 4. PUT config saves atomically and enqueues reload_config
    updated_cfg = state_body["config"]
    updated_cfg["timing_preset"] = "quiet"
    put_res = client.put("/api/cameras/cam_ui_01/config", json=updated_cfg)
    assert put_res.status_code == 200
    assert put_res.json()["status"] == "saved"

    # 5. Reanchor & recalibrate enqueue SQLite commands
    reanchor_res = client.post("/api/cameras/cam_ui_01/slots/S01/reanchor")
    assert reanchor_res.status_code == 200
    recal_res = client.post("/api/cameras/cam_ui_01/recalibrate")
    assert recal_res.status_code == 200

    conn = initialize_runtime_db(data_dir / "state" / "runtime_state.sqlite")
    try:
        actions = [
            row["action"]
            for row in conn.execute("SELECT action FROM commands ORDER BY cmd_id ASC").fetchall()
        ]
        assert actions == [
            CommandAction.RELOAD_CONFIG.value,
            CommandAction.REANCHOR_SLOT.value,
            CommandAction.RECALIBRATE.value,
        ]
    finally:
        conn.close()
