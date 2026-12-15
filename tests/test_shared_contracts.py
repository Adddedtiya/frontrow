"""Unit tests for frozen shared contracts, timing presets, and SQLite WAL schema."""

from __future__ import annotations

from pathlib import Path
import pickle
from unittest.mock import patch

import pytest

from shared.contracts import (
    CameraConfig,
    CameraHealth,
    CommandAction,
    CommandRecord,
    CommandStatus,
    EventPayload,
    EventSeverity,
    FacingMode,
    FramePacket,
    PersonDetectorType,
    StockState,
    TimingPreset,
    load_camera_config,
    replace_file_with_retry,
    resolve_data_path,
    save_camera_config,
    to_relative_posix_path,
    validate_relative_posix_path,
)
from shared.db_schema import initialize_runtime_db
from shared.timing import (
    FAST_TIMING_PRESET,
    QUIET_TIMING_PRESET,
    resolve_timing_config,
)


def _sample_camera_config_dict() -> dict:
    """Return the frozen CameraConfig example from ARCHITECTURE.md."""
    return {
        "schema_version": "1.0",
        "camera_id": "store01_aisle03_cam01",
        "store_id": "store01",
        "aisle": "beverages_snacks",
        "source": {
            "type": "http_jpeg",
            "url": "http://10.0.1.42/snap.jpg",
            "poll_interval_s": 1.0,
            "timeout_s": 2.0,
        },
        "schedule": {
            "timezone": "Asia/Jakarta",
            "open_hhmm": "07:00",
            "close_hhmm": "22:00",
            "min_mean_gray": 25.0,
        },
        "resolution": [1920, 1080],
        "roi_polygon": [[345, 86], [1900, 86], [1900, 778], [345, 778]],
        "empty_shelf_sample_xyxy": [1170, 150, 1380, 300],
        "detector": {
            "person_detector_type": "ssdlite320",
            "person_conf_thresh": 0.35,
            "person_overlap_thresh": 0.15,
            "patch_dist_thresh": 0.23,
            "reduced_frac_thresh": 0.14,
            "none_frac_thresh": 0.72,
            "full_frac_thresh": 0.09,
            "empty_anchor_min_sim": 0.40,
        },
        "timing_preset": "quiet",
        "timing_overrides": {},
        "slots": [
            {
                "slot_id": "S01",
                "sku_id": "8991234567890",
                "sku_name": "Minyakita 1L Pouch",
                "xyxy": [450, 110, 820, 290],
                "facing_mode": "3state",
                "n_items_full": 4,
                "anchor_version": 1,
                "anchored_at": "2026-12-15T00:00:00Z",
                "enabled": True,
            }
        ],
    }


def _sample_event_dict() -> dict:
    """Return the frozen EventPayload example from ARCHITECTURE.md."""
    return {
        "event_id": "evt_01JFK9X2",
        "ts_utc": "2026-12-15T08:14:22Z",
        "store_id": "store01",
        "camera_id": "store01_aisle03_cam01",
        "event_type": "slot_transition",
        "slot_id": "S01",
        "sku_id": "8991234567890",
        "from_state": "full",
        "to_state": "reduced",
        "severity": "action",
        "metrics": {
            "changed_frac": 0.566,
            "empty_sim": 0.416,
            "global_dist": 0.284,
            "grad_diff_ref": 0.312,
            "persisted_s": 16.0,
        },
        "evidence_crop": "snapshots/store01_aisle03_cam01/20261215T081422Z_S01_reduced.jpg",
        "alert_emitted": True,
        "suppressed_reason": None,
    }


def test_frozen_enum_values() -> None:
    """Check that all frozen enum string values match ARCHITECTURE.md."""
    assert [e.value for e in CameraHealth] == [
        "init",
        "active",
        "lights_off",
        "frozen",
        "offline",
        "camera_moved",
    ]
    assert [e.value for e in StockState] == [
        "unknown",
        "full",
        "reduced",
        "none",
        "occluded",
        "needs_check",
    ]
    assert [e.value for e in FacingMode] == ["3state", "binary"]
    assert [e.value for e in TimingPreset] == ["fast", "quiet"]
    assert [e.value for e in PersonDetectorType] == ["ssdlite320", "dfine_nano"]
    assert [e.value for e in EventSeverity] == ["info", "warn", "action"]
    assert [e.value for e in CommandAction] == [
        "reanchor_slot",
        "reload_config",
        "recalibrate",
    ]
    assert [e.value for e in CommandStatus] == ["pending", "done", "failed"]


def test_camera_config_json_round_trip(tmp_path: Path) -> None:
    """Check that CameraConfig saves and loads with identical JSON fields."""
    raw = _sample_camera_config_dict()
    config = CameraConfig.from_dict(raw)
    config_path = tmp_path / "configs" / "cameras" / "cam01.json"

    save_camera_config(config_path, config)
    loaded = load_camera_config(config_path)

    assert loaded == config
    assert loaded.to_dict() == raw


def test_event_payload_jsonl_round_trip() -> None:
    """Check that EventPayload serializes and parses cleanly as JSONL."""
    raw = _sample_event_dict()
    event = EventPayload.from_dict(raw)
    line = event.to_json_line()
    parsed = EventPayload.from_json_line(line)

    assert parsed == event
    assert parsed.to_dict() == raw


def test_event_payload_rejects_invalid_evidence_path() -> None:
    """Check that EventPayload rejects backslashes and absolute paths."""
    raw = _sample_event_dict()
    raw["evidence_crop"] = r"snapshots\cam01\crop.jpg"
    with pytest.raises(ValueError):
        EventPayload.from_dict(raw)

    raw["evidence_crop"] = "/abs/path/crop.jpg"
    with pytest.raises(ValueError):
        EventPayload.from_dict(raw)


def test_command_record_round_trip() -> None:
    """Check that CommandRecord converts cleanly to and from dictionaries."""
    cmd = CommandRecord(
        cmd_id=7,
        ts_utc="2026-12-15T08:15:00Z",
        camera_id="store01_aisle03_cam01",
        slot_id="S01",
        action=CommandAction.REANCHOR_SLOT,
        payload_json='{"source": "ui"}',
        status=CommandStatus.PENDING,
    )
    assert CommandRecord.from_dict(cmd.to_dict()) == cmd


def test_frame_packet_pickle_round_trip() -> None:
    """Check that FramePacket pickles cleanly for spawn worker queues."""
    packet = FramePacket(
        camera_id="store01_aisle03_cam01",
        ts_utc="2026-12-15T08:15:00Z",
        monotonic_ts=1234.5,
        frame_bytes=b"\xff\xd8\xff\xd9",
        health_state=CameraHealth.ACTIVE,
        width=1920,
        height=1080,
        frame_hash="abc123",
    )
    restored = pickle.loads(pickle.dumps(packet))
    assert restored == packet


def test_relative_posix_path_helpers(tmp_path: Path) -> None:
    """Check relative POSIX path conversion, validation, and resolution."""
    crop_path = tmp_path / "snapshots" / "cam01" / "crop.jpg"
    crop_path.parent.mkdir(parents=True, exist_ok=True)
    crop_path.write_bytes(b"jpg")

    rel = to_relative_posix_path(crop_path, tmp_path)
    assert rel == "snapshots/cam01/crop.jpg"
    assert resolve_data_path(tmp_path, rel) == crop_path

    with pytest.raises(ValueError):
        validate_relative_posix_path("../outside.jpg")
    with pytest.raises(ValueError):
        validate_relative_posix_path(r"snapshots\cam01\crop.jpg")
    with pytest.raises(ValueError):
        to_relative_posix_path(tmp_path.parent / "outside.jpg", tmp_path)


def test_replace_file_with_retry_handles_transient_lock(tmp_path: Path) -> None:
    """Check that replace_file_with_retry recovers from transient PermissionError."""
    src_file = tmp_path / "src.tmp"
    dst_file = tmp_path / "dst.json"
    src_file.write_text("ok", encoding="utf-8")

    real_replace = __import__("os").replace
    calls = {"count": 0}

    def flaky_replace(src: Path, dst: Path) -> None:
        calls["count"] += 1
        if calls["count"] < 3:
            raise PermissionError("File is locked.")
        real_replace(src, dst)

    with patch("shared.contracts.os.replace", side_effect=flaky_replace):
        replace_file_with_retry(src_file, dst_file, max_attempts=3, delay_s=0.001)

    assert calls["count"] == 3
    assert dst_file.read_text(encoding="utf-8") == "ok"


def test_timing_presets_and_overrides() -> None:
    """Check frozen fast/quiet preset values and override validation."""
    assert resolve_timing_config("fast") == FAST_TIMING_PRESET
    assert resolve_timing_config(TimingPreset.QUIET) == QUIET_TIMING_PRESET
    assert FAST_TIMING_PRESET.persist_to_reduced_s == 2.0
    assert FAST_TIMING_PRESET.alert_cooldown_none_s == 60.0
    assert QUIET_TIMING_PRESET.persist_to_needs_check_s == 45.0
    assert QUIET_TIMING_PRESET.alert_cooldown_reduced_s == 1800.0

    merged = resolve_timing_config("quiet", {"persist_to_reduced_s": 10.0})
    assert merged.persist_to_reduced_s == 10.0
    assert merged.persist_to_none_s == 25.0

    with pytest.raises(ValueError):
        resolve_timing_config("fast", {"unknown_key": 5.0})
    with pytest.raises(ValueError):
        resolve_timing_config("fast", {"persist_to_full_s": -1.0})


def test_sqlite_wal_schema_initialization(tmp_path: Path) -> None:
    """Check SQLite WAL pragmas and exact frozen table columns."""
    db_path = tmp_path / "state" / "runtime_state.sqlite"
    conn = initialize_runtime_db(db_path)
    try:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        busy_timeout = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        assert str(journal_mode).lower() == "wal"
        assert int(busy_timeout) == 5000

        camera_cols = [row["name"] for row in conn.execute("PRAGMA table_info(camera_state);")]
        slot_cols = [row["name"] for row in conn.execute("PRAGMA table_info(slot_state);")]
        cmd_cols = [row["name"] for row in conn.execute("PRAGMA table_info(commands);")]

        assert camera_cols == [
            "camera_id",
            "health_state",
            "last_frame_ts",
            "last_frame_hash",
            "frozen_since_ts",
            "drift_dx",
            "drift_dy",
            "drift_deg",
        ]
        assert slot_cols == [
            "camera_id",
            "slot_id",
            "state",
            "last_known_stock_state",
            "pending_state",
            "pending_since_ts",
            "occluded_since_ts",
            "last_verified_ts",
            "last_changed_frac",
            "last_alert_ts",
            "last_alert_state",
            "anchor_version",
        ]
        assert cmd_cols == [
            "cmd_id",
            "ts_utc",
            "camera_id",
            "slot_id",
            "action",
            "payload_json",
            "status",
        ]
    finally:
        conn.close()
