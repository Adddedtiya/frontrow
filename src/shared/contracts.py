"""Frozen data contracts, enums, and file helpers for all subsystems.

This module uses only the Python standard library.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
import time
from typing import Any


class CameraHealth(str, Enum):
    """Frozen health states for a camera stream."""

    INIT = "init"
    ACTIVE = "active"
    LIGHTS_OFF = "lights_off"
    FROZEN = "frozen"
    OFFLINE = "offline"
    CAMERA_MOVED = "camera_moved"


class StockState(str, Enum):
    """Frozen stock states for a shelf slot."""

    UNKNOWN = "unknown"
    FULL = "full"
    REDUCED = "reduced"
    NONE = "none"
    OCCLUDED = "occluded"
    NEEDS_CHECK = "needs_check"


class FacingMode(str, Enum):
    """Frozen facing evaluation modes for a shelf slot."""

    THREE_STATE = "3state"
    BINARY = "binary"


class TimingPreset(str, Enum):
    """Frozen timing preset names."""

    FAST = "fast"
    QUIET = "quiet"


class PersonDetectorType(str, Enum):
    """Frozen person detector model names."""

    SSDLITE320 = "ssdlite320"
    DFINE_NANO = "dfine_nano"


class EventSeverity(str, Enum):
    """Frozen severity levels for emitted events."""

    INFO = "info"
    WARN = "warn"
    ACTION = "action"


class CommandAction(str, Enum):
    """Frozen command names for the SQLite command queue."""

    REANCHOR_SLOT = "reanchor_slot"
    RELOAD_CONFIG = "reload_config"
    RECALIBRATE = "recalibrate"


class CommandStatus(str, Enum):
    """Frozen status values for the SQLite command queue."""

    PENDING = "pending"
    DONE = "done"
    FAILED = "failed"


def make_utc_timestamp(dt: datetime | None = None) -> str:
    """Return a UTC ISO-8601 timestamp string with a Z suffix."""
    current_dt = datetime.now(timezone.utc) if dt is None else dt.astimezone(timezone.utc)
    return current_dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_relative_posix_path(rel_path: str) -> str:
    """Check that a path string is relative, uses forward slashes, and stays local."""
    if not rel_path:
        raise ValueError("The relative path must not be empty.")
    if "\\" in rel_path:
        raise ValueError("The relative path must not contain a backslash.")
    posix_path = PurePosixPath(rel_path)
    if posix_path.is_absolute():
        raise ValueError("The path must be relative, not absolute.")
    if ".." in posix_path.parts:
        raise ValueError("The relative path must not contain parent directory traversal.")
    return posix_path.as_posix()


def to_relative_posix_path(target_path: Path | str, base_dir: Path | str) -> str:
    """Convert a path inside base_dir to a relative POSIX path string."""
    resolved_base = Path(base_dir).resolve()
    resolved_target = Path(target_path).resolve()
    try:
        relative_path = resolved_target.relative_to(resolved_base)
    except ValueError as err:
        raise ValueError("The target path must stay inside the base directory.") from err
    return validate_relative_posix_path(relative_path.as_posix())


def resolve_data_path(base_dir: Path | str, rel_path: str) -> Path:
    """Validate a relative POSIX path and resolve it inside base_dir."""
    clean_path = validate_relative_posix_path(rel_path)
    return Path(base_dir) / Path(*PurePosixPath(clean_path).parts)


def replace_file_with_retry(
    src_path: Path,
    dst_path: Path,
    max_attempts: int = 3,
    delay_s: float = 0.05,
) -> None:
    """Replace dst_path with src_path and retry on Windows lock errors."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")
    for attempt in range(max_attempts):
        try:
            os.replace(src_path, dst_path)
            return
        except PermissionError:
            if attempt == max_attempts - 1:
                raise
            time.sleep(delay_s)


def write_json_atomic(path: Path | str, payload: dict[str, Any]) -> None:
    """Write a JSON object to disk with an atomic file replacement."""
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            tmp_path = Path(handle.name)
        replace_file_with_retry(tmp_path, target_path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def read_json_file(path: Path | str) -> dict[str, Any]:
    """Read a JSON object from a UTF-8 file."""
    target_path = Path(path)
    with target_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("The JSON root value must be an object.")
    return data


def _convert_box_xyxy(raw_box: list[Any] | tuple[Any, ...]) -> tuple[int, int, int, int]:
    """Check and convert a 4-integer bounding box."""
    if len(raw_box) != 4:
        raise ValueError("A bounding box must contain 4 coordinates.")
    x1, y1, x2, y2 = (int(value) for value in raw_box)
    return (x1, y1, x2, y2)


def _convert_point_xy(raw_point: list[Any] | tuple[Any, ...]) -> tuple[int, int]:
    """Check and convert a 2-integer point."""
    if len(raw_point) != 2:
        raise ValueError("A point must contain 2 coordinates.")
    return (int(raw_point[0]), int(raw_point[1]))


@dataclass(frozen=True)
class SourceConfig:
    """Configuration for a camera frame source."""

    type: str
    url: str
    poll_interval_s: float = 1.0
    timeout_s: float = 2.0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dictionary for this source."""
        return {
            "type": self.type,
            "url": self.url,
            "poll_interval_s": self.poll_interval_s,
            "timeout_s": self.timeout_s,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceConfig:
        """Build a SourceConfig from a dictionary."""
        return cls(
            type=str(data["type"]),
            url=str(data["url"]),
            poll_interval_s=float(data.get("poll_interval_s", 1.0)),
            timeout_s=float(data.get("timeout_s", 2.0)),
        )


@dataclass(frozen=True)
class ScheduleConfig:
    """Store operating schedule and darkness threshold."""

    timezone: str
    open_hhmm: str
    close_hhmm: str
    min_mean_gray: float = 25.0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dictionary for this schedule."""
        return {
            "timezone": self.timezone,
            "open_hhmm": self.open_hhmm,
            "close_hhmm": self.close_hhmm,
            "min_mean_gray": self.min_mean_gray,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScheduleConfig:
        """Build a ScheduleConfig from a dictionary."""
        return cls(
            timezone=str(data["timezone"]),
            open_hhmm=str(data["open_hhmm"]),
            close_hhmm=str(data["close_hhmm"]),
            min_mean_gray=float(data.get("min_mean_gray", 25.0)),
        )


@dataclass(frozen=True)
class DetectorConfig:
    """Thresholds and model choice for person masking and stock checks."""

    person_detector_type: PersonDetectorType = PersonDetectorType.SSDLITE320
    person_conf_thresh: float = 0.35
    person_overlap_thresh: float = 0.15
    patch_dist_thresh: float = 0.23
    reduced_frac_thresh: float = 0.14
    none_frac_thresh: float = 0.72
    full_frac_thresh: float = 0.09
    empty_anchor_min_sim: float = 0.40

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dictionary for this detector config."""
        return {
            "person_detector_type": self.person_detector_type.value,
            "person_conf_thresh": self.person_conf_thresh,
            "person_overlap_thresh": self.person_overlap_thresh,
            "patch_dist_thresh": self.patch_dist_thresh,
            "reduced_frac_thresh": self.reduced_frac_thresh,
            "none_frac_thresh": self.none_frac_thresh,
            "full_frac_thresh": self.full_frac_thresh,
            "empty_anchor_min_sim": self.empty_anchor_min_sim,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DetectorConfig:
        """Build a DetectorConfig from a dictionary."""
        raw_detector = data.get("person_detector_type", PersonDetectorType.SSDLITE320.value)
        return cls(
            person_detector_type=PersonDetectorType(raw_detector),
            person_conf_thresh=float(data.get("person_conf_thresh", 0.35)),
            person_overlap_thresh=float(data.get("person_overlap_thresh", 0.15)),
            patch_dist_thresh=float(data.get("patch_dist_thresh", 0.23)),
            reduced_frac_thresh=float(data.get("reduced_frac_thresh", 0.14)),
            none_frac_thresh=float(data.get("none_frac_thresh", 0.72)),
            full_frac_thresh=float(data.get("full_frac_thresh", 0.09)),
            empty_anchor_min_sim=float(data.get("empty_anchor_min_sim", 0.40)),
        )


@dataclass(frozen=True)
class SlotSpec:
    """Frozen specification for one shelf slot."""

    slot_id: str
    sku_id: str
    sku_name: str
    xyxy: tuple[int, int, int, int]
    facing_mode: FacingMode = FacingMode.THREE_STATE
    n_items_full: int = 1
    anchor_version: int = 1
    anchored_at: str = ""
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dictionary for this slot."""
        return {
            "slot_id": self.slot_id,
            "sku_id": self.sku_id,
            "sku_name": self.sku_name,
            "xyxy": list(self.xyxy),
            "facing_mode": self.facing_mode.value,
            "n_items_full": self.n_items_full,
            "anchor_version": self.anchor_version,
            "anchored_at": self.anchored_at,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SlotSpec:
        """Build a SlotSpec from a dictionary."""
        return cls(
            slot_id=str(data["slot_id"]),
            sku_id=str(data["sku_id"]),
            sku_name=str(data["sku_name"]),
            xyxy=_convert_box_xyxy(data["xyxy"]),
            facing_mode=FacingMode(data.get("facing_mode", FacingMode.THREE_STATE.value)),
            n_items_full=int(data.get("n_items_full", 1)),
            anchor_version=int(data.get("anchor_version", 1)),
            anchored_at=str(data.get("anchored_at", "")),
            enabled=bool(data.get("enabled", True)),
        )


@dataclass(frozen=True)
class CameraConfig:
    """Frozen configuration for one camera and its slots."""

    schema_version: str
    camera_id: str
    store_id: str
    aisle: str
    source: SourceConfig
    schedule: ScheduleConfig
    resolution: tuple[int, int]
    roi_polygon: tuple[tuple[int, int], ...]
    empty_shelf_sample_xyxy: tuple[int, int, int, int]
    detector: DetectorConfig
    timing_preset: TimingPreset = TimingPreset.QUIET
    timing_overrides: dict[str, float] = field(default_factory=dict)
    slots: tuple[SlotSpec, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dictionary for this camera config."""
        return {
            "schema_version": self.schema_version,
            "camera_id": self.camera_id,
            "store_id": self.store_id,
            "aisle": self.aisle,
            "source": self.source.to_dict(),
            "schedule": self.schedule.to_dict(),
            "resolution": list(self.resolution),
            "roi_polygon": [list(point) for point in self.roi_polygon],
            "empty_shelf_sample_xyxy": list(self.empty_shelf_sample_xyxy),
            "detector": self.detector.to_dict(),
            "timing_preset": self.timing_preset.value,
            "timing_overrides": dict(self.timing_overrides),
            "slots": [slot.to_dict() for slot in self.slots],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CameraConfig:
        """Build a CameraConfig from a dictionary."""
        raw_overrides = data.get("timing_overrides", {})
        overrides = {str(key): float(val) for key, val in raw_overrides.items()}
        return cls(
            schema_version=str(data["schema_version"]),
            camera_id=str(data["camera_id"]),
            store_id=str(data["store_id"]),
            aisle=str(data["aisle"]),
            source=SourceConfig.from_dict(data["source"]),
            schedule=ScheduleConfig.from_dict(data["schedule"]),
            resolution=_convert_point_xy(data["resolution"]),
            roi_polygon=tuple(_convert_point_xy(pt) for pt in data["roi_polygon"]),
            empty_shelf_sample_xyxy=_convert_box_xyxy(data["empty_shelf_sample_xyxy"]),
            detector=DetectorConfig.from_dict(data["detector"]),
            timing_preset=TimingPreset(data.get("timing_preset", TimingPreset.QUIET.value)),
            timing_overrides=overrides,
            slots=tuple(SlotSpec.from_dict(item) for item in data.get("slots", [])),
        )


def save_camera_config(path: Path | str, config: CameraConfig) -> None:
    """Save a CameraConfig to disk with an atomic JSON write."""
    write_json_atomic(path, config.to_dict())


def load_camera_config(path: Path | str) -> CameraConfig:
    """Load a CameraConfig from a JSON file."""
    return CameraConfig.from_dict(read_json_file(path))


@dataclass(frozen=True)
class FramePacket:
    """Pickle-safe frame packet sent from camera_handler to stock_system."""

    camera_id: str
    ts_utc: str
    monotonic_ts: float
    frame_bytes: bytes
    health_state: CameraHealth
    width: int
    height: int
    frame_hash: str = ""


@dataclass(frozen=True)
class EventPayload:
    """Frozen event record written to daily JSONL event logs."""

    event_id: str
    ts_utc: str
    store_id: str
    camera_id: str
    event_type: str
    slot_id: str | None
    sku_id: str | None
    from_state: str | None
    to_state: str
    severity: EventSeverity
    metrics: dict[str, float]
    evidence_crop: str | None
    alert_emitted: bool
    suppressed_reason: str | None = None

    def __post_init__(self) -> None:
        """Check that evidence_crop uses a valid relative POSIX path."""
        if self.evidence_crop is not None:
            validate_relative_posix_path(self.evidence_crop)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dictionary for this event."""
        return {
            "event_id": self.event_id,
            "ts_utc": self.ts_utc,
            "store_id": self.store_id,
            "camera_id": self.camera_id,
            "event_type": self.event_type,
            "slot_id": self.slot_id,
            "sku_id": self.sku_id,
            "from_state": self.from_state,
            "to_state": self.to_state,
            "severity": self.severity.value,
            "metrics": dict(self.metrics),
            "evidence_crop": self.evidence_crop,
            "alert_emitted": self.alert_emitted,
            "suppressed_reason": self.suppressed_reason,
        }

    def to_json_line(self) -> str:
        """Serialize this event to one compact JSON line."""
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EventPayload:
        """Build an EventPayload from a dictionary."""
        raw_metrics = data.get("metrics", {})
        metrics = {str(key): float(val) for key, val in raw_metrics.items()}
        evidence_crop = data.get("evidence_crop")
        return cls(
            event_id=str(data["event_id"]),
            ts_utc=str(data["ts_utc"]),
            store_id=str(data["store_id"]),
            camera_id=str(data["camera_id"]),
            event_type=str(data["event_type"]),
            slot_id=None if data.get("slot_id") is None else str(data["slot_id"]),
            sku_id=None if data.get("sku_id") is None else str(data["sku_id"]),
            from_state=None if data.get("from_state") is None else str(data["from_state"]),
            to_state=str(data["to_state"]),
            severity=EventSeverity(data["severity"]),
            metrics=metrics,
            evidence_crop=None if evidence_crop is None else str(evidence_crop),
            alert_emitted=bool(data["alert_emitted"]),
            suppressed_reason=(
                None if data.get("suppressed_reason") is None else str(data["suppressed_reason"])
            ),
        )

    @classmethod
    def from_json_line(cls, line: str) -> EventPayload:
        """Build an EventPayload from one JSON line."""
        data = json.loads(line)
        if not isinstance(data, dict):
            raise ValueError("The JSONL line must decode to an object.")
        return cls.from_dict(data)


@dataclass(frozen=True)
class CommandRecord:
    """Frozen command row stored in the SQLite commands table."""

    cmd_id: int | None
    ts_utc: str
    camera_id: str
    slot_id: str | None
    action: CommandAction
    payload_json: str = "{}"
    status: CommandStatus = CommandStatus.PENDING

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dictionary for this command."""
        return {
            "cmd_id": self.cmd_id,
            "ts_utc": self.ts_utc,
            "camera_id": self.camera_id,
            "slot_id": self.slot_id,
            "action": self.action.value,
            "payload_json": self.payload_json,
            "status": self.status.value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CommandRecord:
        """Build a CommandRecord from a dictionary."""
        raw_cmd_id = data.get("cmd_id")
        raw_slot_id = data.get("slot_id")
        return cls(
            cmd_id=None if raw_cmd_id is None else int(raw_cmd_id),
            ts_utc=str(data["ts_utc"]),
            camera_id=str(data["camera_id"]),
            slot_id=None if raw_slot_id is None else str(raw_slot_id),
            action=CommandAction(data["action"]),
            payload_json=str(data.get("payload_json", "{}")),
            status=CommandStatus(data.get("status", CommandStatus.PENDING.value)),
        )
