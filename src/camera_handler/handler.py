"""Multi-camera ingestion handler with 1-frame latest ring buffers.

This module writes camera_state to SQLite WAL on health changes and atomically
updates data/live/<camera_id>.jpg for the browser interface.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
from typing import Callable, Iterable

import cv2
import numpy as np

from shared.contracts import (
    CameraConfig,
    CameraHealth,
    FramePacket,
    load_camera_config,
    make_utc_timestamp,
    replace_file_with_retry,
)
from shared.db_schema import initialize_runtime_db

from camera_handler.health import CameraHealthMonitor, HealthEvaluation, HealthPolicy
from camera_handler.sources import (
    DEFAULT_SOURCE_REGISTRY,
    FrameSource,
    SourceError,
    SourceRegistry,
    create_shared_http_client,
)

logger = logging.getLogger(__name__)

HealthChangeCallback = Callable[[str, CameraHealth, CameraHealth], None]


def _encode_jpeg_bytes(frame_bgr: np.ndarray, quality: int = 85) -> bytes:
    """Encode a BGR image to JPEG bytes."""
    clamped_quality = max(1, min(100, int(quality)))
    ok, encoded = cv2.imencode(
        ".jpg",
        frame_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), clamped_quality],
    )
    if not ok:
        raise RuntimeError("Failed to encode frame to JPEG bytes.")
    return encoded.tobytes()


def write_bytes_atomic(target_path: Path, payload: bytes) -> None:
    """Write raw bytes to disk with a Windows-safe atomic replacement."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            tmp_path = Path(handle.name)
        replace_file_with_retry(tmp_path, target_path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


@dataclass
class _CameraSlot:
    """Runtime state and 1-frame drop-oldest ring buffer for one camera."""

    config: CameraConfig
    source: FrameSource
    health_monitor: CameraHealthMonitor
    lock: threading.Lock = field(default_factory=threading.Lock)
    ring_buffer: deque[FramePacket] = field(default_factory=lambda: deque(maxlen=1))
    consecutive_failures: int = 0
    last_error: str | None = None
    next_due_mono: float = 0.0
    in_flight: bool = False
    state_persisted: bool = False
    stream_stop_event: threading.Event = field(default_factory=threading.Event)
    stream_thread: threading.Thread | None = None
    removed: bool = False


class CameraHandler:
    """Thread-safe ingestion manager for 1 to 100+ cameras."""

    def __init__(
        self,
        *,
        data_dir: Path | str | None = None,
        db_path: Path | str | None = None,
        registry: SourceRegistry | None = None,
        health_policy: HealthPolicy | None = None,
        max_poll_workers: int = 32,
        max_backoff_s: float = 15.0,
        jpeg_quality: int = 85,
        on_health_change: HealthChangeCallback | None = None,
    ) -> None:
        if max_poll_workers < 1:
            raise ValueError("max_poll_workers must be at least 1.")
        if max_backoff_s <= 0.0:
            raise ValueError("max_backoff_s must be positive.")

        self._data_dir = Path(data_dir) if data_dir is not None else None
        self._live_dir = self._data_dir / "live" if self._data_dir is not None else None
        if db_path is not None:
            self._db_path: Path | None = Path(db_path)
        elif self._data_dir is not None:
            self._db_path = self._data_dir / "state" / "runtime_state.sqlite"
        else:
            self._db_path = None

        self._db_lock = threading.Lock()
        self._db_conn: sqlite3.Connection | None = None
        if self._db_path is not None:
            self._db_conn = initialize_runtime_db(self._db_path)

        self._registry = registry if registry is not None else DEFAULT_SOURCE_REGISTRY
        self._health_policy = health_policy if health_policy is not None else HealthPolicy()
        self._max_poll_workers = int(max_poll_workers)
        self._max_backoff_s = float(max_backoff_s)
        self._jpeg_quality = int(jpeg_quality)
        self._on_health_change = on_health_change

        self._http_client = create_shared_http_client(
            max_connections=max(64, max_poll_workers * 4)
        )
        self._slots_lock = threading.RLock()
        self._slots: dict[str, _CameraSlot] = {}

        self._stop_event = threading.Event()
        self._wakeup_event = threading.Event()
        self._running = False
        self._poll_executor: ThreadPoolExecutor | None = None
        self._scheduler_thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        """Return True when background ingestion threads are active."""
        return self._running

    def add_camera(
        self,
        config: CameraConfig,
        ref_frame_bgr: np.ndarray | None = None,
    ) -> None:
        """Register one camera and start ingestion if the handler is running."""
        if ref_frame_bgr is None and self._data_dir is not None:
            ref_path = self._data_dir / "anchors" / config.camera_id / "ref_frame.jpg"
            if ref_path.is_file():
                ref_frame_bgr = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)

        source = self._registry.create(config.source, http_client=self._http_client)
        health_monitor = CameraHealthMonitor(
            schedule=config.schedule,
            policy=self._health_policy,
            ref_frame_bgr=ref_frame_bgr,
        )
        slot = _CameraSlot(
            config=config,
            source=source,
            health_monitor=health_monitor,
        )
        with self._slots_lock:
            if config.camera_id in self._slots:
                source.close()
                raise ValueError(f"Camera {config.camera_id!r} is already registered.")
            self._slots[config.camera_id] = slot
            if self._running:
                if source.is_polling:
                    self._assign_staggered_schedule_locked()
                    self._wakeup_event.set()
                else:
                    self._start_stream_worker(slot)

    def remove_camera(self, camera_id: str, timeout_s: float = 2.0) -> bool:
        """Stop and remove one registered camera."""
        with self._slots_lock:
            slot = self._slots.pop(camera_id, None)
            if slot is None:
                return False
            slot.removed = True
            slot.stream_stop_event.set()
            stream_thread = slot.stream_thread

        if stream_thread is not None and stream_thread.is_alive():
            stream_thread.join(timeout=timeout_s)

        with slot.lock:
            try:
                slot.source.close()
            except Exception as exc:
                logger.warning("Failed to close source for %s: %s", camera_id, exc)
        self._wakeup_event.set()
        return True

    def load_from_directory(self, configs_dir: Path | str) -> list[str]:
        """Load all camera JSON configs from configs_dir."""
        cfg_root = Path(configs_dir)
        if not cfg_root.is_dir():
            raise FileNotFoundError(f"Configs directory does not exist: {cfg_root}.")
        loaded_ids: list[str] = []
        for json_path in sorted(cfg_root.glob("*.json")):
            config = load_camera_config(json_path)
            self.add_camera(config)
            loaded_ids.append(config.camera_id)
        return loaded_ids

    def list_cameras(self) -> list[str]:
        """Return all registered camera_id values in sorted order."""
        with self._slots_lock:
            return sorted(self._slots.keys())

    def start(self) -> None:
        """Start staggered polling and stream ingestion for all cameras."""
        with self._slots_lock:
            if self._running:
                return
            self._stop_event.clear()
            self._wakeup_event.clear()
            self._running = True

            self._assign_staggered_schedule_locked()
            self._poll_executor = ThreadPoolExecutor(
                max_workers=self._max_poll_workers,
                thread_name_prefix="cam-poll",
            )
            self._scheduler_thread = threading.Thread(
                target=self._poll_scheduler_loop,
                name="cam-poll-scheduler",
                daemon=True,
            )
            self._scheduler_thread.start()

            for slot in self._slots.values():
                if not slot.source.is_polling:
                    self._start_stream_worker(slot)

    def stop(self, timeout_s: float = 5.0) -> None:
        """Stop all ingestion threads, close sources, and close SQLite."""
        with self._slots_lock:
            slots_snapshot = list(self._slots.values())
            if self._running:
                self._running = False
                self._stop_event.set()
                self._wakeup_event.set()
                for slot in slots_snapshot:
                    slot.stream_stop_event.set()
                scheduler = self._scheduler_thread
                executor = self._poll_executor
                self._scheduler_thread = None
                self._poll_executor = None
            else:
                scheduler = None
                executor = None

        if scheduler is not None and scheduler.is_alive():
            scheduler.join(timeout=timeout_s)
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

        for slot in slots_snapshot:
            if slot.stream_thread is not None and slot.stream_thread.is_alive():
                slot.stream_thread.join(timeout=timeout_s)
            with slot.lock:
                try:
                    slot.source.close()
                except Exception as exc:
                    logger.warning(
                        "Failed to close source for %s: %s",
                        slot.config.camera_id,
                        exc,
                    )

        self._http_client.close()
        with self._db_lock:
            if self._db_conn is not None:
                self._db_conn.close()
                self._db_conn = None

    def get_latest(self, camera_id: str) -> FramePacket | None:
        """Return the latest FramePacket for one camera, or None."""
        with self._slots_lock:
            slot = self._slots.get(camera_id)
        if slot is None:
            return None
        with slot.lock:
            return slot.ring_buffer[-1] if slot.ring_buffer else None

    def get_latest_batch(
        self,
        camera_ids: Iterable[str] | None = None,
    ) -> dict[str, FramePacket]:
        """Return the latest FramePacket for each requested camera."""
        target_ids = list(camera_ids) if camera_ids is not None else self.list_cameras()
        packets: dict[str, FramePacket] = {}
        for camera_id in target_ids:
            packet = self.get_latest(camera_id)
            if packet is not None:
                packets[camera_id] = packet
        return packets

    def poll_once(self, camera_id: str) -> FramePacket | None:
        """Run one synchronous read cycle for one camera and return its packet."""
        with self._slots_lock:
            slot = self._slots.get(camera_id)
        if slot is None:
            return None
        self._execute_single_read(slot)
        return self.get_latest(camera_id)

    def recalibrate_reference(
        self,
        camera_id: str,
        frame_bgr: np.ndarray | None = None,
    ) -> bool:
        """Replace the ORB reference frame for one camera and clear drift."""
        with self._slots_lock:
            slot = self._slots.get(camera_id)
        if slot is None:
            return False

        with slot.lock:
            target = frame_bgr
            if target is None and slot.ring_buffer:
                raw_bytes = slot.ring_buffer[-1].frame_bytes
                if raw_bytes:
                    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
                    target = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if target is None:
                return False
            prev_state = slot.health_monitor.state
            ok = slot.health_monitor.set_reference_frame(target)
            new_state = slot.health_monitor.state
            if self._data_dir is not None and ok:
                ref_path = self._data_dir / "anchors" / camera_id / "ref_frame.jpg"
                write_bytes_atomic(ref_path, _encode_jpeg_bytes(target, self._jpeg_quality))

        if prev_state != new_state:
            self._notify_health_change(camera_id, prev_state, new_state)
        return ok

    def __enter__(self) -> CameraHandler:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()

    def _assign_staggered_schedule_locked(self) -> None:
        """Offset polling camera due times evenly to prevent micro-bursts."""
        polling_slots = [
            slot for slot in self._slots.values() if slot.source.is_polling and not slot.removed
        ]
        count = len(polling_slots)
        if count == 0:
            return
        now = time.monotonic()
        for idx, slot in enumerate(polling_slots):
            interval = slot.config.source.poll_interval_s
            offset = (idx / float(count)) * interval
            with slot.lock:
                if slot.next_due_mono <= 0.0:
                    slot.next_due_mono = now + offset

    def _poll_scheduler_loop(self) -> None:
        """Dispatch due polling cameras to the bounded thread pool."""
        while not self._stop_event.is_set():
            now = time.monotonic()
            next_wake = now + 0.25
            due_slots: list[_CameraSlot] = []

            with self._slots_lock:
                polling_slots = [
                    slot
                    for slot in self._slots.values()
                    if slot.source.is_polling and not slot.removed
                ]
                executor = self._poll_executor

            for slot in polling_slots:
                with slot.lock:
                    if slot.in_flight or slot.removed:
                        continue
                    if slot.next_due_mono <= now:
                        slot.in_flight = True
                        due_slots.append(slot)
                    elif slot.next_due_mono < next_wake:
                        next_wake = slot.next_due_mono

            if executor is not None and not self._stop_event.is_set():
                for slot in due_slots:
                    try:
                        executor.submit(self._run_poll_task, slot)
                    except RuntimeError:
                        with slot.lock:
                            slot.in_flight = False

            wait_s = max(0.005, min(0.25, next_wake - time.monotonic()))
            self._wakeup_event.wait(timeout=wait_s)
            self._wakeup_event.clear()

    def _run_poll_task(self, slot: _CameraSlot) -> None:
        """Run one polling read in the thread pool and schedule the next due time."""
        try:
            if not self._stop_event.is_set() and not slot.removed:
                self._execute_single_read(slot)
        finally:
            now = time.monotonic()
            with slot.lock:
                interval = slot.config.source.poll_interval_s
                if slot.consecutive_failures > 0:
                    exponent = min(slot.consecutive_failures, 4)
                    delay = min(self._max_backoff_s, interval * (2.0**exponent))
                else:
                    delay = interval
                slot.next_due_mono = now + delay
                slot.in_flight = False

    def _start_stream_worker(self, slot: _CameraSlot) -> None:
        """Start one reader thread for a continuous stream source."""
        slot.stream_stop_event.clear()
        thread = threading.Thread(
            target=self._stream_worker_loop,
            args=(slot,),
            name=f"cam-stream-{slot.config.camera_id[:20]}",
            daemon=True,
        )
        slot.stream_thread = thread
        thread.start()

    def _stream_worker_loop(self, slot: _CameraSlot) -> None:
        """Read one streaming source continuously with reconnect backoff."""
        backoff_s = 0.5
        while not self._stop_event.is_set() and not slot.stream_stop_event.is_set():
            if not slot.source.is_open:
                try:
                    slot.source.open()
                    backoff_s = 0.5
                except Exception as exc:
                    self._record_failure(slot, str(exc))
                    self._wait_stream(slot, backoff_s)
                    backoff_s = min(self._max_backoff_s, backoff_s * 2.0)
                    continue

            ok = self._execute_single_read(slot)
            if not ok:
                try:
                    slot.source.close()
                except Exception:
                    pass
                self._wait_stream(slot, backoff_s)
                backoff_s = min(self._max_backoff_s, backoff_s * 2.0)
                continue
            backoff_s = 0.5

    def _wait_stream(self, slot: _CameraSlot, seconds: float) -> None:
        """Sleep inside a stream loop while checking stop events."""
        deadline = time.monotonic() + max(0.0, seconds)
        while not self._stop_event.is_set() and not slot.stream_stop_event.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return
            slot.stream_stop_event.wait(timeout=min(remaining, 0.2))

    def _execute_single_read(self, slot: _CameraSlot) -> bool:
        """Read one frame, update health, write live preview, and push packet."""
        try:
            frame_bgr, raw_jpeg = slot.source.read()
        except SourceError as exc:
            self._record_failure(slot, str(exc))
            return False
        except Exception as exc:
            self._record_failure(slot, f"Unexpected read error: {exc}")
            return False

        frame_bytes = (
            raw_jpeg
            if raw_jpeg is not None
            else _encode_jpeg_bytes(frame_bgr, self._jpeg_quality)
        )
        now_mono = time.monotonic()
        now_utc = make_utc_timestamp()
        height, width = frame_bgr.shape[:2]

        with slot.lock:
            prev_state = slot.health_monitor.state
            evaluation = slot.health_monitor.on_frame(frame_bgr, now_mono=now_mono)
            slot.consecutive_failures = 0
            slot.last_error = None
            packet = FramePacket(
                camera_id=slot.config.camera_id,
                ts_utc=now_utc,
                monotonic_ts=now_mono,
                frame_bytes=frame_bytes,
                health_state=evaluation.health_state,
                width=width,
                height=height,
                frame_hash=evaluation.frame_hash,
            )
            slot.ring_buffer.append(packet)
            new_state = evaluation.health_state
            should_persist = (prev_state != new_state) or (not slot.state_persisted)
            slot.state_persisted = True

        if self._live_dir is not None:
            live_path = self._live_dir / f"{slot.config.camera_id}.jpg"
            try:
                write_bytes_atomic(live_path, frame_bytes)
            except Exception as exc:
                logger.warning("Failed to write live JPEG for %s: %s", slot.config.camera_id, exc)

        if should_persist:
            self._persist_camera_state(slot.config.camera_id, now_mono, evaluation)

        if prev_state != new_state:
            self._notify_health_change(slot.config.camera_id, prev_state, new_state)
        return True

    def _record_failure(self, slot: _CameraSlot, error_message: str) -> None:
        """Record one read failure and persist offline state on transition."""
        now_mono = time.monotonic()
        now_utc = make_utc_timestamp()
        with slot.lock:
            prev_state = slot.health_monitor.state
            evaluation = slot.health_monitor.on_failure(now_mono=now_mono)
            slot.consecutive_failures += 1
            slot.last_error = error_message
            last_packet = slot.ring_buffer[-1] if slot.ring_buffer else None
            width = last_packet.width if last_packet is not None else 0
            height = last_packet.height if last_packet is not None else 0
            slot.ring_buffer.append(
                FramePacket(
                    camera_id=slot.config.camera_id,
                    ts_utc=now_utc,
                    monotonic_ts=now_mono,
                    frame_bytes=b"",
                    health_state=evaluation.health_state,
                    width=width,
                    height=height,
                    frame_hash=evaluation.frame_hash,
                )
            )
            new_state = evaluation.health_state
            should_persist = (prev_state != new_state) or (not slot.state_persisted)
            slot.state_persisted = True

        if should_persist:
            self._persist_camera_state(slot.config.camera_id, now_mono, evaluation)

        if prev_state != new_state:
            self._notify_health_change(slot.config.camera_id, prev_state, new_state)

    def _persist_camera_state(
        self,
        camera_id: str,
        last_frame_ts: float,
        evaluation: HealthEvaluation,
    ) -> None:
        """Upsert one camera_state row in SQLite WAL."""
        with self._db_lock:
            if self._db_conn is None:
                return
            with self._db_conn:
                self._db_conn.execute(
                    """
                    INSERT INTO camera_state (
                        camera_id,
                        health_state,
                        last_frame_ts,
                        last_frame_hash,
                        frozen_since_ts,
                        drift_dx,
                        drift_dy,
                        drift_deg
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(camera_id) DO UPDATE SET
                        health_state = excluded.health_state,
                        last_frame_ts = excluded.last_frame_ts,
                        last_frame_hash = excluded.last_frame_hash,
                        frozen_since_ts = excluded.frozen_since_ts,
                        drift_dx = excluded.drift_dx,
                        drift_dy = excluded.drift_dy,
                        drift_deg = excluded.drift_deg
                    """,
                    (
                        camera_id,
                        evaluation.health_state.value,
                        last_frame_ts,
                        evaluation.frame_hash,
                        evaluation.frozen_since_mono,
                        evaluation.drift_dx,
                        evaluation.drift_dy,
                        evaluation.drift_deg,
                    ),
                )

    def _notify_health_change(
        self,
        camera_id: str,
        prev_state: CameraHealth,
        new_state: CameraHealth,
    ) -> None:
        """Run the optional health change callback safely."""
        if self._on_health_change is None:
            return
        try:
            self._on_health_change(camera_id, prev_state, new_state)
        except Exception as exc:
            logger.warning("Health change callback failed for %s: %s", camera_id, exc)
