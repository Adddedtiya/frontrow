"""Shared-ONNX 1-core multi-camera stock worker and StockSystem engine.

This module runs strictly on onnxruntime, OpenCV, NumPy, safetensors, and sqlite3.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import queue
import time
from typing import Any
import uuid

import cv2
import numpy as np

from shared.contracts import (
    CameraConfig,
    CameraHealth,
    CommandAction,
    CommandStatus,
    EventPayload,
    FramePacket,
    PersonDetectorType,
    StockState,
    load_camera_config,
    make_utc_timestamp,
    to_relative_posix_path,
    write_json_atomic,
)
from stock_system.anchors import AnchorStore, SlotAnchor
from stock_system.encoder_onnx import (
    DinoOnnxEncoder,
    compute_grad_descriptor,
    compute_patch_distance,
    grad_distance,
)
from stock_system.person_onnx import PersonOnnxDetector, box_overlap_ratio
from stock_system.state_store import RuntimeStateStore
from stock_system.stock_fsm import StockFSM, TransitionResult


@dataclass
class _CameraContext:
    """In-memory state, anchors, and motion buffers for one camera."""

    config: CameraConfig
    fsm: StockFSM
    anchors: dict[str, SlotAnchor] = field(default_factory=dict)
    empty_anchor: np.ndarray | None = None
    ref_frame_gray: np.ndarray | None = None
    prev_frame_gray: np.ndarray | None = None
    roi_mask: np.ndarray | None = None
    last_stable_grad: dict[str, np.ndarray] = field(default_factory=dict)
    last_frame_bgr: np.ndarray | None = None
    initialized: bool = False
    daily_snapshot_date: str = ""
    daily_snapshot_count: int = 0


def _decode_jpeg_bytes(frame_bytes: bytes) -> np.ndarray | None:
    """Decode raw JPEG bytes to a BGR NumPy image."""
    if not frame_bytes:
        return None
    buf = np.frombuffer(frame_bytes, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _crop_box(frame_bgr: np.ndarray, xyxy: tuple[int, int, int, int]) -> np.ndarray:
    """Slice a clamped bounding box crop from a BGR frame."""
    height, width = frame_bgr.shape[:2]
    x1 = max(0, min(width - 1, int(xyxy[0])))
    y1 = max(0, min(height - 1, int(xyxy[1])))
    x2 = max(x1 + 1, min(width, int(xyxy[2])))
    y2 = max(y1 + 1, min(height, int(xyxy[3])))
    return frame_bgr[y1:y2, x1:x2]


class StockSystem:
    """Pure-ONNX multi-camera stock monitor pinned to 1 CPU core."""

    def __init__(
        self,
        data_dir: Path | str,
        dino_onnx_path: Path | str,
        ssdlite_onnx_path: Path | str,
        dfine_onnx_path: Path | str | None = None,
        worker_id: int = 0,
        max_slots_per_tick: int = 4,
        max_daily_snapshots: int = 200,
        snapshot_retention_days: int = 7,
        flush_interval_s: float = 20.0,
        tick_budget_ms: float = 920.0,
    ) -> None:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        self.data_dir = Path(data_dir)
        self.worker_id = int(worker_id)
        self.max_slots_per_tick = int(max_slots_per_tick)
        self.max_daily_snapshots = int(max_daily_snapshots)
        self.snapshot_retention_days = int(snapshot_retention_days)
        self.tick_budget_ms = float(tick_budget_ms)

        self.encoder = DinoOnnxEncoder(dino_onnx_path)
        self._person_detectors: dict[PersonDetectorType, PersonOnnxDetector] = {
            PersonDetectorType.SSDLITE320: PersonOnnxDetector(
                ssdlite_onnx_path,
                detector_type=PersonDetectorType.SSDLITE320,
            )
        }
        if dfine_onnx_path is not None and Path(dfine_onnx_path).is_file():
            self._person_detectors[PersonDetectorType.DFINE_NANO] = PersonOnnxDetector(
                dfine_onnx_path,
                detector_type=PersonDetectorType.DFINE_NANO,
            )

        self.anchor_store = AnchorStore(self.data_dir)
        self.state_store = RuntimeStateStore(
            self.data_dir / "state" / "runtime_state.sqlite",
            flush_interval_s=flush_interval_s,
        )
        self._cameras: dict[str, _CameraContext] = {}
        self._last_prune_date: str = ""
        self._ticks_processed: int = 0

    def register_camera(self, config: CameraConfig) -> None:
        """Register one camera and restore persisted slot states from SQLite."""
        persisted = self.state_store.load_slot_states(config.camera_id)
        fsm = StockFSM(config=config, persisted_rows=persisted)
        ctx = _CameraContext(config=config, fsm=fsm)
        self._cameras[config.camera_id] = ctx

        for slot_id in fsm.slot_order:
            self.state_store.queue_slot_upsert(fsm.to_persisted_row(slot_id), immediate=False)
        self.state_store.flush(force=True)

    def close(self) -> None:
        """Flush state and close SQLite resources."""
        self.state_store.close()

    def get_state(self, camera_id: str) -> dict[str, Any]:
        """Return current camera_state and slot_state rows from SQLite WAL."""
        self.state_store.flush(force=True)
        return self.state_store.get_camera_state_dict(camera_id)

    def reanchor_slot(
        self,
        camera_id: str,
        slot_id: str,
        frame_bgr: np.ndarray,
    ) -> None:
        """Atomically update refs/SXX.jpg and cache/SXX.safetensors and set state to full."""
        ctx = self._cameras.get(camera_id)
        if ctx is None:
            raise KeyError(f"Unknown camera_id: {camera_id}")
        spec = ctx.fsm.slots.get(slot_id)
        if spec is None:
            raise KeyError(f"Unknown slot_id {slot_id} for camera {camera_id}")

        crop = _crop_box(frame_bgr, spec.xyxy)
        new_version = ctx.fsm.states[slot_id].anchor_version + 1
        anchor = self.anchor_store.reanchor_slot(
            camera_id=camera_id,
            slot_id=slot_id,
            crop_bgr=crop,
            encoder=self.encoder,
            anchor_version=new_version,
        )
        ctx.anchors[slot_id] = anchor
        ctx.last_stable_grad[slot_id] = anchor.ref_grad
        ctx.fsm.mark_reanchored(slot_id, new_version)
        self.state_store.queue_slot_upsert(ctx.fsm.to_persisted_row(slot_id), immediate=True)

    def process_pending_commands(self) -> int:
        """Execute pending SQLite commands for cameras owned by this worker."""
        if not self._cameras:
            return 0
        pending = self.state_store.poll_pending_commands(set(self._cameras.keys()))
        handled = 0
        for cmd in pending:
            assert cmd.cmd_id is not None
            try:
                if cmd.action == CommandAction.REANCHOR_SLOT:
                    if not cmd.slot_id:
                        raise ValueError("reanchor_slot requires a slot_id.")
                    frame = self._get_latest_frame_for_command(cmd.camera_id)
                    if frame is None:
                        raise RuntimeError(f"No frame available to reanchor {cmd.camera_id}.")
                    self.reanchor_slot(cmd.camera_id, cmd.slot_id, frame)
                elif cmd.action == CommandAction.RELOAD_CONFIG:
                    cfg_path = self.data_dir / "configs" / "cameras" / f"{cmd.camera_id}.json"
                    new_cfg = load_camera_config(cfg_path)
                    self.register_camera(new_cfg)
                elif cmd.action == CommandAction.RECALIBRATE:
                    frame = self._get_latest_frame_for_command(cmd.camera_id)
                    if frame is None:
                        raise RuntimeError(f"No frame available to recalibrate {cmd.camera_id}.")
                    self.anchor_store.save_ref_frame(cmd.camera_id, frame)
                    ctx = self._cameras[cmd.camera_id]
                    ctx.ref_frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                self.state_store.update_command_status(cmd.cmd_id, CommandStatus.DONE)
                handled += 1
            except Exception:
                self.state_store.update_command_status(cmd.cmd_id, CommandStatus.FAILED)
        return handled

    def process(self, packet: FramePacket) -> list[EventPayload]:
        """Process one FramePacket and return committed EventPayloads."""
        tick_start = time.perf_counter()
        self.process_pending_commands()

        ctx = self._cameras.get(packet.camera_id)
        if ctx is None:
            return []

        if packet.health_state != CameraHealth.ACTIVE:
            self.state_store.flush(force=False, now_mono=packet.monotonic_ts)
            self._write_heartbeat(tick_ms=(time.perf_counter() - tick_start) * 1000.0)
            return []

        frame_bgr = _decode_jpeg_bytes(packet.frame_bytes)
        if frame_bgr is None:
            return []
        ctx.last_frame_bgr = frame_bgr

        if not ctx.initialized:
            self._initialize_camera_context(ctx, frame_bgr)

        gate_out = self._run_motion_and_person_gate(ctx, frame_bgr)
        gate_ms = (time.perf_counter() - tick_start) * 1000.0
        remaining_ms = max(0.0, self.tick_budget_ms - gate_ms)
        camera_count = max(1, len(self._cameras))
        per_cam_cap = max(1, min(self.max_slots_per_tick, int(remaining_ms // (160.0 * camera_count))))

        to_verify, occlusion_transitions = ctx.fsm.plan_verifications(
            health_state=packet.health_state,
            gate_out=gate_out,
            max_slots=per_cam_cap,
            now_mono=packet.monotonic_ts,
        )

        transitions: list[TransitionResult] = list(occlusion_transitions)
        dirty_slots: set[str] = {item.slot_id for item in occlusion_transitions}

        for slot_id in to_verify:
            spec = ctx.fsm.slots[slot_id]
            anchor = ctx.anchors[slot_id]
            crop = _crop_box(frame_bgr, spec.xyxy)
            cur_global, cur_patches = self.encoder.encode_crop(crop)
            global_dist = float(
                np.clip(1.0 - float(np.dot(anchor.ref_full_global, cur_global)), 0.0, 2.0)
            )
            empty_sim = (
                float(np.dot(ctx.empty_anchor, cur_global))
                if ctx.empty_anchor is not None
                else None
            )
            pstats = compute_patch_distance(
                anchor.ref_full_patches,
                cur_patches,
                radius=0,
                patch_thresh=ctx.config.detector.patch_dist_thresh,
            )
            slot_info = gate_out["per_slot"][slot_id]
            prev_pending = ctx.fsm.states[slot_id].pending_state
            transition = ctx.fsm.apply_verification(
                slot_id=slot_id,
                changed_frac=float(pstats["changed_frac"]),
                mean_patch_dist=float(pstats["mean_dist"]),
                global_dist=global_dist,
                grad_diff_ref=float(slot_info.get("grad_diff_ref", 0.0)),
                empty_sim=empty_sim,
                now_mono=packet.monotonic_ts,
            )
            if "grad" in slot_info:
                ctx.last_stable_grad[slot_id] = slot_info["grad"]
            if transition is not None:
                transitions.append(transition)
                dirty_slots.add(slot_id)
            elif ctx.fsm.states[slot_id].pending_state != prev_pending:
                dirty_slots.add(slot_id)

        events: list[EventPayload] = []
        for tr in transitions:
            evidence_rel = self._save_evidence_snapshot(ctx, frame_bgr, tr, packet.ts_utc)
            spec = ctx.fsm.slots[tr.slot_id]
            metrics: dict[str, float] = {
                "changed_frac": tr.changed_frac,
                "global_dist": tr.global_dist,
                "grad_diff_ref": tr.grad_diff_ref,
                "persisted_s": tr.persisted_s,
            }
            if tr.empty_sim is not None:
                metrics["empty_sim"] = tr.empty_sim
            event = EventPayload(
                event_id=f"evt_{uuid.uuid4().hex[:12].upper()}",
                ts_utc=packet.ts_utc,
                store_id=ctx.config.store_id,
                camera_id=ctx.config.camera_id,
                event_type="slot_transition",
                slot_id=tr.slot_id,
                sku_id=spec.sku_id,
                from_state=tr.from_state.value,
                to_state=tr.to_state.value,
                severity=tr.severity,
                metrics=metrics,
                evidence_crop=evidence_rel,
                alert_emitted=tr.alert_emitted,
                suppressed_reason=tr.suppressed_reason,
            )
            self._append_event_jsonl(event)
            events.append(event)

        for slot_id in dirty_slots:
            immediate = any(tr.slot_id == slot_id for tr in transitions)
            self.state_store.queue_slot_upsert(
                ctx.fsm.to_persisted_row(slot_id),
                immediate=immediate,
            )

        self.state_store.flush(force=False, now_mono=packet.monotonic_ts)
        self._prune_old_snapshots_if_due()
        self._ticks_processed += 1
        self._write_heartbeat(tick_ms=(time.perf_counter() - tick_start) * 1000.0)
        return events

    def _initialize_camera_context(self, ctx: _CameraContext, frame_bgr: np.ndarray) -> None:
        """Load or build durable slot anchors and empty-shelf reference."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        ctx.ref_frame_gray = gray
        ctx.prev_frame_gray = gray

        if not self.anchor_store.ref_frame_path(ctx.config.camera_id).is_file():
            self.anchor_store.save_ref_frame(ctx.config.camera_id, frame_bgr)

        empty_crop = _crop_box(frame_bgr, ctx.config.empty_shelf_sample_xyxy)
        ctx.empty_anchor = self.anchor_store.load_or_build_empty_anchor(
            camera_id=ctx.config.camera_id,
            encoder=self.encoder,
            fallback_crop_bgr=empty_crop,
        )

        for slot_id in ctx.fsm.slot_order:
            spec = ctx.fsm.slots[slot_id]
            crop = _crop_box(frame_bgr, spec.xyxy)
            expected_ver = ctx.fsm.states[slot_id].anchor_version
            anchor = self.anchor_store.load_or_build_slot_anchor(
                camera_id=ctx.config.camera_id,
                slot_id=slot_id,
                encoder=self.encoder,
                expected_version=expected_ver,
                fallback_crop_bgr=crop,
            )
            ctx.anchors[slot_id] = anchor
            ctx.last_stable_grad[slot_id] = anchor.ref_grad

        ctx.initialized = True

    def _ensure_roi_mask(self, ctx: _CameraContext, height: int, width: int) -> np.ndarray:
        """Build or return the boolean ROI mask for a frame size."""
        if ctx.roi_mask is not None and ctx.roi_mask.shape == (height, width):
            return ctx.roi_mask
        if ctx.config.roi_polygon:
            mask = np.zeros((height, width), dtype=np.uint8)
            poly = np.array(ctx.config.roi_polygon, dtype=np.int32)
            cv2.fillPoly(mask, [poly], 1)
            ctx.roi_mask = mask.astype(bool)
        else:
            ctx.roi_mask = np.ones((height, width), dtype=bool)
        return ctx.roi_mask

    def _run_motion_and_person_gate(
        self,
        ctx: _CameraContext,
        frame_bgr: np.ndarray,
    ) -> dict[str, Any]:
        """Compute frame motion, Sobel gradient diff, and smart person occlusion."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        roi_mask = self._ensure_roi_mask(ctx, height, width)

        if ctx.prev_frame_gray is None or ctx.prev_frame_gray.shape != gray.shape:
            ctx.prev_frame_gray = gray
            ctx.ref_frame_gray = gray
            return {
                "global_occluded": False,
                "global_motion_frac": 0.0,
                "person_boxes": [],
                "per_slot": {
                    sid: {
                        "moving": False,
                        "person_occluded": False,
                        "grad_diff_stable": 0.0,
                        "grad_diff_ref": 0.0,
                    }
                    for sid in ctx.fsm.slot_order
                },
            }

        frame_diff = cv2.absdiff(gray, ctx.prev_frame_gray)
        roi_diff = frame_diff[roi_mask]
        global_motion_frac = float((roi_diff > 20).mean()) if roi_diff.size > 0 else 0.0
        global_occluded = global_motion_frac >= 0.35

        ref_gray = ctx.ref_frame_gray if ctx.ref_frame_gray is not None else ctx.prev_frame_gray
        ref_diff = cv2.absdiff(gray, ref_gray)
        ref_changed_frac = float((ref_diff > 30).mean())

        person_boxes: list[tuple[int, int, int, int, float]] = []
        detector = self._person_detectors.get(
            ctx.config.detector.person_detector_type,
            self._person_detectors[PersonDetectorType.SSDLITE320],
        )
        if not global_occluded and (global_motion_frac >= 0.02 or ref_changed_frac >= 0.06):
            person_boxes = detector.detect_persons(
                frame_bgr,
                conf_threshold=ctx.config.detector.person_conf_thresh,
            )

        per_slot: dict[str, dict[str, Any]] = {}
        for slot_id in ctx.fsm.slot_order:
            spec = ctx.fsm.slots[slot_id]
            x1, y1, x2, y2 = spec.xyxy
            slot_diff = frame_diff[y1:y2, x1:x2]
            motion_score = float(slot_diff.mean()) if slot_diff.size > 0 else 0.0
            moving = global_occluded or (motion_score >= 12.0)

            person_occluded = any(
                box_overlap_ratio(spec.xyxy, (px1, py1, px2, py2))
                >= ctx.config.detector.person_overlap_thresh
                for px1, py1, px2, py2, _ in person_boxes
            )

            crop = _crop_box(frame_bgr, spec.xyxy)
            grad = compute_grad_descriptor(crop, size=48)
            prev_grad = ctx.last_stable_grad.get(slot_id, grad)
            ref_grad = ctx.anchors[slot_id].ref_grad if slot_id in ctx.anchors else grad

            per_slot[slot_id] = {
                "moving": moving,
                "person_occluded": person_occluded,
                "grad_diff_stable": grad_distance(grad, prev_grad),
                "grad_diff_ref": grad_distance(grad, ref_grad),
                "grad": grad,
            }

        ctx.prev_frame_gray = gray
        return {
            "global_occluded": global_occluded,
            "global_motion_frac": global_motion_frac,
            "person_boxes": person_boxes,
            "per_slot": per_slot,
        }

    def _get_latest_frame_for_command(self, camera_id: str) -> np.ndarray | None:
        """Return the last seen frame in memory or read data/live/<camera_id>.jpg."""
        ctx = self._cameras.get(camera_id)
        if ctx is not None and ctx.last_frame_bgr is not None:
            return ctx.last_frame_bgr
        live_path = self.data_dir / "live" / f"{camera_id}.jpg"
        if live_path.is_file():
            return cv2.imread(str(live_path), cv2.IMREAD_COLOR)
        return None

    def _save_evidence_snapshot(
        self,
        ctx: _CameraContext,
        frame_bgr: np.ndarray,
        transition: TransitionResult,
        ts_utc: str,
    ) -> str | None:
        """Save one transition evidence crop under the per-camera daily quota."""
        day_str = ts_utc[:10]
        if ctx.daily_snapshot_date != day_str:
            ctx.daily_snapshot_date = day_str
            ctx.daily_snapshot_count = 0
        if ctx.daily_snapshot_count >= self.max_daily_snapshots:
            return None

        spec = ctx.fsm.slots[transition.slot_id]
        crop = _crop_box(frame_bgr, spec.xyxy)
        compact_ts = ts_utc.replace("-", "").replace(":", "")
        filename = f"{compact_ts}_{transition.slot_id}_{transition.to_state.value}.jpg"
        dst_path = self.data_dir / "snapshots" / ctx.config.camera_id / filename
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            return None
        dst_path.write_bytes(encoded.tobytes())
        ctx.daily_snapshot_count += 1
        return to_relative_posix_path(dst_path, self.data_dir)

    def _append_event_jsonl(self, event: EventPayload) -> None:
        """Append one EventPayload line to data/events/YYYY-MM-DD/<camera_id>.jsonl."""
        day_str = event.ts_utc[:10]
        events_path = self.data_dir / "events" / day_str / f"{event.camera_id}.jsonl"
        events_path.parent.mkdir(parents=True, exist_ok=True)
        with events_path.open("a", encoding="utf-8") as handle:
            handle.write(event.to_json_line() + "\n")

    def _prune_old_snapshots_if_due(self) -> None:
        """Delete evidence snapshots older than snapshot_retention_days once per day."""
        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if self._last_prune_date == today_str:
            return
        self._last_prune_date = today_str
        snapshots_root = self.data_dir / "snapshots"
        if not snapshots_root.is_dir():
            return
        cutoff = time.time() - timedelta(days=self.snapshot_retention_days).total_seconds()
        for jpg_path in snapshots_root.rglob("*.jpg"):
            try:
                if jpg_path.stat().st_mtime < cutoff:
                    jpg_path.unlink(missing_ok=True)
            except OSError:
                continue

    def _write_heartbeat(self, tick_ms: float) -> None:
        """Write a small JSON telemetry heartbeat for this worker."""
        hb_path = self.data_dir / "state" / f"heartbeat_worker_{self.worker_id}.json"
        write_json_atomic(
            hb_path,
            {
                "worker_id": self.worker_id,
                "pid": os.getpid(),
                "ts_utc": make_utc_timestamp(),
                "cameras": sorted(self._cameras.keys()),
                "ticks_processed": self._ticks_processed,
                "last_tick_ms": round(tick_ms, 2),
            },
        )


def run_worker_process(
    worker_id: int,
    data_dir: str,
    dino_onnx_path: str,
    ssdlite_onnx_path: str,
    dfine_onnx_path: str | None,
    camera_config_paths: list[str],
    frame_queues: dict[str, Any],
    stop_event: Any,
    core_id: int | None = None,
) -> None:
    """Entrypoint for one spawned 1-core StockSystem worker process."""
    os.environ["OMP_NUM_THREADS"] = "1"
    if core_id is not None and hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, {int(core_id)})
        except OSError:
            pass

    system = StockSystem(
        data_dir=data_dir,
        dino_onnx_path=dino_onnx_path,
        ssdlite_onnx_path=ssdlite_onnx_path,
        dfine_onnx_path=dfine_onnx_path,
        worker_id=worker_id,
    )
    try:
        for cfg_path in camera_config_paths:
            system.register_camera(load_camera_config(cfg_path))

        while not stop_event.is_set():
            did_work = False
            for cam_id, cam_queue in frame_queues.items():
                try:
                    packet = cam_queue.get_nowait()
                except queue.Empty:
                    continue
                if isinstance(packet, FramePacket):
                    system.process(packet)
                    did_work = True
            if not did_work:
                system.process_pending_commands()
                stop_event.wait(timeout=0.05)
    finally:
        system.close()
