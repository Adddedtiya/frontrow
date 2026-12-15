"""Time-based 6-state Stock FSM with monotonic timers and alert cooldowns."""

from __future__ import annotations

from dataclasses import dataclass
import time

from shared.contracts import (
    CameraConfig,
    CameraHealth,
    DetectorConfig,
    EventSeverity,
    FacingMode,
    SlotSpec,
    StockState,
)
from shared.timing import TimingConfig, resolve_timing_config
from stock_system.state_store import PersistedSlotRow


@dataclass
class SlotRuntimeState:
    """Mutable runtime state for one shelf slot."""

    slot_id: str
    state: StockState = StockState.FULL
    last_known_stock_state: StockState = StockState.FULL
    occluded: bool = False
    was_occluded: bool = False
    occluded_since_mono: float | None = None
    static_streak: int = 0
    needs_verify: bool = False
    priority: float = 0.0
    pending_state: StockState | None = None
    pending_since_mono: float | None = None
    last_verified_mono: float | None = None
    last_changed_frac: float = 0.0
    last_mean_patch_dist: float = 0.0
    last_global_dist: float = 0.0
    last_grad_diff_ref: float = 0.0
    last_empty_sim: float | None = None
    last_alert_mono: float | None = None
    last_alert_epoch: float | None = None
    last_alert_state: str | None = None
    anchor_version: int = 1


@dataclass(frozen=True)
class TransitionResult:
    """Committed stock state transition ready for event logging."""

    slot_id: str
    from_state: StockState
    to_state: StockState
    severity: EventSeverity
    alert_emitted: bool
    suppressed_reason: str | None
    persisted_s: float
    changed_frac: float
    empty_sim: float | None
    global_dist: float
    grad_diff_ref: float


class StockFSM:
    """Per-camera time-based Stock FSM across all enabled slots."""

    def __init__(
        self,
        config: CameraConfig,
        persisted_rows: dict[str, PersistedSlotRow] | None = None,
        settle_static_frames: int = 1,
        cheap_grad_diff_thresh: float = 0.12,
        needs_check_global_thresh: float = 0.55,
        needs_check_grad_max: float = 0.14,
        round_robin_per_quiet_sec: int = 2,
    ) -> None:
        self.config = config
        self.detector: DetectorConfig = config.detector
        self.timing: TimingConfig = resolve_timing_config(
            config.timing_preset,
            config.timing_overrides,
        )
        self.settle_static_frames = int(settle_static_frames)
        self.cheap_grad_diff_thresh = float(cheap_grad_diff_thresh)
        self.needs_check_global_thresh = float(needs_check_global_thresh)
        self.needs_check_grad_max = float(needs_check_grad_max)
        self.round_robin_per_quiet_sec = int(round_robin_per_quiet_sec)

        self.slots: dict[str, SlotSpec] = {
            slot.slot_id: slot for slot in config.slots if slot.enabled
        }
        self.slot_order: list[str] = [slot.slot_id for slot in config.slots if slot.enabled]
        self.states: dict[str, SlotRuntimeState] = {}
        self._rr_cursor: int = 0

        now_mono = time.monotonic()
        now_epoch = time.time()
        saved = persisted_rows or {}
        for slot_id in self.slot_order:
            spec = self.slots[slot_id]
            row = saved.get(slot_id)
            if row is not None:
                alert_mono: float | None = None
                if row.last_alert_ts is not None:
                    elapsed_since_alert = max(0.0, now_epoch - row.last_alert_ts)
                    alert_mono = now_mono - elapsed_since_alert
                self.states[slot_id] = SlotRuntimeState(
                    slot_id=slot_id,
                    state=row.state,
                    last_known_stock_state=row.last_known_stock_state,
                    last_changed_frac=row.last_changed_frac,
                    last_alert_mono=alert_mono,
                    last_alert_epoch=row.last_alert_ts,
                    last_alert_state=row.last_alert_state,
                    anchor_version=row.anchor_version,
                )
            else:
                self.states[slot_id] = SlotRuntimeState(
                    slot_id=slot_id,
                    state=StockState.FULL,
                    last_known_stock_state=StockState.FULL,
                    anchor_version=spec.anchor_version,
                )

    def plan_verifications(
        self,
        health_state: CameraHealth,
        gate_out: dict,
        max_slots: int,
        now_mono: float | None = None,
    ) -> tuple[list[str], list[TransitionResult]]:
        """Update occlusion timers, select slots for DINO, and return occlusion transitions."""
        if health_state != CameraHealth.ACTIVE:
            return [], []

        mono = time.monotonic() if now_mono is None else now_mono
        per_slot = gate_out["per_slot"]
        triggered: list[tuple[float, str]] = []
        occlusion_transitions: list[TransitionResult] = []

        for slot_id in self.slot_order:
            st = self.states[slot_id]
            info = per_slot.get(slot_id, {})
            is_occluded = bool(info.get("moving", False)) or bool(
                info.get("person_occluded", False)
            )

            if is_occluded:
                st.occluded = True
                st.was_occluded = True
                st.static_streak = 0
                st.pending_state = None
                st.pending_since_mono = None
                if st.occluded_since_mono is None:
                    st.occluded_since_mono = mono
                occluded_s = mono - st.occluded_since_mono
                if (
                    occluded_s >= self.timing.sustained_occlusion_s
                    and st.state != StockState.OCCLUDED
                ):
                    old_state = st.state
                    st.state = StockState.OCCLUDED
                    occlusion_transitions.append(
                        TransitionResult(
                            slot_id=slot_id,
                            from_state=old_state,
                            to_state=StockState.OCCLUDED,
                            severity=EventSeverity.WARN,
                            alert_emitted=True,
                            suppressed_reason=None,
                            persisted_s=round(occluded_s, 2),
                            changed_frac=st.last_changed_frac,
                            empty_sim=st.last_empty_sim,
                            global_dist=st.last_global_dist,
                            grad_diff_ref=st.last_grad_diff_ref,
                        )
                    )
                continue

            if st.state == StockState.OCCLUDED:
                st.state = st.last_known_stock_state
                st.needs_verify = True
                st.priority = max(st.priority, 1.5)

            st.occluded = False
            st.occluded_since_mono = None
            st.static_streak += 1

            if st.was_occluded and st.static_streak >= self.settle_static_frames:
                st.was_occluded = False
                st.needs_verify = True
                st.priority = max(st.priority, 1.0 + float(info.get("grad_diff_ref", 0.0)))

            if float(info.get("grad_diff_stable", 0.0)) >= self.cheap_grad_diff_thresh:
                st.needs_verify = True
                st.priority = max(st.priority, float(info.get("grad_diff_stable", 0.0)))

            if st.pending_state is not None:
                st.needs_verify = True
                st.priority = max(st.priority, 0.8)

            if st.needs_verify:
                triggered.append((st.priority, slot_id))

        triggered.sort(key=lambda item: -item[0])
        selected = [slot_id for _, slot_id in triggered[: max(0, max_slots)]]

        if (
            not selected
            and max_slots > 0
            and not gate_out.get("global_occluded", False)
            and self.slot_order
        ):
            count = min(self.round_robin_per_quiet_sec, max_slots, len(self.slot_order))
            for _ in range(count):
                slot_id = self.slot_order[self._rr_cursor % len(self.slot_order)]
                self._rr_cursor += 1
                if not self.states[slot_id].occluded:
                    selected.append(slot_id)

        return selected, occlusion_transitions

    def classify_raw(
        self,
        slot_id: str,
        changed_frac: float,
        global_dist: float,
        grad_diff_ref: float,
        current_state: StockState,
        empty_sim: float | None = None,
    ) -> StockState:
        """Classify one slot observation before time-based hysteresis."""
        spec = self.slots[slot_id]
        if (
            global_dist >= self.needs_check_global_thresh
            and grad_diff_ref <= self.needs_check_grad_max
        ):
            return StockState.NEEDS_CHECK

        if changed_frac >= self.detector.none_frac_thresh:
            if empty_sim is not None and empty_sim < self.detector.empty_anchor_min_sim:
                return StockState.NEEDS_CHECK
            return StockState.NONE

        if current_state in (StockState.FULL, StockState.UNKNOWN):
            if changed_frac >= self.detector.reduced_frac_thresh:
                raw_state = StockState.REDUCED
            else:
                raw_state = StockState.FULL
        else:
            if changed_frac <= self.detector.full_frac_thresh:
                raw_state = StockState.FULL
            else:
                raw_state = StockState.REDUCED

        if spec.facing_mode == FacingMode.BINARY and raw_state == StockState.REDUCED:
            if empty_sim is not None and empty_sim < self.detector.empty_anchor_min_sim:
                return StockState.NEEDS_CHECK
            return StockState.NONE

        return raw_state

    def apply_verification(
        self,
        slot_id: str,
        changed_frac: float,
        mean_patch_dist: float,
        global_dist: float,
        grad_diff_ref: float = 0.0,
        empty_sim: float | None = None,
        now_mono: float | None = None,
    ) -> TransitionResult | None:
        """Apply one DINOv3 measurement and return a TransitionResult if committed."""
        mono = time.monotonic() if now_mono is None else now_mono
        st = self.states[slot_id]
        st.needs_verify = False
        st.priority = 0.0
        st.last_changed_frac = float(changed_frac)
        st.last_mean_patch_dist = float(mean_patch_dist)
        st.last_global_dist = float(global_dist)
        st.last_grad_diff_ref = float(grad_diff_ref)
        st.last_empty_sim = None if empty_sim is None else float(empty_sim)
        st.last_verified_mono = mono

        observed = self.classify_raw(
            slot_id=slot_id,
            changed_frac=changed_frac,
            global_dist=global_dist,
            grad_diff_ref=grad_diff_ref,
            current_state=st.state,
            empty_sim=empty_sim,
        )

        if observed == st.state:
            st.pending_state = None
            st.pending_since_mono = None
            return None

        if st.pending_state != observed:
            st.pending_state = observed
            st.pending_since_mono = mono
            persisted_s = 0.0
        else:
            assert st.pending_since_mono is not None
            persisted_s = mono - st.pending_since_mono

        required_s = self._required_persistence_s(observed)
        if persisted_s < required_s:
            return None

        old_state = st.state
        st.state = observed
        if observed in (StockState.FULL, StockState.REDUCED, StockState.NONE):
            st.last_known_stock_state = observed
        st.pending_state = None
        st.pending_since_mono = None

        severity, alert_emitted, suppressed_reason = self._evaluate_alert_policy(
            st=st,
            from_state=old_state,
            to_state=observed,
            now_mono=mono,
        )
        if alert_emitted:
            st.last_alert_mono = mono
            st.last_alert_epoch = time.time()
            st.last_alert_state = observed.value

        return TransitionResult(
            slot_id=slot_id,
            from_state=old_state,
            to_state=observed,
            severity=severity,
            alert_emitted=alert_emitted,
            suppressed_reason=suppressed_reason,
            persisted_s=round(persisted_s, 2),
            changed_frac=round(float(changed_frac), 4),
            empty_sim=None if empty_sim is None else round(float(empty_sim), 4),
            global_dist=round(float(global_dist), 4),
            grad_diff_ref=round(float(grad_diff_ref), 4),
        )

    def mark_reanchored(self, slot_id: str, new_anchor_version: int) -> None:
        """Reset slot state to full after an atomic re-anchor operation."""
        st = self.states[slot_id]
        st.state = StockState.FULL
        st.last_known_stock_state = StockState.FULL
        st.pending_state = None
        st.pending_since_mono = None
        st.occluded = False
        st.was_occluded = False
        st.occluded_since_mono = None
        st.last_changed_frac = 0.0
        st.anchor_version = int(new_anchor_version)

    def to_persisted_row(self, slot_id: str) -> PersistedSlotRow:
        """Convert one slot runtime state to a SQLite persistence record."""
        st = self.states[slot_id]
        return PersistedSlotRow(
            camera_id=self.config.camera_id,
            slot_id=slot_id,
            state=st.state,
            last_known_stock_state=st.last_known_stock_state,
            pending_state=st.pending_state,
            pending_since_ts=st.pending_since_mono,
            occluded_since_ts=st.occluded_since_mono,
            last_verified_ts=st.last_verified_mono,
            last_changed_frac=st.last_changed_frac,
            last_alert_ts=st.last_alert_epoch,
            last_alert_state=st.last_alert_state,
            anchor_version=st.anchor_version,
        )

    def _required_persistence_s(self, target_state: StockState) -> float:
        """Return the frozen persistence duration for target_state."""
        if target_state == StockState.REDUCED:
            return self.timing.persist_to_reduced_s
        if target_state == StockState.NONE:
            return self.timing.persist_to_none_s
        if target_state == StockState.FULL:
            return self.timing.persist_to_full_s
        if target_state == StockState.NEEDS_CHECK:
            return self.timing.persist_to_needs_check_s
        return 0.0

    def _evaluate_alert_policy(
        self,
        st: SlotRuntimeState,
        from_state: StockState,
        to_state: StockState,
        now_mono: float,
    ) -> tuple[EventSeverity, bool, str | None]:
        """Compute event severity, cooldown suppression, and reduced->none escalation."""
        if to_state == StockState.FULL:
            return EventSeverity.INFO, False, None
        if to_state == StockState.NEEDS_CHECK:
            return EventSeverity.WARN, True, None

        if to_state == StockState.NONE:
            # Escalation rule: reduced -> none always bypasses alert_cooldown_reduced_s.
            if from_state == StockState.REDUCED:
                return EventSeverity.ACTION, True, None
            if (
                st.last_alert_mono is not None
                and st.last_alert_state == StockState.NONE.value
                and (now_mono - st.last_alert_mono) < self.timing.alert_cooldown_none_s
            ):
                return EventSeverity.ACTION, False, "cooldown_none"
            return EventSeverity.ACTION, True, None

        if to_state == StockState.REDUCED:
            if (
                st.last_alert_mono is not None
                and (now_mono - st.last_alert_mono) < self.timing.alert_cooldown_reduced_s
            ):
                return EventSeverity.ACTION, False, "cooldown_reduced"
            return EventSeverity.ACTION, True, None

        return EventSeverity.INFO, False, None
