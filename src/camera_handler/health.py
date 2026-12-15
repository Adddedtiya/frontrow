"""Camera health state machine and ORB camera drift guard.

This module uses monotonic clocks for all elapsed durations and never imports
ML or stock packages.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import time
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from shared.contracts import CameraHealth, ScheduleConfig


@dataclass(frozen=True)
class DriftResult:
    """Output of one ORB drift check against the reference frame."""

    camera_moved: bool
    dx_px: float
    dy_px: float
    angle_deg: float
    inliers: int


@dataclass(frozen=True)
class HealthEvaluation:
    """Output of one camera health state update."""

    health_state: CameraHealth
    mean_gray: float
    frame_hash: str
    drift_dx: float
    drift_dy: float
    drift_deg: float
    frozen_since_mono: float | None
    offline_since_mono: float | None


@dataclass(frozen=True)
class HealthPolicy:
    """Thresholds for the CameraHealth finite state machine."""

    offline_timeout_s: float = 30.0
    frozen_timeout_s: float = 60.0
    drift_check_interval_s: float = 0.0
    drift_shift_px_thresh: float = 12.0
    drift_angle_deg_thresh: float = 1.5
    drift_confirm_checks: int = 3
    drift_downscale_width: int = 480


class CameraDriftGuard:
    """Detect camera mount shift or rotation with ORB keypoints."""

    def __init__(
        self,
        shift_px_thresh: float = 12.0,
        angle_deg_thresh: float = 1.5,
        downscale_width: int = 480,
    ) -> None:
        self.shift_px_thresh = float(shift_px_thresh)
        self.angle_deg_thresh = float(angle_deg_thresh)
        self.downscale_width = int(downscale_width)
        self._orb = cv2.ORB_create(nfeatures=250)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self._ref_kp: tuple[cv2.KeyPoint, ...] | None = None
        self._ref_des: np.ndarray | None = None
        self._scale: float = 1.0

    @property
    def has_reference(self) -> bool:
        """Return True when valid reference keypoints are loaded."""
        return (
            self._ref_des is not None
            and self._ref_kp is not None
            and len(self._ref_kp) >= 10
        )

    def _prepare_gray(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        """Convert a BGR frame to downscaled grayscale and return its scale."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        if width > self.downscale_width:
            scale = self.downscale_width / float(width)
            target_h = max(1, int(height * scale))
            gray = cv2.resize(
                gray,
                (self.downscale_width, target_h),
                interpolation=cv2.INTER_AREA,
            )
            return gray, scale
        return gray, 1.0

    def initialize(self, ref_frame_bgr: np.ndarray) -> bool:
        """Compute and store ORB keypoints for the reference frame."""
        gray, scale = self._prepare_gray(ref_frame_bgr)
        kp, des = self._orb.detectAndCompute(gray, None)
        self._ref_kp = kp
        self._ref_des = des
        self._scale = scale
        return self.has_reference

    def clear(self) -> None:
        """Remove stored reference keypoints."""
        self._ref_kp = None
        self._ref_des = None
        self._scale = 1.0

    def check(self, frame_bgr: np.ndarray) -> DriftResult:
        """Measure pixel shift and rotation relative to the reference frame."""
        if not self.has_reference:
            return DriftResult(False, 0.0, 0.0, 0.0, 0)

        gray, scale = self._prepare_gray(frame_bgr)
        kp, des = self._orb.detectAndCompute(gray, None)
        if des is None or len(kp) < 10:
            return DriftResult(False, 0.0, 0.0, 0.0, 0)

        assert self._ref_des is not None
        assert self._ref_kp is not None
        matches = self._matcher.match(self._ref_des, des)
        if len(matches) < 12:
            return DriftResult(False, 0.0, 0.0, 0.0, len(matches))

        matches = sorted(matches, key=lambda item: item.distance)[:60]
        src_pts = np.float32([self._ref_kp[item.queryIdx].pt for item in matches]).reshape(
            -1, 1, 2
        )
        dst_pts = np.float32([kp[item.trainIdx].pt for item in matches]).reshape(
            -1, 1, 2
        )

        matrix, inliers = cv2.estimateAffinePartial2D(
            src_pts,
            dst_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
        )
        if matrix is None or inliers is None or int(inliers.sum()) < 8:
            return DriftResult(False, 0.0, 0.0, 0.0, 0)

        inv_scale = 1.0 / max(scale, 1e-6)
        dx = float(matrix[0, 2] * inv_scale)
        dy = float(matrix[1, 2] * inv_scale)
        angle_deg = float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))
        shift_px = float(np.hypot(dx, dy))
        moved = (shift_px > self.shift_px_thresh) or (
            abs(angle_deg) > self.angle_deg_thresh
        )
        return DriftResult(
            camera_moved=moved,
            dx_px=round(dx, 2),
            dy_px=round(dy, 2),
            angle_deg=round(angle_deg, 2),
            inliers=int(inliers.sum()),
        )


def compute_frame_fingerprint(frame_bgr: np.ndarray) -> tuple[float, str]:
    """Return mean grayscale brightness and a 64-bit dHash hex string."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    mean_gray = float(gray.mean())
    dhash_grid = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff_bits = (dhash_grid[:, 1:] > dhash_grid[:, :-1]).flatten()
    hash_int = 0
    for bit in diff_bits:
        hash_int = (hash_int << 1) | int(bit)
    return mean_gray, f"{hash_int:016x}"


def _convert_hhmm_to_minutes(hhmm: str) -> int:
    """Convert an HH:MM string to minutes since midnight."""
    hour_text, minute_text = hhmm.split(":")
    return int(hour_text) * 60 + int(minute_text)


def is_within_schedule(
    schedule: ScheduleConfig,
    now_utc: datetime | None = None,
) -> bool:
    """Return True when the store is inside its open hours window."""
    if schedule.open_hhmm == "00:00" and schedule.close_hhmm == "23:59":
        return True
    utc_dt = datetime.now(timezone.utc) if now_utc is None else now_utc
    if utc_dt.tzinfo is None:
        utc_dt = utc_dt.replace(tzinfo=timezone.utc)
    local_dt = utc_dt.astimezone(ZoneInfo(schedule.timezone))
    current_min = local_dt.hour * 60 + local_dt.minute
    open_min = _convert_hhmm_to_minutes(schedule.open_hhmm)
    close_min = _convert_hhmm_to_minutes(schedule.close_hhmm)
    if open_min == close_min:
        return True
    if open_min < close_min:
        return open_min <= current_min < close_min
    return current_min >= open_min or current_min < close_min


class CameraHealthMonitor:
    """Finite state machine that tracks health for one camera."""

    def __init__(
        self,
        schedule: ScheduleConfig,
        policy: HealthPolicy | None = None,
        ref_frame_bgr: np.ndarray | None = None,
        start_mono: float | None = None,
    ) -> None:
        self.schedule = schedule
        self.policy = policy if policy is not None else HealthPolicy()
        self._drift_guard = CameraDriftGuard(
            shift_px_thresh=self.policy.drift_shift_px_thresh,
            angle_deg_thresh=self.policy.drift_angle_deg_thresh,
            downscale_width=self.policy.drift_downscale_width,
        )
        if ref_frame_bgr is not None:
            self._drift_guard.initialize(ref_frame_bgr)

        now = time.monotonic() if start_mono is None else start_mono
        self._state: CameraHealth = CameraHealth.INIT
        self._first_seen_mono: float = now
        self._last_valid_frame_mono: float | None = None
        self._offline_since_mono: float | None = None
        self._frozen_since_mono: float | None = None
        self._last_hash: str = ""
        self._last_mean_gray: float = 0.0
        self._last_drift_check_mono: float = -1e9
        self._last_drift: DriftResult = DriftResult(False, 0.0, 0.0, 0.0, 0)
        self._consecutive_moved_checks: int = 0

    @property
    def state(self) -> CameraHealth:
        """Return the current CameraHealth state."""
        return self._state

    @property
    def has_reference(self) -> bool:
        """Return True when the drift guard has a reference frame."""
        return self._drift_guard.has_reference

    def set_reference_frame(self, ref_frame_bgr: np.ndarray) -> bool:
        """Replace the ORB reference frame and clear any camera_moved state."""
        ok = self._drift_guard.initialize(ref_frame_bgr)
        self._consecutive_moved_checks = 0
        self._last_drift = DriftResult(False, 0.0, 0.0, 0.0, 0)
        self._last_drift_check_mono = -1e9
        if self._state == CameraHealth.CAMERA_MOVED:
            self._state = CameraHealth.ACTIVE
        return ok

    def on_frame(
        self,
        frame_bgr: np.ndarray,
        now_mono: float | None = None,
        now_utc: datetime | None = None,
    ) -> HealthEvaluation:
        """Update camera health from one decoded BGR frame."""
        mono = time.monotonic() if now_mono is None else now_mono
        mean_gray, frame_hash = compute_frame_fingerprint(frame_bgr)

        self._last_valid_frame_mono = mono
        self._offline_since_mono = None
        self._last_mean_gray = mean_gray

        if not is_within_schedule(self.schedule, now_utc) or (
            mean_gray < self.schedule.min_mean_gray
        ):
            self._frozen_since_mono = None
            self._last_hash = frame_hash
            self._state = CameraHealth.LIGHTS_OFF
            return self._build_evaluation()

        is_frozen = False
        if self.policy.frozen_timeout_s > 0.0 and self._last_hash:
            if frame_hash == self._last_hash:
                if self._frozen_since_mono is None:
                    self._frozen_since_mono = mono
                elif (mono - self._frozen_since_mono) > self.policy.frozen_timeout_s:
                    is_frozen = True
            else:
                self._frozen_since_mono = None
        else:
            self._frozen_since_mono = None

        self._last_hash = frame_hash
        if is_frozen:
            self._state = CameraHealth.FROZEN
            return self._build_evaluation()

        if self._drift_guard.has_reference and (
            (mono - self._last_drift_check_mono) >= self.policy.drift_check_interval_s
        ):
            self._last_drift_check_mono = mono
            drift = self._drift_guard.check(frame_bgr)
            self._last_drift = drift
            if drift.camera_moved:
                self._consecutive_moved_checks += 1
            else:
                self._consecutive_moved_checks = 0

        if (
            self._drift_guard.has_reference
            and self._consecutive_moved_checks >= self.policy.drift_confirm_checks
        ):
            self._state = CameraHealth.CAMERA_MOVED
            return self._build_evaluation()

        self._state = CameraHealth.ACTIVE
        return self._build_evaluation()

    def on_failure(self, now_mono: float | None = None) -> HealthEvaluation:
        """Update camera health after one failed frame read."""
        mono = time.monotonic() if now_mono is None else now_mono
        reference_ts = (
            self._last_valid_frame_mono
            if self._last_valid_frame_mono is not None
            else self._first_seen_mono
        )
        if (mono - reference_ts) > self.policy.offline_timeout_s:
            if self._offline_since_mono is None:
                self._offline_since_mono = mono
            self._state = CameraHealth.OFFLINE
        elif self._last_valid_frame_mono is None:
            self._state = CameraHealth.INIT
        return self._build_evaluation()

    def _build_evaluation(self) -> HealthEvaluation:
        """Build an immutable HealthEvaluation from current state."""
        return HealthEvaluation(
            health_state=self._state,
            mean_gray=round(self._last_mean_gray, 2),
            frame_hash=self._last_hash,
            drift_dx=self._last_drift.dx_px,
            drift_dy=self._last_drift.dy_px,
            drift_deg=self._last_drift.angle_deg,
            frozen_since_mono=self._frozen_since_mono,
            offline_since_mono=self._offline_since_mono,
        )


CameraHealthFSM = CameraHealthMonitor
