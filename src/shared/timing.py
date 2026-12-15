"""Frozen timing presets and override merge helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace

from shared.contracts import TimingPreset


@dataclass(frozen=True)
class TimingConfig:
    """Frozen persistence and cooldown durations in seconds."""

    persist_to_reduced_s: float
    persist_to_none_s: float
    persist_to_full_s: float
    persist_to_needs_check_s: float
    sustained_occlusion_s: float
    alert_cooldown_reduced_s: float
    alert_cooldown_none_s: float


FAST_TIMING_PRESET = TimingConfig(
    persist_to_reduced_s=2.0,
    persist_to_none_s=3.0,
    persist_to_full_s=4.0,
    persist_to_needs_check_s=5.0,
    sustained_occlusion_s=30.0,
    alert_cooldown_reduced_s=120.0,
    alert_cooldown_none_s=60.0,
)

QUIET_TIMING_PRESET = TimingConfig(
    persist_to_reduced_s=20.0,
    persist_to_none_s=25.0,
    persist_to_full_s=30.0,
    persist_to_needs_check_s=45.0,
    sustained_occlusion_s=300.0,
    alert_cooldown_reduced_s=1800.0,
    alert_cooldown_none_s=900.0,
)

TIMING_PRESETS: dict[TimingPreset, TimingConfig] = {
    TimingPreset.FAST: FAST_TIMING_PRESET,
    TimingPreset.QUIET: QUIET_TIMING_PRESET,
}

_VALID_TIMING_KEYS = frozenset(item.name for item in fields(TimingConfig))


def resolve_timing_config(
    preset: TimingPreset | str,
    timing_overrides: Mapping[str, float] | None = None,
) -> TimingConfig:
    """Return a TimingConfig from a preset and optional numeric overrides."""
    preset_enum = preset if isinstance(preset, TimingPreset) else TimingPreset(preset)
    base_config = TIMING_PRESETS[preset_enum]
    if not timing_overrides:
        return base_config

    clean_overrides: dict[str, float] = {}
    for key, raw_value in timing_overrides.items():
        if key not in _VALID_TIMING_KEYS:
            raise ValueError(f"Unknown timing override key: {key}")
        numeric_value = float(raw_value)
        if numeric_value < 0.0:
            raise ValueError(f"The timing override value for {key} must be zero or positive.")
        clean_overrides[key] = numeric_value

    return replace(base_config, **clean_overrides)
