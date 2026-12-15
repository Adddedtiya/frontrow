"""Score data/events/*.jsonl against Virtual Store ground-truth events."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from shared.contracts import EventPayload


def load_emitted_events(data_dir: Path | str) -> list[EventPayload]:
    """Read all EventPayload records under data/events/YYYY-MM-DD/*.jsonl."""
    events_root = Path(data_dir) / "events"
    loaded: list[EventPayload] = []
    if not events_root.is_dir():
        return loaded
    for jsonl_path in sorted(events_root.rglob("*.jsonl")):
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                loaded.append(EventPayload.from_json_line(line))
    return loaded


def score_virtual_store(
    data_dir: Path | str,
    ground_truth_path: Path | str,
) -> dict[str, Any]:
    """Compute recall, precision, and matched counts against ground_truth.json."""
    gt_data = json.loads(Path(ground_truth_path).read_text(encoding="utf-8"))
    expected_stock = [
        item for item in gt_data.get("events", []) if item.get("slot_id") is not None
    ]
    emitted = load_emitted_events(data_dir)

    matched = 0
    unmatched_expected: list[dict[str, Any]] = []
    matched_event_ids: set[str] = set()

    for exp in expected_stock:
        found = None
        for ev in emitted:
            if (
                ev.camera_id == exp["camera_id"]
                and ev.slot_id == exp["slot_id"]
                and ev.to_state == exp["kind"]
            ):
                found = ev
                break
        if found is not None:
            matched += 1
            matched_event_ids.add(found.event_id)
        else:
            unmatched_expected.append(exp)

    total_expected = len(expected_stock)
    recall = (matched / total_expected) if total_expected > 0 else 1.0

    # Count non-full emitted stock alerts as predictions for precision.
    actionable_emitted = [ev for ev in emitted if ev.to_state != "full"]
    true_positives = sum(1 for ev in actionable_emitted if ev.event_id in matched_event_ids)
    precision = (
        true_positives / len(actionable_emitted)
        if actionable_emitted
        else (1.0 if total_expected == 0 else 0.0)
    )

    return {
        "total_expected": total_expected,
        "matched": matched,
        "total_emitted": len(emitted),
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "unmatched_expected": unmatched_expected,
    }


def main() -> None:
    """CLI entrypoint for scoring a Virtual Store run."""
    parser = argparse.ArgumentParser(description="Score Frontrow events against Virtual Store ground truth.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--ground-truth", required=True)
    args = parser.parse_args()

    report = score_virtual_store(args.data_dir, args.ground_truth)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
