"""Zero-blob SQLite WAL store for slot_state, camera_state, and commands.

Slot states write on change and flush in batches every 15 to 30 seconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sqlite3
import time
from typing import Any

from shared.contracts import (
    CommandAction,
    CommandRecord,
    CommandStatus,
    StockState,
    make_utc_timestamp,
)
from shared.db_schema import initialize_runtime_db


@dataclass
class PersistedSlotRow:
    """One row from the SQLite slot_state table."""

    camera_id: str
    slot_id: str
    state: StockState
    last_known_stock_state: StockState
    pending_state: StockState | None
    pending_since_ts: float | None
    occluded_since_ts: float | None
    last_verified_ts: float | None
    last_changed_frac: float
    last_alert_ts: float | None
    last_alert_state: str | None
    anchor_version: int


class RuntimeStateStore:
    """SQLite WAL state store with dirty-row batching and command polling."""

    def __init__(
        self,
        db_path: Path | str,
        flush_interval_s: float = 20.0,
    ) -> None:
        self.db_path = Path(db_path)
        self.flush_interval_s = float(flush_interval_s)
        self._conn: sqlite3.Connection = initialize_runtime_db(self.db_path)
        self._dirty_slots: dict[tuple[str, str], PersistedSlotRow] = {}
        self._last_flush_mono: float = time.monotonic()

    def close(self) -> None:
        """Flush pending writes and close the SQLite connection."""
        try:
            self.flush(force=True)
        finally:
            self._conn.close()

    def load_slot_states(self, camera_id: str) -> dict[str, PersistedSlotRow]:
        """Load all persisted slot_state rows for one camera."""
        rows = self._conn.execute(
            """
            SELECT
                camera_id,
                slot_id,
                state,
                last_known_stock_state,
                pending_state,
                pending_since_ts,
                occluded_since_ts,
                last_verified_ts,
                last_changed_frac,
                last_alert_ts,
                last_alert_state,
                anchor_version
            FROM slot_state
            WHERE camera_id = ?
            """,
            (camera_id,),
        ).fetchall()

        result: dict[str, PersistedSlotRow] = {}
        for row in rows:
            last_known_raw = row["last_known_stock_state"] or StockState.FULL.value
            pending_raw = row["pending_state"]
            result[str(row["slot_id"])] = PersistedSlotRow(
                camera_id=str(row["camera_id"]),
                slot_id=str(row["slot_id"]),
                state=StockState(row["state"]),
                last_known_stock_state=StockState(last_known_raw),
                pending_state=None if pending_raw is None else StockState(pending_raw),
                pending_since_ts=(
                    None if row["pending_since_ts"] is None else float(row["pending_since_ts"])
                ),
                occluded_since_ts=(
                    None if row["occluded_since_ts"] is None else float(row["occluded_since_ts"])
                ),
                last_verified_ts=(
                    None if row["last_verified_ts"] is None else float(row["last_verified_ts"])
                ),
                last_changed_frac=float(row["last_changed_frac"] or 0.0),
                last_alert_ts=(
                    None if row["last_alert_ts"] is None else float(row["last_alert_ts"])
                ),
                last_alert_state=(
                    None if row["last_alert_state"] is None else str(row["last_alert_state"])
                ),
                anchor_version=int(row["anchor_version"]),
            )
        return result

    def queue_slot_upsert(self, row: PersistedSlotRow, immediate: bool = False) -> None:
        """Mark one slot_state row dirty and flush immediately when requested."""
        self._dirty_slots[(row.camera_id, row.slot_id)] = row
        if immediate:
            self.flush(force=True)

    def flush(self, force: bool = False, now_mono: float | None = None) -> int:
        """Write dirty slot_state rows to SQLite in one transaction."""
        now = time.monotonic() if now_mono is None else now_mono
        if not self._dirty_slots:
            return 0
        if not force and (now - self._last_flush_mono) < self.flush_interval_s:
            return 0

        batch = list(self._dirty_slots.values())
        params = [
            (
                item.camera_id,
                item.slot_id,
                item.state.value,
                item.last_known_stock_state.value,
                None if item.pending_state is None else item.pending_state.value,
                item.pending_since_ts,
                item.occluded_since_ts,
                item.last_verified_ts,
                item.last_changed_frac,
                item.last_alert_ts,
                item.last_alert_state,
                item.anchor_version,
            )
            for item in batch
        ]
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO slot_state (
                    camera_id,
                    slot_id,
                    state,
                    last_known_stock_state,
                    pending_state,
                    pending_since_ts,
                    occluded_since_ts,
                    last_verified_ts,
                    last_changed_frac,
                    last_alert_ts,
                    last_alert_state,
                    anchor_version
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(camera_id, slot_id) DO UPDATE SET
                    state = excluded.state,
                    last_known_stock_state = excluded.last_known_stock_state,
                    pending_state = excluded.pending_state,
                    pending_since_ts = excluded.pending_since_ts,
                    occluded_since_ts = excluded.occluded_since_ts,
                    last_verified_ts = excluded.last_verified_ts,
                    last_changed_frac = excluded.last_changed_frac,
                    last_alert_ts = excluded.last_alert_ts,
                    last_alert_state = excluded.last_alert_state,
                    anchor_version = excluded.anchor_version
                """,
                params,
            )
        self._dirty_slots.clear()
        self._last_flush_mono = now
        return len(batch)

    def get_camera_state_dict(self, camera_id: str) -> dict[str, Any]:
        """Return camera_state and all slot_state rows for one camera."""
        cam_row = self._conn.execute(
            "SELECT * FROM camera_state WHERE camera_id = ?",
            (camera_id,),
        ).fetchone()
        slot_rows = self._conn.execute(
            "SELECT * FROM slot_state WHERE camera_id = ? ORDER BY slot_id",
            (camera_id,),
        ).fetchall()
        return {
            "camera": dict(cam_row) if cam_row is not None else None,
            "slots": [dict(row) for row in slot_rows],
        }

    def poll_pending_commands(self, camera_ids: set[str] | None = None) -> list[CommandRecord]:
        """Return all pending commands, optionally filtered by camera_id."""
        rows = self._conn.execute(
            """
            SELECT cmd_id, ts_utc, camera_id, slot_id, action, payload_json, status
            FROM commands
            WHERE status = ?
            ORDER BY cmd_id ASC
            """,
            (CommandStatus.PENDING.value,),
        ).fetchall()
        commands: list[CommandRecord] = []
        for row in rows:
            cam_id = str(row["camera_id"])
            if camera_ids is not None and cam_id not in camera_ids:
                continue
            commands.append(
                CommandRecord(
                    cmd_id=int(row["cmd_id"]),
                    ts_utc=str(row["ts_utc"]),
                    camera_id=cam_id,
                    slot_id=None if row["slot_id"] is None else str(row["slot_id"]),
                    action=CommandAction(row["action"]),
                    payload_json=str(row["payload_json"]),
                    status=CommandStatus(row["status"]),
                )
            )
        return commands

    def update_command_status(self, cmd_id: int, status: CommandStatus) -> None:
        """Mark a command row as done or failed."""
        with self._conn:
            self._conn.execute(
                "UPDATE commands SET status = ? WHERE cmd_id = ?",
                (status.value, int(cmd_id)),
            )

    def insert_command(
        self,
        camera_id: str,
        action: CommandAction,
        slot_id: str | None = None,
        payload_json: str = "{}",
    ) -> int:
        """Insert a new pending command row and return its cmd_id."""
        with self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO commands (ts_utc, camera_id, slot_id, action, payload_json, status)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    make_utc_timestamp(),
                    camera_id,
                    slot_id,
                    action.value,
                    payload_json,
                    CommandStatus.PENDING.value,
                ),
            )
            return int(cursor.lastrowid)
