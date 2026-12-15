"""SQLite WAL schema initialization for live runtime metadata.

This database stores metadata only. Do not store embedding blobs in SQLite.
"""

from __future__ import annotations

from pathlib import Path
import sqlite3


SQLITE_PRAGMAS: tuple[str, ...] = (
    "PRAGMA journal_mode=WAL;",
    "PRAGMA synchronous=NORMAL;",
    "PRAGMA busy_timeout=5000;",
)

RUNTIME_SCHEMA_SQL: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS camera_state (
        camera_id TEXT PRIMARY KEY,
        health_state TEXT NOT NULL,
        last_frame_ts REAL,
        last_frame_hash TEXT,
        frozen_since_ts REAL,
        drift_dx REAL,
        drift_dy REAL,
        drift_deg REAL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS slot_state (
        camera_id TEXT NOT NULL,
        slot_id TEXT NOT NULL,
        state TEXT NOT NULL,
        last_known_stock_state TEXT,
        pending_state TEXT,
        pending_since_ts REAL,
        occluded_since_ts REAL,
        last_verified_ts REAL,
        last_changed_frac REAL,
        last_alert_ts REAL,
        last_alert_state TEXT,
        anchor_version INTEGER NOT NULL,
        PRIMARY KEY (camera_id, slot_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS commands (
        cmd_id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts_utc TEXT NOT NULL,
        camera_id TEXT NOT NULL,
        slot_id TEXT,
        action TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        status TEXT NOT NULL
    );
    """,
)


def apply_runtime_pragmas(conn: sqlite3.Connection) -> None:
    """Apply the required SQLite WAL pragmas to an open connection."""
    for pragma_sql in SQLITE_PRAGMAS:
        conn.execute(pragma_sql)


def open_runtime_db(db_path: Path | str) -> sqlite3.Connection:
    """Open the SQLite runtime database with WAL mode and Row access."""
    target_path = Path(db_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target_path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    apply_runtime_pragmas(conn)
    return conn


def initialize_runtime_db(db_path: Path | str) -> sqlite3.Connection:
    """Open the SQLite runtime database and create all required tables."""
    conn = open_runtime_db(db_path)
    with conn:
        for statement in RUNTIME_SCHEMA_SQL:
            conn.execute(statement)
    return conn
