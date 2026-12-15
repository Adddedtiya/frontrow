"""FastAPI read and command interface for the Frontrow browser dashboard.

This module imports only shared, sqlite3, FastAPI, and Python stdlib.
It never imports camera_handler, stock_system, onnxruntime, or opencv.
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from shared.contracts import (
    CameraConfig,
    CommandAction,
    CommandStatus,
    EventPayload,
    EventSeverity,
    load_camera_config,
    make_utc_timestamp,
    save_camera_config,
)
from shared.db_schema import initialize_runtime_db

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _insert_command(
    db_path: Path,
    camera_id: str,
    action: CommandAction,
    slot_id: str | None = None,
    payload: dict[str, Any] | None = None,
) -> int:
    """Insert one pending command row into SQLite WAL and return cmd_id."""
    conn = initialize_runtime_db(db_path)
    try:
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO commands (ts_utc, camera_id, slot_id, action, payload_json, status)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    make_utc_timestamp(),
                    camera_id,
                    slot_id,
                    action.value,
                    json.dumps(payload or {}),
                    CommandStatus.PENDING.value,
                ),
            )
            return int(cursor.lastrowid)
    finally:
        conn.close()


def _read_camera_state(conn: sqlite3.Connection, camera_id: str) -> dict[str, Any] | None:
    """Return one camera_state row as a dictionary, or None."""
    row = conn.execute(
        "SELECT * FROM camera_state WHERE camera_id = ?",
        (camera_id,),
    ).fetchone()
    return dict(row) if row is not None else None


def _read_slot_states(conn: sqlite3.Connection, camera_id: str) -> list[dict[str, Any]]:
    """Return all slot_state rows for one camera sorted by slot_id."""
    rows = conn.execute(
        "SELECT * FROM slot_state WHERE camera_id = ? ORDER BY slot_id",
        (camera_id,),
    ).fetchall()
    return [dict(row) for row in rows]


def create_app(
    data_dir: Path | str = "data",
    models_dir: Path | str | None = None,
    basic_det_dir: Path | str | None = None,
) -> FastAPI:
    """Build the FastAPI application bound to data_dir."""
    data_root = Path(data_dir).resolve()
    models_root = Path(models_dir).resolve() if models_dir is not None else data_root / "models"
    basic_det_root = (
        Path(basic_det_dir).resolve()
        if basic_det_dir is not None
        else models_root / "basic_det"
    )
    db_path = data_root / "state" / "runtime_state.sqlite"
    configs_dir = data_root / "configs" / "cameras"

    for sub in ("live", "anchors", "snapshots", "events", "state", "configs/cameras"):
        (data_root / sub).mkdir(parents=True, exist_ok=True)
    init_conn = initialize_runtime_db(db_path)
    init_conn.close()

    app = FastAPI(title="Frontrow Shelf Monitor", version="0.1.0")
    app.mount("/data/live", StaticFiles(directory=str(data_root / "live")), name="live")
    app.mount("/data/anchors", StaticFiles(directory=str(data_root / "anchors")), name="anchors")
    app.mount(
        "/data/snapshots",
        StaticFiles(directory=str(data_root / "snapshots")),
        name="snapshots",
    )

    @app.get("/", response_class=HTMLResponse)
    def get_index() -> FileResponse:
        """Serve the single-page browser dashboard."""
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/cameras")
    def list_cameras() -> dict[str, Any]:
        """List all configured cameras with their latest SQLite health state."""
        conn = initialize_runtime_db(db_path)
        try:
            cameras: list[dict[str, Any]] = []
            for cfg_path in sorted(configs_dir.glob("*.json")):
                try:
                    cfg = load_camera_config(cfg_path)
                except Exception:
                    continue
                cam_state = _read_camera_state(conn, cfg.camera_id)
                cameras.append(
                    {
                        "camera_id": cfg.camera_id,
                        "store_id": cfg.store_id,
                        "aisle": cfg.aisle,
                        "timing_preset": cfg.timing_preset.value,
                        "slot_count": len(cfg.slots),
                        "health_state": (
                            cam_state["health_state"] if cam_state is not None else "init"
                        ),
                        "has_live": (data_root / "live" / f"{cfg.camera_id}.jpg").is_file(),
                        "has_ref_frame": (
                            data_root / "anchors" / cfg.camera_id / "ref_frame.jpg"
                        ).is_file(),
                    }
                )
            return {"cameras": cameras}
        finally:
            conn.close()

    @app.get("/api/cameras/{camera_id}/state")
    def get_camera_state(camera_id: str) -> dict[str, Any]:
        """Return config, camera_state, slot_state, and latest snapshot paths."""
        cfg_path = configs_dir / f"{camera_id}.json"
        if not cfg_path.is_file():
            raise HTTPException(status_code=404, detail=f"Unknown camera: {camera_id}")
        config = load_camera_config(cfg_path)

        conn = initialize_runtime_db(db_path)
        try:
            cam_state = _read_camera_state(conn, camera_id)
            slot_states = _read_slot_states(conn, camera_id)
        finally:
            conn.close()

        latest_snapshots: dict[str, str] = {}
        snap_dir = data_root / "snapshots" / camera_id
        if snap_dir.is_dir():
            for jpg in sorted(snap_dir.glob("*.jpg")):
                parts = jpg.stem.split("_")
                if len(parts) >= 3:
                    latest_snapshots[parts[1]] = f"snapshots/{camera_id}/{jpg.name}"

        return {
            "config": config.to_dict(),
            "camera_state": cam_state,
            "slots": slot_states,
            "latest_snapshots": latest_snapshots,
        }

    @app.get("/api/events")
    def list_events(
        camera_id: str | None = Query(default=None),
        severity: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> dict[str, Any]:
        """Return newest events from data/events/YYYY-MM-DD/*.jsonl."""
        if severity is not None:
            try:
                EventSeverity(severity)
            except ValueError as err:
                raise HTTPException(status_code=400, detail="Invalid severity value.") from err

        events_root = data_root / "events"
        collected: list[dict[str, Any]] = []
        if events_root.is_dir():
            day_dirs = sorted(
                (item for item in events_root.iterdir() if item.is_dir()),
                reverse=True,
            )
            for day_dir in day_dirs:
                pattern = f"{camera_id}.jsonl" if camera_id else "*.jsonl"
                for jsonl_path in sorted(day_dir.glob(pattern)):
                    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
                    for raw_line in reversed(lines):
                        if not raw_line.strip():
                            continue
                        try:
                            event = EventPayload.from_json_line(raw_line)
                        except Exception:
                            continue
                        if severity is not None and event.severity.value != severity:
                            continue
                        collected.append(event.to_dict())
                        if len(collected) >= limit:
                            break
                    if len(collected) >= limit:
                        break
                if len(collected) >= limit:
                    break

        collected.sort(key=lambda item: item.get("ts_utc", ""), reverse=True)
        return {"events": collected[:limit]}

    @app.put("/api/cameras/{camera_id}/config")
    def update_camera_config(camera_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate, atomically save CameraConfig, and enqueue reload_config."""
        try:
            config = CameraConfig.from_dict(payload)
        except Exception as err:
            raise HTTPException(status_code=422, detail=f"Invalid CameraConfig: {err}") from err
        if config.camera_id != camera_id:
            raise HTTPException(
                status_code=400,
                detail="Payload camera_id does not match URL camera_id.",
            )

        save_camera_config(configs_dir / f"{camera_id}.json", config)
        cmd_id = _insert_command(db_path, camera_id, CommandAction.RELOAD_CONFIG)
        return {"status": "saved", "cmd_id": cmd_id, "camera_id": camera_id}

    @app.post("/api/cameras/{camera_id}/slots/{slot_id}/reanchor")
    def trigger_reanchor_slot(camera_id: str, slot_id: str) -> dict[str, Any]:
        """Insert a pending reanchor_slot command into SQLite WAL."""
        if not (configs_dir / f"{camera_id}.json").is_file():
            raise HTTPException(status_code=404, detail=f"Unknown camera: {camera_id}")
        cmd_id = _insert_command(
            db_path,
            camera_id,
            CommandAction.REANCHOR_SLOT,
            slot_id=slot_id,
            payload={"source": "user_interface"},
        )
        return {"status": "queued", "cmd_id": cmd_id, "camera_id": camera_id, "slot_id": slot_id}

    @app.post("/api/cameras/{camera_id}/recalibrate")
    def trigger_recalibrate(camera_id: str) -> dict[str, Any]:
        """Insert a pending recalibrate command into SQLite WAL."""
        if not (configs_dir / f"{camera_id}.json").is_file():
            raise HTTPException(status_code=404, detail=f"Unknown camera: {camera_id}")
        cmd_id = _insert_command(db_path, camera_id, CommandAction.RECALIBRATE)
        return {"status": "queued", "cmd_id": cmd_id, "camera_id": camera_id}

    @app.post("/api/cameras/{camera_id}/propose_slots")
    def trigger_propose_slots(camera_id: str) -> dict[str, Any]:
        """Run stock_system.slot_proposer in an isolated subprocess."""
        cfg_path = configs_dir / f"{camera_id}.json"
        if not cfg_path.is_file():
            raise HTTPException(status_code=404, detail=f"Unknown camera: {camera_id}")
        config = load_camera_config(cfg_path)

        ref_frame = data_root / "anchors" / camera_id / "ref_frame.jpg"
        live_frame = data_root / "live" / f"{camera_id}.jpg"
        image_path = ref_frame if ref_frame.is_file() else live_frame
        if not image_path.is_file():
            raise HTTPException(status_code=404, detail="No reference or live frame available.")

        dino_onnx = models_root / "dinov3_vits16_fp32.onnx"
        if not dino_onnx.is_file() or not basic_det_root.is_dir():
            raise HTTPException(
                status_code=503,
                detail="Slow-path models are not installed in models_dir.",
            )

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "proposed_slots.json"
            cmd = [
                sys.executable,
                "-m",
                "stock_system.slot_proposer",
                "--image",
                str(image_path),
                "--dino-onnx",
                str(dino_onnx),
                "--basic-det",
                str(basic_det_root),
                "--roi-json",
                json.dumps([list(pt) for pt in config.roi_polygon]),
                "--out",
                str(out_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
            if proc.returncode != 0 or not out_path.is_file():
                raise HTTPException(
                    status_code=500,
                    detail=f"slot_proposer failed: {proc.stderr.strip()}",
                )
            return json.loads(out_path.read_text(encoding="utf-8"))

    return app
