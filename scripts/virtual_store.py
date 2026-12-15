"""Lightweight HTTP JPEG Virtual Store server for 2-camera E2E testing.

Serves synthetic shelf bays at http://127.0.0.1:<port>/<camera_id>/snap.jpg
with scripted stock depletion, wrong-SKU, lights_off, frozen, and camera_moved
events, and writes a ground-truth JSON manifest for automated scoring.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np

from shared.contracts import (
    CameraConfig,
    DetectorConfig,
    FacingMode,
    ScheduleConfig,
    SlotSpec,
    SourceConfig,
    TimingPreset,
    make_utc_timestamp,
    save_camera_config,
    write_json_atomic,
)


@dataclass(frozen=True)
class ScriptedEvent:
    """One ground-truth event scheduled on a virtual camera."""

    start_s: float
    end_s: float
    camera_id: str
    slot_id: str | None
    kind: str  # "reduced", "none", "needs_check", "lights_off", "camera_moved", "frozen"


def _draw_shelf_bay(
    width: int,
    height: int,
    seed: int,
    slot_boxes: dict[str, tuple[int, int, int, int]],
    slot_states: dict[str, str],
    lights_off: bool = False,
    shift_x: int = 0,
) -> np.ndarray:
    """Render one synthetic retail shelf bay with textured products and empty shelf."""
    if lights_off:
        return np.full((height, width, 3), 6, dtype=np.uint8)

    rng = np.random.default_rng(seed)
    canvas = np.full((height, width, 3), 75, dtype=np.uint8)
    # Draw shelf divider rails and background texture for ORB keypoints.
    for row_y in (55, 225, 345):
        cv2.rectangle(canvas, (0, row_y), (width, row_y + 8), (110, 110, 115), -1)
    for _ in range(30):
        bx = int(rng.integers(10, width - 25))
        by = int(rng.integers(10, 48))
        cv2.rectangle(canvas, (bx, by), (bx + 14, by + 14), (160, 165, 170), -1)

    for slot_id, (x1, y1, x2, y2) in slot_boxes.items():
        state = slot_states.get(slot_id, "full")
        if state == "none":
            continue
        if state == "needs_check":
            # Different high-contrast pattern with dense packaging edges.
            cv2.rectangle(canvas, (x1 + 6, y1 + 6), (x2 - 6, y2 - 6), (220, 40, 200), -1)
            for stripe_x in range(x1 + 12, x2 - 12, 16):
                cv2.line(canvas, (stripe_x, y1 + 10), (stripe_x, y2 - 10), (20, 240, 240), 3)
            continue

        # Draw 4 vertical product cans/boxes for FULL, or 2 for REDUCED.
        n_items = 4 if state == "full" else 2
        slot_w = x2 - x1
        item_w = max(12, (slot_w - 20) // 4)
        base_color = (40, 170, 235) if slot_id == "S01" else (60, 205, 110)
        accent_color = (25, 65, 180) if slot_id == "S01" else (20, 90, 45)
        for idx in range(n_items):
            ix1 = x1 + 8 + idx * (item_w + 4)
            ix2 = min(x2 - 6, ix1 + item_w)
            cv2.rectangle(canvas, (ix1, y1 + 10), (ix2, y2 - 8), base_color, -1)
            cv2.rectangle(canvas, (ix1 + 3, y1 + 28), (ix2 - 3, y1 + 62), accent_color, -1)
            cv2.circle(canvas, ((ix1 + ix2) // 2, y2 - 35), 10, (245, 245, 245), -1)

    if shift_x != 0:
        matrix = np.float32([[1.0, 0.0, float(shift_x)], [0.0, 1.0, 0.0]])
        canvas = cv2.warpAffine(canvas, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
    return canvas


class VirtualStoreServer:
    """Thread-safe HTTP JPEG server simulating 2 store cameras with ground truth."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        num_cameras: int = 2,
        events: list[ScriptedEvent] | None = None,
    ) -> None:
        self.host = host
        self.num_cameras = max(1, int(num_cameras))
        self.camera_ids = [f"vcam_{idx:03d}" for idx in range(1, self.num_cameras + 1)]
        self.width = 640
        self.height = 360
        self.slot_boxes: dict[str, tuple[int, int, int, int]] = {
            "S01": (60, 75, 260, 215),
            "S02": (340, 75, 540, 215),
        }
        self.events = events if events is not None else self._default_events()
        self._start_mono: float | None = None
        self._frozen_cache: dict[str, bytes] = {}
        self._server = ThreadingHTTPServer((self.host, int(port)), self._build_handler())
        self.port = int(self._server.server_address[1])
        self._thread: threading.Thread | None = None

    def _default_events(self) -> list[ScriptedEvent]:
        """Return default scripted depletion events for 2 virtual cameras."""
        items = [
            ScriptedEvent(4.0, 25.0, "vcam_001", "S01", "none"),
        ]
        if self.num_cameras >= 2:
            items.append(ScriptedEvent(4.0, 25.0, "vcam_002", "S02", "reduced"))
        return items

    def start(self, start_timeline: bool = True) -> None:
        """Start the HTTP server in a daemon thread."""
        self._start_mono = time.monotonic() if start_timeline else None
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="virtual-store-http",
            daemon=True,
        )
        self._thread.start()

    def start_timeline(self) -> None:
        """Start or reset the scripted event timeline clock."""
        self._start_mono = time.monotonic()

    def stop(self) -> None:
        """Shut down the HTTP server and join its thread."""
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def render_camera_jpeg(self, camera_id: str) -> bytes:
        """Render the current JPEG frame for camera_id based on elapsed time."""
        elapsed_s = (
            -1.0 if self._start_mono is None else (time.monotonic() - self._start_mono)
        )
        slot_states = {sid: "full" for sid in self.slot_boxes}
        lights_off = False
        shift_x = 0
        frozen = False

        for ev in self.events:
            if ev.camera_id != camera_id:
                continue
            if ev.start_s <= elapsed_s <= ev.end_s:
                if ev.kind == "lights_off":
                    lights_off = True
                elif ev.kind == "camera_moved":
                    shift_x = 32
                elif ev.kind == "frozen":
                    frozen = True
                elif ev.slot_id is not None:
                    slot_states[ev.slot_id] = ev.kind

        if frozen and camera_id in self._frozen_cache:
            return self._frozen_cache[camera_id]

        seed = 100 + self.camera_ids.index(camera_id)
        frame = _draw_shelf_bay(
            width=self.width,
            height=self.height,
            seed=seed,
            slot_boxes=self.slot_boxes,
            slot_states=slot_states,
            lights_off=lights_off,
            shift_x=shift_x,
        )
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        assert ok
        raw_bytes = encoded.tobytes()
        if frozen:
            self._frozen_cache[camera_id] = raw_bytes
        return raw_bytes

    def write_configs_and_ground_truth(self, data_dir: Path | str) -> Path:
        """Write CameraConfig JSON files and ground_truth.json into data_dir."""
        root = Path(data_dir)
        for cam_id in self.camera_ids:
            slots = tuple(
                SlotSpec(
                    slot_id=sid,
                    sku_id=f"SKU_{cam_id}_{sid}",
                    sku_name=f"Virtual Product {sid}",
                    xyxy=box,
                    facing_mode=FacingMode.THREE_STATE,
                    n_items_full=4,
                    anchor_version=1,
                    anchored_at=make_utc_timestamp(),
                    enabled=True,
                )
                for sid, box in self.slot_boxes.items()
            )
            cfg = CameraConfig(
                schema_version="1.0",
                camera_id=cam_id,
                store_id="virtual_store01",
                aisle="virtual_aisle",
                source=SourceConfig(
                    type="http_jpeg",
                    url=f"http://{self.host}:{self.port}/{cam_id}/snap.jpg",
                    poll_interval_s=0.5,
                    timeout_s=2.0,
                ),
                schedule=ScheduleConfig(
                    timezone="Asia/Jakarta",
                    open_hhmm="00:00",
                    close_hhmm="23:59",
                    min_mean_gray=25.0,
                ),
                resolution=(self.width, self.height),
                roi_polygon=((0, 0), (self.width, 0), (self.width, self.height), (0, self.height)),
                empty_shelf_sample_xyxy=(270, 90, 330, 190),
                detector=DetectorConfig(empty_anchor_min_sim=0.30),
                timing_preset=TimingPreset.FAST,
                slots=slots,
            )
            save_camera_config(root / "configs" / "cameras" / f"{cam_id}.json", cfg)

        gt_path = root / "state" / "virtual_store_ground_truth.json"
        write_json_atomic(
            gt_path,
            {
                "cameras": self.camera_ids,
                "events": [
                    {
                        "start_s": ev.start_s,
                        "end_s": ev.end_s,
                        "camera_id": ev.camera_id,
                        "slot_id": ev.slot_id,
                        "kind": ev.kind,
                    }
                    for ev in self.events
                ],
            },
        )
        return gt_path

    def _build_handler(self) -> type[BaseHTTPRequestHandler]:
        """Create an HTTP handler class bound to this VirtualStoreServer."""
        parent = self

        class _SnapshotHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                parts = [p for p in self.path.split("?", 1)[0].split("/") if p]
                if len(parts) == 2 and parts[1] == "snap.jpg" and parts[0] in parent.camera_ids:
                    body = parent.render_camera_jpeg(parts[0])
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:
                return

        return _SnapshotHandler


def main() -> None:
    """Run the 2-camera Virtual Store HTTP server from the command line."""
    parser = argparse.ArgumentParser(description="Run 2-camera Virtual Store HTTP JPEG server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--cameras", type=int, default=2)
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    server = VirtualStoreServer(host=args.host, port=args.port, num_cameras=args.cameras)
    gt_path = server.write_configs_and_ground_truth(args.data_dir)
    print(f"Virtual Store listening on http://{args.host}:{server.port} (ground truth: {gt_path})")
    server.start()
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
