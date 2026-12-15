# Shelf Quantity — Frozen Architecture & Data Contract

> **Status:** LOCKED FOR ITERATION 4 IMPLEMENTATION  
> **Purpose:** Single source of truth for any fresh agent or engineer working on `camera_handler`, `stock_system`, or `user_interface`.  
> **Rule:** Do **not** rename schema fields, enum values, directory paths, or boundary interfaces without explicit user approval.

---

## 0. Hard Project Constraints (Non-Negotiable)

1. **Zero AGPL / GPL / strong copyleft licenses:** Never install `ultralytics` or GPL/AGPL packages. Allowed: MIT, Apache-2.0, BSD-3-Clause, and Meta's non-copyleft DINOv3 license.
2. **Pure ONNX Runtime in the 1 Hz fast path:** `stock_system` fast path must run strictly on `onnxruntime + opencv-python-headless + numpy + safetensors + sqlite3` (**no `torch` import in the 1 Hz worker**). PyTorch is only allowed in the slow path (`basic_det`) or offline export scripts.
3. **1 CPU thread per worker:** Pin `OMP_NUM_THREADS=1`, `intra_op_num_threads=1`, `inter_op_num_threads=1`. Share **1 ONNX session per CPU core** across all cameras assigned to that core.
4. **No embedding blobs in SQLite or JSON:**
   - `anchors/<camera_id>/refs/SXX.jpg` = durable source of truth (~10 KB JPEG).
   - `anchors/<camera_id>/cache/SXX.safetensors` = rebuildable float16 cache (~150 KB, `mmap`, atomic `os.replace`, `model_sha256` header).
   - `state/runtime_state.sqlite` (WAL mode) = tiny live metadata only (<1 MB).
5. **Visual merchandising goal:** Pulling back-row stock forward ("facing") counts as `full`.
6. **Already-exported ONNX models in this workspace (reuse, do not re-download):**
   - `outputs/phase1_bench/dinov3_vits16_fp32.onnx` (86.5 MB, primary backbone)
   - `outputs/iter3/ssdlite320_person_fp32.onnx` (13.8 MB, BSD-3, default person mask)
   - `outputs/iter3/det_bench/dfine_nano_640.onnx` (15.5 MB, Apache-2.0, optional NMS-free person mask)
   - Offline caches: `.cache/hf/` and `.cache/torch/`

---

## 1. Frozen Code & Data Layout

### Code Subsystems (Strict 3-Way Decoupling + Thin Orchestrator)
```text
src/
├── shared/                      # Frozen dataclasses, enums, SQLite schema ONLY (zero ML/CV deps)
│   ├── contracts.py             # CameraHealth, StockState, FramePacket, EventPayload, CameraConfig, SlotSpec
│   └── timing.py                # "fast" and "quiet" timing presets
├── camera_handler/              # Subsystem 1: Ingestion & Health (imports ONLY shared + opencv/httpx)
│   ├── sources.py               # HTTP JPEG snapshot, RTSP, MP4 file replay
│   ├── health.py                # CameraHealth FSM (LIGHTS_OFF, FROZEN, OFFLINE, CAMERA_MOVED via ORB)
│   └── handler.py               # 1-frame latest ring buffer per camera -> get_latest(camera_id) -> FramePacket
├── stock_system/                # Subsystem 2: Pure-ONNX Engine (imports ONLY shared + ort/cv2/safetensors/sqlite3)
│   ├── anchors.py               # refs/SXX.jpg + cache/SXX.safetensors (atomic os.replace + model_sha256 check)
│   ├── state_store.py           # Zero-blob SQLite WAL store (camera_state + slot_state + commands)
│   ├── encoder_onnx.py          # Pure-ONNX DINOv3 ViT-S/16 dense patch extractor (r=0)
│   ├── person_onnx.py           # Pure-ONNX SSDLite320 (default) / D-FINE-Nano (optional)
│   ├── stock_fsm.py             # Time-based Per-Slot Stock FSM (fast/quiet + cooldowns + escalation)
│   ├── worker.py                # 1-core shared-ONNX multi-camera worker + heartbeat telemetry
│   └── slot_proposer.py         # Slow-path basic_det CLI subprocess (ONLY module allowed to import torch)
├── user_interface/              # Subsystem 3: Staff & Ops Layer (imports ONLY shared + sqlite3; NO ONNX/OpenCV)
│   └── api.py                   # Thin read/command interface via SQLite WAL + files
└── orchestrator.py              # Thin (~80-line) glue: starts camera_handler + W spawned 1-core stock workers
```
*Note: Existing Iteration 1–3 prototype files under `src/shelf_quantity/` remain as tested reference logic (reuse core math/ONNX functions rather than rewriting from scratch).*

### Runtime Data Layout
```text
data/
├── models/                                  # Pure ONNX weights (read-only)
├── configs/cameras/<camera_id>.json         # Frozen CameraConfig JSON
├── anchors/<camera_id>/
│   ├── ref_frame.jpg                        # Full-shelf reference frame (drift guard + UI)
│   ├── refs/S01.jpg ... empty_shelf.jpg     # Durable source-of-truth RGB crops
│   └── cache/S01.safetensors ...            # Rebuildable float16 tensor cache
├── state/runtime_state.sqlite               # SQLite WAL (zero blobs)
├── events/YYYY-MM-DD/<camera_id>.jsonl      # Append-only EventPayload stream
└── snapshots/<camera_id>/<ts>_<slot>_<state>.jpg  # Transition evidence crops (7d retention)
```

---

## 2. Frozen Schemas & Enums

### 2.1 Enums (Exact String Values)
- `CameraHealth`: `"init"`, `"active"`, `"lights_off"`, `"frozen"`, `"offline"`, `"camera_moved"`
- `StockState`: `"unknown"`, `"full"`, `"reduced"`, `"none"`, `"occluded"`, `"needs_check"`
- `FacingMode`: `"3state"`, `"binary"`
- `TimingPreset`: `"fast"`, `"quiet"`
- `PersonDetectorType`: `"ssdlite320"`, `"dfine_nano"`
- `EventSeverity`: `"info"`, `"warn"`, `"action"`

### 2.2 CameraConfig (`data/configs/cameras/<camera_id>.json`)
```json
{
  "schema_version": "1.0",
  "camera_id": "store01_aisle03_cam01",
  "store_id": "store01",
  "aisle": "beverages_snacks",
  "source": {
    "type": "http_jpeg",
    "url": "http://10.0.1.42/snap.jpg",
    "poll_interval_s": 1.0,
    "timeout_s": 2.0
  },
  "schedule": {
    "timezone": "Asia/Jakarta",
    "open_hhmm": "07:00",
    "close_hhmm": "22:00",
    "min_mean_gray": 25.0
  },
  "resolution": [1920, 1080],
  "roi_polygon": [[345, 86], [1900, 86], [1900, 778], [345, 778]],
  "empty_shelf_sample_xyxy": [1170, 150, 1380, 300],
  "detector": {
    "person_detector_type": "ssdlite320",
    "person_conf_thresh": 0.35,
    "person_overlap_thresh": 0.15,
    "patch_dist_thresh": 0.23,
    "reduced_frac_thresh": 0.14,
    "none_frac_thresh": 0.72,
    "full_frac_thresh": 0.09,
    "empty_anchor_min_sim": 0.40
  },
  "timing_preset": "quiet",
  "timing_overrides": {},
  "slots": [
    {
      "slot_id": "S01",
      "sku_id": "8991234567890",
      "sku_name": "Minyakita 1L Pouch",
      "xyxy": [450, 110, 820, 290],
      "facing_mode": "3state",
      "n_items_full": 4,
      "anchor_version": 1,
      "anchored_at": "2026-12-15T00:00:00Z",
      "enabled": true
    }
  ]
}
```

### 2.3 Per-Slot Anchor Cache (`data/anchors/<camera_id>/cache/<slot_id>.safetensors`)
- **Tensors (`float16`):** `ref_full_global (384,)`, `ref_full_patches (14, 14, 384)`, `ref_grad (48, 48)`
- **Metadata header:** `{"model_id": "dinov3_vits16", "model_sha256": "<sha256>", "anchor_version": "1", "anchored_at": "<iso8601>"}`
- Auto-rebuild from `refs/<slot_id>.jpg` if missing or `model_sha256` mismatches.

### 2.4 EventPayload (`data/events/YYYY-MM-DD/<camera_id>.jsonl`)
```json
{
  "event_id": "evt_01JFK9X2...",
  "ts_utc": "2026-12-15T08:14:22Z",
  "store_id": "store01",
  "camera_id": "store01_aisle03_cam01",
  "event_type": "slot_transition",
  "slot_id": "S01",
  "sku_id": "8991234567890",
  "from_state": "full",
  "to_state": "reduced",
  "severity": "action",
  "metrics": {
    "changed_frac": 0.566,
    "empty_sim": 0.416,
    "global_dist": 0.284,
    "grad_diff_ref": 0.312,
    "persisted_s": 16.0
  },
  "evidence_crop": "snapshots/store01_aisle03_cam01/20261215T081422Z_S01_reduced.jpg",
  "alert_emitted": true,
  "suppressed_reason": null
}
```

### 2.5 SQLite WAL Tables (`data/state/runtime_state.sqlite`)
- `camera_state(camera_id TEXT PK, health_state TEXT, last_frame_ts REAL, last_frame_hash TEXT, frozen_since_ts REAL, drift_dx REAL, drift_dy REAL, drift_deg REAL)`
- `slot_state(camera_id TEXT, slot_id TEXT, state TEXT, last_known_stock_state TEXT, pending_state TEXT, pending_since_ts REAL, occluded_since_ts REAL, last_verified_ts REAL, last_changed_frac REAL, last_alert_ts REAL, last_alert_state TEXT, anchor_version INT, PRIMARY KEY(camera_id, slot_id))`
- `commands(cmd_id INTEGER PK AUTOINCREMENT, ts_utc TEXT, camera_id TEXT, slot_id TEXT, action TEXT, payload_json TEXT, status TEXT)` — `action ∈ {"reanchor_slot", "reload_config", "recalibrate"}`, `status ∈ {"pending", "done", "failed"}`. Allows `user_interface` (in any language/process) to command `stock_system` workers cleanly with zero direct Python IPC!

---

## 3. Frozen Timing Presets & State Machine Rules

| Parameter | `"fast"` | `"quiet"` |
|---|---:|---:|
| `persist_to_reduced_s` | `2.0 s` | `20.0 s` |
| `persist_to_none_s` | `3.0 s` | `25.0 s` |
| `persist_to_full_s` | `4.0 s` | `30.0 s` |
| `persist_to_needs_check_s` | `5.0 s` | `45.0 s` |
| `sustained_occlusion_s` | `30.0 s` | `300.0 s` |
| `alert_cooldown_reduced_s` | `120.0 s` | `1800.0 s` |
| `alert_cooldown_none_s` | `60.0 s` | `900.0 s` |

- **Camera Health gate:** If `health_state != "active"`, hold all slots (0 DINO calls, 0 stock alerts).
- **Escalation rule:** `reduced → none` **always bypasses** `alert_cooldown_reduced_s`.
- **Occlusion recovery:** Leaving `occluded` restores `last_known_stock_state` and queues immediate verification.
- **Re-anchor:** `reanchor_slot(camera_id, slot_id, frame)` atomically updates `refs/SXX.jpg` + `cache/SXX.safetensors`, increments `anchor_version`, and sets state → `full`.

---

## 4. Boundary Interfaces Between Subsystems

| Boundary Call | Producer → Consumer |
|---|---|
| `CameraHandler.get_latest(camera_id) -> Optional[FramePacket]` | `camera_handler` → `stock_system` |
| `StockSystem.process(packet: FramePacket) -> list[EventPayload]` | `stock_system` worker loop |
| `StockSystem.get_state(camera_id) -> dict` | `stock_system` → `user_interface` |
| `StockSystem.reanchor_slot(camera_id, slot_id, frame_bgr) -> None` | `user_interface` → `stock_system` |
| `SlotProposer.propose(frame_bgr, roi_polygon) -> list[SlotSpec]` | `stock_system` (slow path) → `user_interface` |

---

## 5. Scaling & Runtime Implementation Rules (10–100+ Cameras)

Any fresh agent implementing `camera_handler` or `stock_system` **must** enforce these operational rules:

1. **Monotonic Clocks for Persistence:** Use `time.monotonic()` for all elapsed persistence/occlusion/cooldown durations (`pending_since`, `occluded_since`, `frozen_since`) so NTP jumps or DST changes never break hysteresis. Use UTC ISO-8601 (`ts_utc`) only for persisted logs and API payloads.
2. **SQLite WAL Write Batching (Zero `SQLITE_BUSY`):** Open with `PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=5000;`. Write `slot_state` only on actual state/pending change + a batched 15–30 s worker flush (never commit 100 cameras every 1 s).
3. **Staggered HTTP JPEG Polling:** Offset each camera's 1 Hz poll by `camera_idx / N_cams` seconds to prevent network/NIC micro-bursts across 50–100+ cameras.
4. **Strict 1-Thread / 1-Shared-ONNX-Session Per Core:** Never let ONNX Runtime default to multi-threading inside a multi-process worker pool (causes thread oversubscription). Fixed input shapes (`224×224`, `320×320`, `640×640`) keep the ONNX memory arena flat indefinitely (~250 MB/worker).
5. **Disk Quota on Evidence Snapshots:** Enforce a per-camera daily snapshot cap (e.g., max 200 crops/cam/day) + 7-day auto-pruner so a flickering/flapping camera cannot fill the disk.
6. **Hardware Sizing Notes:**
   - **Apple Silicon (M1–M4):** Use native ARM64 Python + CPU EP (~2.5–4.5× dev VM/P-core; count E-cores as ~0.4×).
   - **Ryzen 1st Gen (Zen 1):** Half-width 128-bit AVX2 (~0.8–1.1× dev VM/core, ~2× slower than Zen 2/Ryzen 3000); 1-worker-per-core avoids cross-CCX penalty.
   - **Intel Hybrid (12th–14th Gen):** Discount E-cores (~0.4–0.5× P-core); prefer Linux for predictable headless worker scheduling.

---

## 6. Cross-Platform Rules (Windows / macOS / Linux + `uv`)

1. **`multiprocessing` `"spawn"` everywhere:** Always use `mp.get_context("spawn")` (never rely on Linux `fork`, which deadlocks OpenCV/ONNX/SQLite). Pass only pickleable paths, config dicts, and raw JPEG `bytes` across queues; guard all entrypoints with `if __name__ == "__main__":`.
2. **Portable Paths:** Use `pathlib.Path` everywhere in code. Store only **relative POSIX paths** (`"snapshots/cam01/..."`) inside JSON and SQLite — never `C:\...` backslashes.
3. **Windows-Safe Atomic Writes:** Never hold persistent `mmap` handles open on `.safetensors` files (load into NumPy arrays and close immediately), and wrap `os.replace(tmp, dst)` in a 3-retry loop (`50 ms` backoff) so concurrent readers never hit Windows `PermissionError`.
4. **Timezone Data (`tzdata`):** Include `tzdata` in `pyproject.toml` so `zoneinfo.ZoneInfo` works identically on Windows (which lacks a system IANA tzdb) as on Linux/macOS.
5. **No OS-Specific Syscalls:** Never import `fcntl` or assume `/proc/`; guard optional CPU affinity (`os.sched_setaffinity`) behind `hasattr(os, "sched_setaffinity")`. Use `SIGINT`/`SIGTERM` + `mp.Event()` for graceful shutdown on all 3 OSes.
6. **Pure `uv` Dependency Split:** Keep fast-path deps (`onnxruntime`, `opencv-python-headless`, `numpy`, `safetensors`, `pillow`, `httpx`, `tzdata`) in core `dependencies` (native wheels on Windows x64, macOS arm64/x64, Linux x64/arm64), and isolate slow-path PyTorch (`torch`, `transformers`, `sahi`) in an optional group so fast-path `uv sync` stays lean everywhere.

---

## 7. Demo Browser UI Specification (`src/user_interface/`)

- **Stack:** `FastAPI` + `uvicorn` (MIT/BSD) serving JSON endpoints + static HTML/CSS/vanilla-JS canvas UI at `http://localhost:8000` (`uv run python -m user_interface`). Zero Node/npm build step; zero ONNX/OpenCV imports.
- **Communication:** Read-only from `runtime_state.sqlite`, `events/*.jsonl`, `refs/*.jpg`, `snapshots/*.jpg`, `ref_frame.jpg`; writes `configs/cameras/<cam>.json` and inserts `commands` rows (`reanchor_slot`, `reload_config`, `recalibrate`).
- **Required Views & Interactive Editor Capabilities:**
  1. **Live Shelf Monitor:** Camera switcher + `CameraHealth` badge, live SVG state overlays (`full`/`reduced`/`none`/`occluded`/`needs_check`), click-slot drawer showing **"Expected (`refs/SXX.jpg`) vs. Now (`snapshots/...jpg`)"**, metrics, and 1-tap **"Restocked / Re-Anchor"** button.
  2. **Alerts & Event Feed:** Filterable (`action`/`warn`/`info`) stream from `events/*.jsonl` with thumbnails and inline 1-tap Re-Anchor.
  3. **Interactive Slot & ROI Editor (HTML5 Canvas / SVG on `ref_frame.jpg`):**
     - **Propose Slots:** Button triggering slow-path `slot_proposer.py` subprocess to pre-populate candidate boxes.
     - **Box Editing:** Draw new slot boxes (click-drag), **move** boxes (drag body), **resize** boxes (corner/edge handles), **delete** (`Delete`/`Backspace`), **merge** 2 selected boxes, and **undo/redo** (`Ctrl+Z`).
     - **ROI & Empty-Shelf Sample:** Draw/edit draggable vertices for `roi_polygon` and drag/resize the `empty_shelf_sample_xyxy` box.
     - **Slot & Camera Metadata Panel:** Edit `slot_id`, `sku_id`, `sku_name`, `facing_mode` (`"3state"` / `"binary"`), `enabled` toggle, camera `timing_preset` (`"fast"` / `"quiet"`), `person_detector_type` (`"ssdlite320"` / `"dfine_nano"`), and `schedule` (`open_hhmm`/`close_hhmm`).
     - **Save & Apply:** Atomically saves `configs/cameras/<cam>.json` and inserts `reload_config` into SQLite `commands`.
