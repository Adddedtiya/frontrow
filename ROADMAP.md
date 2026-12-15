# Frontrow — Implementation Timeline & Definition of Done

> **Repo Name:** `frontrow`  
> **Contract:** `ARCHITECTURE.md` + `.agents/rules/project-architecture-rules.md`  
> **Workflow:** Implement strictly in stage order (1 fresh agent session per stage). Do not advance to the next stage until every Definition-of-Done (DoD) check passes.

---

```mermaid
flowchart LR
    S0["Stage 0\nshared + boundaries"] --> S1["Stage 1\ncamera_handler"]
    S0 --> S2["Stage 2\nstock_system"]
    S1 & S2 --> S3["Stage 3\norchestrator"]
    S0 --> S4["Stage 4\nuser_interface"]
    S3 & S4 --> S5["Stage 5\nVirtual Store E2E"]
    S5 -. "Optional" .-> S6["Stage 6 (Iter 4.5)\nLearned Head / Seg"]
```

---

## Stage 0 — Repo Bootstrap & Frozen Contracts (`src/shared/`)
**Goal:** Establish the `uv` monorepo skeleton, frozen data contracts, and automated boundary enforcement.

**To Implement:**
- `pyproject.toml`: Core fast-path deps (`onnxruntime`, `opencv-python-headless`, `numpy`, `safetensors`, `pillow`, `httpx`, `tzdata`, `fastapi`, `uvicorn`) + optional `slowpath` group (`torch`, `transformers`, `sahi`).
- `src/shared/contracts.py`: Frozen enums (`CameraHealth`, `StockState`, `FacingMode`, `TimingPreset`, `PersonDetectorType`, `EventSeverity`) and dataclasses (`CameraConfig`, `SlotSpec`, `FramePacket`, `EventPayload`, `CommandRecord`) with JSON load/save and relative POSIX path helpers.
- `src/shared/timing.py`: `"fast"` and `"quiet"` timing presets + `timing_overrides` merge helper.
- `src/shared/db_schema.py`: SQLite WAL initialization (`PRAGMA journal_mode=WAL; synchronous=NORMAL; busy_timeout=5000;`) for `camera_state`, `slot_state`, `commands`.
- `tests/test_boundaries.py`: AST import test enforcing strict package isolation across all 4 packages.

**Definition of Done (Stage 0):**
- [ ] `uv sync` succeeds cleanly with zero AGPL/GPL packages.
- [ ] All schema round-trip unit tests pass.
- [ ] `pytest tests/test_boundaries.py` passes.

---

## Stage 1 — Camera Handler (`src/camera_handler/`)
**Goal:** Reliable multi-source frame ingestion, camera health FSM, and live preview output — completely agnostic to SKUs/ONNX.

**To Implement:**
- `src/camera_handler/sources.py`: `HttpJpegSource` (staggered 1 Hz polling + timeout), `VideoFileSource` (1 Hz MP4 replay for testing), `RtspSource` (optional).
- `src/camera_handler/health.py`: `CameraHealthMonitor` implementing `active`, `lights_off` (`mean_gray < 25` + `ZoneInfo` schedule), `frozen` (identical frame hash > 60 s via `time.monotonic()`), `offline` (timeout > 30 s), and `camera_moved` (ORB drift > 12 px or > 1.5° for 3 frames vs. `ref_frame.jpg`).
- `src/camera_handler/handler.py`: Per-camera 1-frame latest ring buffer (`maxsize=1`, drop-oldest), writes `camera_state` to SQLite WAL on health change, atomically writes `data/live/<camera_id>.jpg` (3-retry `os.replace`) for UI live view.

**Definition of Done (Stage 1):**
- [ ] Replays `sample/staffA_clean.mp4` at 1 Hz emitting valid `FramePacket`s.
- [ ] Unit tests verify all 5 health transitions (`lights_off`, `frozen`, `offline`, `camera_moved`, recovery to `active`).
- [ ] `data/live/<cam>.jpg` updates atomically without Windows `PermissionError`.
- [ ] `tests/test_boundaries.py` passes (zero `stock_system` / `onnxruntime` / `torch` imports).

---

## Stage 2 — Stock System (`src/stock_system/`)
**Goal:** Pure-ONNX 1-core inference engine, durable+cached anchor store, time-based 6-state Stock FSM, and isolated slow-path slot proposer.

**To Implement:**
- `src/stock_system/anchors.py`: `refs/SXX.jpg` (source of truth) + `cache/SXX.safetensors` (`float16`, `model_sha256` auto-rebuild, close handle immediately, 3-retry `os.replace`).
- `src/stock_system/state_store.py`: Zero-blob SQLite WAL read/write (write-on-change + 15–30 s batched flush) + `commands` table poller (`reanchor_slot`, `reload_config`, `recalibrate`).
- `src/stock_system/encoder_onnx.py`: 1-thread pure-ONNX `DINOv3 ViT-S/16` (`r=0` `14×14` dense patches).
- `src/stock_system/person_onnx.py`: 1-thread pure-ONNX `SSDLite320` (default) + optional `D-FINE-Nano` (`person_detector_type`).
- `src/stock_system/stock_fsm.py`: `time.monotonic()` 6-state FSM (`unknown`, `full`, `reduced`, `none`, `occluded`, `needs_check`), `"fast"`/`"quiet"` presets, `facing_mode` (`"3state"`/`"binary"`), cooldowns + `reduced → none` escalation bypass.
- `src/stock_system/worker.py`: Shared-ONNX multi-camera worker loop, JSONL event writer, evidence snapshot saver (per-camera daily cap + 7-day pruner), and JSON worker heartbeat.
- `src/stock_system/slot_proposer.py`: Standalone CLI subprocess (`python -m stock_system.slot_proposer`) wrapping `basic_det` + IoA NMS + row-bounded centroid clustering (ONLY module allowed to import `torch`).

**Definition of Done (Stage 2):**
- [ ] Runs `staffA_clean`, `staffB_occluded`, and `superB_occluded_multistate` concurrently as 3 cameras on 1 core at **< 1,000 ms/tick**, with **0 stationary-person false `NONE`s** and **`torch` NOT in `sys.modules`**.
- [ ] Killing and restarting the worker mid-run resumes states cleanly from SQLite WAL without duplicate alerts.
- [ ] Inserting a `reanchor_slot` row into SQLite `commands` atomically updates `refs/SXX.jpg` + `cache/SXX.safetensors` and resets state → `full`.
- [ ] `slot_proposer.py` CLI outputs valid `SlotSpec` JSON on `camera_000_frame.jpg`.
- [ ] `tests/test_boundaries.py` passes.

---

## Stage 3 — Multi-Core Orchestrator (`src/orchestrator.py`)
**Goal:** Thin (~80-line) cross-platform entrypoint wiring `camera_handler` + `W` spawned 1-core `stock_system` workers.

**To Implement:**
- `src/orchestrator.py`: Loads `data/configs/cameras/*.json`, shards cameras across `W` workers using `mp.get_context("spawn")`, passes raw JPEG `bytes` over per-camera `maxsize=1` drop-oldest queues, handles `SIGINT`/`SIGTERM` + `mp.Event()` clean shutdown.

**Definition of Done (Stage 3):**
- [ ] `uv run python -m orchestrator` starts cleanly on Windows/macOS/Linux with `W >= 2` workers.
- [ ] `Ctrl+C` / `SIGTERM` shuts down all workers cleanly and flushes SQLite WAL with zero orphan processes.
- [ ] Simulated worker slowdown drops stale frames cleanly (no memory growth or lag buildup).

---

## Stage 4 — Demo Browser UI (`src/user_interface/`)
**Goal:** Zero-Node, `uv`-native browser dashboard & interactive box editor communicating strictly via SQLite WAL + files.

**To Implement:**
- `src/user_interface/api.py`: `FastAPI` + `uvicorn` (`uv run python -m user_interface`, port 8000):
  - Read endpoints: `GET /api/cameras`, `GET /api/cameras/{id}/state`, `GET /api/events`, static mounts for `data/live/`, `data/anchors/*/refs/`, `data/snapshots/`.
  - Write/Command endpoints: `PUT /api/cameras/{id}/config`, `POST /api/cameras/{id}/slots/{slot_id}/reanchor`, `POST /api/cameras/{id}/recalibrate`, `POST /api/cameras/{id}/propose_slots` (spawns `slot_proposer.py` subprocess).
- `src/user_interface/static/index.html` (vanilla HTML/CSS/JS):
  - **Live Shelf Monitor:** Camera switcher, `CameraHealth` badge, live JPEG + color-coded SVG slot overlays (1–2 s poll), click-slot drawer showing **"Expected vs. Now"** thumbnails + metrics + 1-tap **"Restocked / Re-Anchor"**.
  - **Alerts & Event Feed:** Severity-filtered `events/*.jsonl` stream with thumbnails + inline Re-Anchor.
  - **Interactive Slot & ROI Editor:** Propose Slots button, **draw / move / resize (8 handles) / delete / merge** boxes, **undo/redo (`Ctrl+Z`)**, draggable **ROI polygon** vertices, draggable **`empty_shelf_sample_xyxy`**, metadata editor (`slot_id`, `sku_id`, `sku_name`, `facing_mode`, `enabled`, `timing_preset`, `person_detector_type`, `schedule`), atomic Save + `reload_config`.

**Definition of Done (Stage 4):**
- [ ] End-to-end browser walkthrough works: Propose Slots → draw/move/resize/delete boxes → Save → Live Monitor reflects changes → trigger depletion → tap Re-Anchor → slot returns to `full`.
- [ ] Restarting `user_interface` has zero effect on running `orchestrator`.
- [ ] `tests/test_boundaries.py` passes (zero `cv2` / `onnxruntime` / `stock_system` / `camera_handler` imports).

---

## Stage 5 — Virtual Store E2E & Multi-Camera Load Test
**Goal:** Automated ground-truth accuracy scoring and multi-camera soak test before live store deployment.

**To Implement:**
- `scripts/virtual_store.py`: Lightweight HTTP JPEG server compositing 3–5 layered `FULL` + `EMPTY` bays + extracted shopper/arm cutouts into 10–100 virtual camera streams (`http://localhost:9000/cam_XXX/snap.jpg`) with scripted events (`reduced`, `none`, `needs_check`, `occluded`, `lights_off`, `camera_moved`, `frozen`).
- `scripts/score_virtual_store.py`: Compares `data/events/*.jsonl` against simulator ground truth.

**Definition of Done (Stage 5):**
- [ ] Automated precision/recall & time-to-detect report passes target thresholds across all 5 stock states and all 5 camera health states.
- [ ] Multi-camera soak test confirms flat RAM (~250 MB/worker), bounded disk usage (snapshot cap + pruner), and zero `SQLITE_BUSY` errors.

---

## Stage 6 — Optional Iteration 4.5 Optimizations (Post-Demo)
- **Candidate A:** Tiny (~50 KB) learned 4-class change head on frozen DINOv3 patches (300–1,500 virtual+real slot pairs) to replace hand-tuned scalar thresholds.
- **Candidate B:** Lightweight 3-class empty-shelf segmenter (only if zero-reference cold-start is needed later).
