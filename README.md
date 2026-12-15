# Frontrow

Frontrow monitors retail shelf stock with camera ingestion, pure-ONNX inference, and a browser interface.

This repository is a Python monorepo managed with `uv`. It follows the frozen contracts in [ARCHITECTURE.md](ARCHITECTURE.md) and the stage plan in [ROADMAP.md](ROADMAP.md).

## Monorepo Layout

```text
frontrow/
├── ARCHITECTURE.md          # Frozen schemas, enums, paths, and boundary rules
├── ROADMAP.md               # Stage-by-stage plan and Definition of Done checks
├── pyproject.toml           # uv dependencies and package configuration
├── src/
│   ├── shared/              # Frozen dataclasses, enums, timing presets, SQLite WAL schema (stdlib only)
│   ├── camera_handler/      # Frame ingestion, camera health checks, and live frame output
│   ├── stock_system/        # Pure-ONNX inference engine, anchor cache, and stock FSM
│   ├── user_interface/      # FastAPI browser dashboard and slot editor (no ONNX or OpenCV)
│   └── orchestrator.py      # Thin multi-core launcher for camera_handler and stock workers
├── tests/                   # Import boundary tests and unit tests
├── sample/                  # Sample shelf images and videos for tests (git-tracked)
└── data/
    ├── models/              # Pre-exported ONNX weights and basic_det/ (git-tracked)
    ├── configs/cameras/     # Per-camera JSON configuration files
    ├── anchors/             # Per-camera reference crops and float16 safetensors caches
    ├── state/               # SQLite WAL runtime metadata (zero embedding blobs)
    ├── events/              # Daily JSONL event logs
    ├── snapshots/           # Transition evidence crops (7-day retention)
    └── live/                # Latest camera preview frames for the browser UI
```

## Package Boundaries

The automated AST test in `tests/test_boundaries.py` enforces these import rules:

- `src/shared/` imports only `shared` and the Python standard library.
- `src/camera_handler/` imports only `shared`, OpenCV, and HTTP/camera client libraries. It never imports `stock_system`, `user_interface`, or `onnxruntime`.
- `src/stock_system/` runs the 1 Hz fast path on `onnxruntime`, OpenCV, NumPy, `safetensors`, and `sqlite3`. It never imports `camera_handler`, `user_interface`, or `torch`.
- `src/stock_system/slot_proposer.py` is the only module that may import `torch`, `transformers`, or `sahi`, and it runs as an isolated CLI subprocess.
- `src/user_interface/` imports only `shared`, `sqlite3`, and web libraries. It communicates with workers strictly through SQLite WAL (`camera_state`, `slot_state`, `commands`) and files under `data/`.

## Setup

Prerequisites:
- Python 3.13 or newer
- [`uv`](https://docs.astral.sh/uv/)

Install the core fast-path and test dependencies:

```bash
uv sync
```

Install the optional slow-path dependencies for `slot_proposer.py` only when needed:

```bash
uv sync --extra slowpath
```

## Verification

Run the full test suite, including package boundary checks:

```bash
uv run pytest -v
```

Run only the import boundary tests:

```bash
uv run pytest tests/test_boundaries.py
```

## Core Constraints

- **Licensing:** Use only permissive licenses (MIT, Apache-2.0, BSD-3-Clause, and Meta's non-copyleft DINOv3 weights). Do not install AGPL or GPL packages.
- **Cross-Platform Safety:** Use `multiprocessing.get_context("spawn")`, `pathlib.Path`, relative POSIX paths in JSON and SQLite, Windows-safe atomic `os.replace` retries, and `tzdata` for `zoneinfo.ZoneInfo`.
- **Storage Split:** Keep durable RGB crops in `data/anchors/<cam>/refs/`, rebuildable `float16` caches in `data/anchors/<cam>/cache/`, and live metadata only in `data/state/runtime_state.sqlite`.
- **Code Style:** Keep frozen `ARCHITECTURE.md` contract names verbatim. Write all internal names, docstrings, comments, and logs in ASD-STE100 Simplified Technical English.

## Running Frontrow

### 1. Run the 2-Camera Virtual Store Demo

Start these three commands in separate terminals from the repository root:

```bash
# Terminal 1: start the 2-camera Virtual Store HTTP JPEG feed and write configs
uv run python scripts/virtual_store.py --cameras 2 --port 9000 --data-dir data

# Terminal 2: start the 2-core orchestrator
uv run python -m orchestrator --data-dir data --workers 2

# Terminal 3: start the browser dashboard and open http://127.0.0.1:8000
uv run python -m user_interface --data-dir data --port 8000
```

Score emitted events against the Virtual Store ground truth:

```bash
uv run python scripts/score_virtual_store.py --data-dir data --ground-truth data/state/virtual_store_ground_truth.json
```

### 2. Connect Real Store Cameras

Add one JSON configuration file per camera under `data/configs/cameras/<camera_id>.json` (following the `CameraConfig` schema in [ARCHITECTURE.md](ARCHITECTURE.md)) with `source.type` set to `"http_jpeg"` or `"rtsp"`, then start `orchestrator` and `user_interface`.

### 3. Enable Slow-Path Slot Proposal (Optional)

The local DETR-SKU110K weights are already included under `data/models/basic_det/`. To enable the **Propose Slots** button in the browser Slot & ROI Editor, install the optional slow-path dependencies:

```bash
uv sync --extra slowpath
```

## Implementation Status

- **Stage 0 (Complete):** Monorepo bootstrap, `src/shared/` contracts, timing presets, SQLite WAL schema, and AST boundary tests.
- **Stage 1 (Complete):** `src/camera_handler/` ingestion, camera health FSM, SQLite WAL `camera_state`, and atomic live preview writes.
- **Stage 2 (Complete):** `src/stock_system/` pure-ONNX engine, `float16` anchor cache, time-based Stock FSM, worker loop, and slow-path `slot_proposer.py`.
- **Stage 3 (Complete):** `src/orchestrator.py` multi-core `spawn` worker launcher with `maxsize=1` drop-oldest queues and signal shutdown.
- **Stage 4 (Complete):** `src/user_interface/` FastAPI dashboard (`uv run python -m user_interface`) with Live Monitor, Event Feed, and Interactive Slot/ROI Editor.
- **Stage 5 (Complete):** 2-camera, 2-core Virtual Store HTTP simulator (`scripts/virtual_store.py`), scorer (`scripts/score_virtual_store.py`), and E2E test.
