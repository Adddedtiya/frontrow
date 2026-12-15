---
trigger: always_on
description: Frozen monorepo architecture, license, storage, and cross-platform rules for shelf-quantity.
---

# Shelf-Quantity — Mandatory Project Rules

Read `ARCHITECTURE.md` before implementing or modifying any module. Never rename frozen schema fields, enum values, directory paths, or boundary interfaces without explicit user approval.

## 1. Licensing (Strict)
- **Zero AGPL / GPL / strong copyleft packages.** Never install `ultralytics` or GPL/AGPL dependencies.
- Allowed: MIT, Apache-2.0, BSD-3-Clause, and Meta's non-copyleft DINOv3 weights.
- Reuse already-exported ONNX models in `outputs/` (`dinov3_vits16_fp32.onnx`, `ssdlite320_person_fp32.onnx`, `dfine_nano_640.onnx`) and local caches (`.cache/hf`, `.cache/torch`).

## 2. Monorepo Package Boundaries (Enforce Strictly)
- `src/shared/` — Frozen dataclasses, enums, SQLite schema, `"fast"` / `"quiet"` presets ONLY. Zero ML/CV dependencies.
- `src/camera_handler/` — Imports ONLY `shared` + `opencv`/`httpx`. Never imports `stock_system`, `user_interface`, or `onnxruntime`.
- `src/stock_system/` — Imports ONLY `shared` + `onnxruntime`/`opencv`/`numpy`/`safetensors`/`sqlite3`. **Never imports `camera_handler`, `user_interface`, or `torch`** in the 1 Hz fast path.
- `src/stock_system/slot_proposer.py` — Slow-path `basic_det` CLI subprocess. The **only** module allowed to import `torch`/`transformers`/`sahi`.
- `src/user_interface/` — Imports ONLY `shared` + `sqlite3` + UI/web libs. **Never imports `camera_handler`, `stock_system`, `onnxruntime`, or `opencv`.** Communicates strictly via SQLite WAL (`camera_state`, `slot_state`, `commands`) and files (`configs/`, `refs/`, `snapshots/`, `events/`).
- `src/orchestrator.py` — Thin (~80-line) glue starting `camera_handler` + `W` spawned 1-core `stock_system` workers.

## 3. Storage & Runtime Contracts
- **No embedding blobs in SQLite or JSON.**
  - Durable source of truth: `data/anchors/<cam>/refs/SXX.jpg`
  - Rebuildable cache: `data/anchors/<cam>/cache/SXX.safetensors` (`float16`, `model_sha256` header, auto-rebuild on mismatch)
  - Live metadata only: `data/state/runtime_state.sqlite` (`PRAGMA journal_mode=WAL; synchronous=NORMAL; busy_timeout=5000;`)
- **Timing & Scaling:** Pin `OMP_NUM_THREADS=1` and `intra_op_num_threads=1` (1 shared ONNX session per core). Use `time.monotonic()` for persistence/occlusion/cooldown timers and UTC ISO-8601 (`ts_utc`) for logs. Write `slot_state` on change + batched 15–30 s flush. Stagger HTTP JPEG polls. Enforce per-camera daily snapshot caps + 7-day pruning.
- **Timing presets:** Support only `"fast"` and `"quiet"` (plus per-camera `timing_overrides`).

## 4. Cross-Platform (`uv` on Windows / macOS / Linux)
- Always use `multiprocessing.get_context("spawn")` (never Linux `fork`). Pass only pickleable primitives, paths, and raw JPEG `bytes`; guard entrypoints with `if __name__ == "__main__":`.
- Use `pathlib.Path` everywhere in code; store only **relative POSIX paths** (`"snapshots/cam01/..."`) in JSON/SQLite.
- Never keep persistent `mmap` handles open on `.safetensors` (load into NumPy and close immediately). Wrap `os.replace(tmp, dst)` in a 3-retry loop (`50 ms` backoff) for Windows file-lock safety.
- Include `tzdata` so `zoneinfo.ZoneInfo` works identically on Windows, macOS, and Linux.
- Never import `fcntl` or assume `/proc/`; guard `os.sched_setaffinity` with `hasattr(...)`. Use `SIGINT`/`SIGTERM` + `mp.Event()` for graceful shutdown.
