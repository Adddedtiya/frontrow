"""Thin multi-core orchestrator wiring camera_handler and spawned stock workers.

Uses multiprocessing spawn context and per-camera maxsize=1 drop-oldest queues.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from pathlib import Path
import queue
import signal
import time
from typing import Any

from camera_handler.handler import CameraHandler
from shared.contracts import FramePacket, load_camera_config
from stock_system.worker import run_worker_process


def push_drop_oldest(target_queue: Any, item: Any) -> bool:
    """Push one item into a maxsize=1 queue and drop the stale item if full."""
    dropped = False
    while True:
        try:
            target_queue.put_nowait(item)
            return dropped
        except queue.Full:
            try:
                target_queue.get_nowait()
                dropped = True
            except queue.Empty:
                continue


def shard_camera_paths(config_paths: list[Path], num_workers: int) -> list[list[Path]]:
    """Distribute camera config paths evenly across worker shards."""
    worker_count = max(1, min(int(num_workers), max(1, len(config_paths))))
    shards: list[list[Path]] = [[] for _ in range(worker_count)]
    for idx, cfg_path in enumerate(config_paths):
        shards[idx % worker_count].append(cfg_path)
    return shards


class Orchestrator:
    """Manage CameraHandler and W spawned 1-core StockSystem worker processes."""

    def __init__(
        self,
        data_dir: Path | str,
        num_workers: int = 2,
        models_dir: Path | str | None = None,
        dispatch_interval_s: float = 0.2,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.models_dir = Path(models_dir) if models_dir is not None else self.data_dir / "models"
        self.num_workers = max(1, int(num_workers))
        self.dispatch_interval_s = float(dispatch_interval_s)

        self._ctx = mp.get_context("spawn")
        self._stop_event = self._ctx.Event()
        self._handler: CameraHandler | None = None
        self._workers: list[Any] = []
        self._frame_queues: dict[str, Any] = {}
        self._last_sent_mono: dict[str, float] = {}

    def start(self) -> None:
        """Load camera configs, start CameraHandler, and spawn W stock workers."""
        configs_dir = self.data_dir / "configs" / "cameras"
        config_paths = sorted(configs_dir.glob("*.json")) if configs_dir.is_dir() else []
        if not config_paths:
            raise FileNotFoundError(f"No camera JSON configs found in {configs_dir}.")

        dino_path = self.models_dir / "dinov3_vits16_fp32.onnx"
        ssdlite_path = self.models_dir / "ssdlite320_person_fp32.onnx"
        dfine_candidate = self.models_dir / "dfine_nano_640.onnx"
        dfine_path = str(dfine_candidate) if dfine_candidate.is_file() else None

        self._stop_event.clear()
        self._handler = CameraHandler(data_dir=self.data_dir)
        shards = shard_camera_paths(config_paths, self.num_workers)

        for worker_id, shard_paths in enumerate(shards):
            worker_queues: dict[str, Any] = {}
            for cfg_path in shard_paths:
                cfg = load_camera_config(cfg_path)
                self._handler.add_camera(cfg)
                cam_queue = self._ctx.Queue(maxsize=1)
                self._frame_queues[cfg.camera_id] = cam_queue
                worker_queues[cfg.camera_id] = cam_queue
                self._last_sent_mono[cfg.camera_id] = -1.0

            proc = self._ctx.Process(
                target=run_worker_process,
                name=f"stock-worker-{worker_id}",
                args=(
                    worker_id,
                    str(self.data_dir),
                    str(dino_path),
                    str(ssdlite_path),
                    dfine_path,
                    [str(path) for path in shard_paths],
                    worker_queues,
                    self._stop_event,
                    worker_id,
                ),
            )
            proc.start()
            self._workers.append(proc)

        self._handler.start()

    def dispatch_once(self) -> int:
        """Forward newly arrived FramePackets to worker drop-oldest queues."""
        if self._handler is None:
            return 0
        forwarded = 0
        for cam_id, cam_queue in self._frame_queues.items():
            packet: FramePacket | None = self._handler.get_latest(cam_id)
            if packet is None:
                continue
            if packet.monotonic_ts <= self._last_sent_mono.get(cam_id, -1.0):
                continue
            push_drop_oldest(cam_queue, packet)
            self._last_sent_mono[cam_id] = packet.monotonic_ts
            forwarded += 1
        return forwarded

    def run_forever(self) -> None:
        """Dispatch frames until stop_event is set."""
        while not self._stop_event.is_set():
            self.dispatch_once()
            self._stop_event.wait(timeout=self.dispatch_interval_s)

    def request_stop(self) -> None:
        """Signal the orchestrator and all spawned workers to stop."""
        self._stop_event.set()

    def stop(self, timeout_s: float = 10.0) -> None:
        """Stop CameraHandler and join all spawned workers cleanly."""
        self._stop_event.set()
        if self._handler is not None:
            self._handler.stop()
            self._handler = None

        for proc in self._workers:
            proc.join(timeout=timeout_s)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
        self._workers.clear()

        for cam_queue in self._frame_queues.values():
            try:
                cam_queue.close()
                cam_queue.cancel_join_thread()
            except Exception:
                pass
        self._frame_queues.clear()


def main() -> None:
    """CLI entrypoint for the multi-core Frontrow orchestrator."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    parser = argparse.ArgumentParser(description="Run Frontrow multi-core orchestrator.")
    parser.add_argument("--data-dir", default="data", help="Path to the runtime data directory.")
    parser.add_argument("--models-dir", default=None, help="Path to ONNX model files.")
    parser.add_argument("--workers", type=int, default=2, help="Number of 1-core stock workers.")
    args = parser.parse_args()

    orch = Orchestrator(
        data_dir=args.data_dir,
        num_workers=args.workers,
        models_dir=args.models_dir,
    )

    def _handle_signal(_signum: int, _frame: Any) -> None:
        orch.request_stop()

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    orch.start()
    try:
        orch.run_forever()
    finally:
        orch.stop()


if __name__ == "__main__":
    main()
