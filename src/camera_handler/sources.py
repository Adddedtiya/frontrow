"""Cross-platform frame sources and source registry for camera ingestion.

This module imports only shared, OpenCV, NumPy, and httpx.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit

import cv2
import httpx
import numpy as np

from shared.contracts import SourceConfig


class SourceError(RuntimeError):
    """Base error for camera source failures."""


class SourceOpenError(SourceError):
    """Error raised when a camera source fails to open."""


class SourceReadError(SourceError):
    """Error raised when a camera source fails to read a frame."""


def remove_url_credentials(raw_url: str) -> str:
    """Remove username and password from a URL before logging."""
    if not raw_url or "://" not in raw_url:
        return raw_url
    parts = urlsplit(raw_url)
    if parts.username is None and parts.password is None:
        return raw_url
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port_text = f":{parts.port}" if parts.port is not None else ""
    netloc = f"***@{host}{port_text}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def _normalize_bgr_frame(frame: np.ndarray | None, source_label: str) -> np.ndarray:
    """Check and convert an image to a 3-channel uint8 BGR array."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise SourceReadError(f"Empty frame from {source_label}.")
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.ndim == 3 and frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    elif frame.ndim != 3 or frame.shape[2] != 3:
        raise SourceReadError(f"Unsupported frame shape {frame.shape} from {source_label}.")
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return frame


def create_shared_http_client(max_connections: int = 128) -> httpx.Client:
    """Create a thread-safe HTTP client pool for polling cameras."""
    pool_limit = max(16, min(max_connections, 256))
    limits = httpx.Limits(
        max_connections=pool_limit,
        max_keepalive_connections=min(pool_limit, 64),
    )
    return httpx.Client(limits=limits, follow_redirects=True, trust_env=False)


class FrameSource(ABC):
    """Base interface for all camera frame sources."""

    source_type: str = "custom"
    is_polling: bool = True

    def __init__(self, config: SourceConfig) -> None:
        self.config = config
        self._is_open = False

    @property
    def is_open(self) -> bool:
        """Return True when the source is open."""
        return self._is_open

    @abstractmethod
    def open(self) -> None:
        """Open the camera source."""

    @abstractmethod
    def read(self) -> tuple[np.ndarray, bytes | None]:
        """Read one BGR frame and optional raw JPEG bytes."""

    @abstractmethod
    def close(self) -> None:
        """Release all resources owned by this source."""

    def describe(self) -> dict[str, Any]:
        """Return safe source metadata for status reports."""
        return {
            "type": self.source_type,
            "url": remove_url_credentials(self.config.url),
            "is_polling": self.is_polling,
            "poll_interval_s": float(self.config.poll_interval_s),
            "timeout_s": float(self.config.timeout_s),
        }

    def __enter__(self) -> FrameSource:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class HttpJpegSource(FrameSource):
    """HTTP or HTTPS JPEG snapshot source backed by httpx."""

    source_type = "http_jpeg"
    is_polling = True

    def __init__(
        self,
        config: SourceConfig,
        http_client: httpx.Client | None = None,
    ) -> None:
        super().__init__(config)
        if not config.url:
            raise SourceOpenError("HTTP JPEG source requires a non-empty URL.")
        self._owns_client = http_client is None
        self._client = http_client

    def open(self) -> None:
        """Create an HTTP client if this source owns it."""
        if self._client is None:
            self._client = create_shared_http_client(max_connections=16)
            self._owns_client = True
        self._is_open = True

    def read(self) -> tuple[np.ndarray, bytes | None]:
        """Fetch one JPEG snapshot over HTTP and decode it to BGR."""
        if not self._is_open or self._client is None:
            self.open()
        assert self._client is not None
        safe_url = remove_url_credentials(self.config.url)
        try:
            response = self._client.get(
                self.config.url,
                timeout=self.config.timeout_s,
            )
        except Exception as exc:
            raise SourceReadError(f"HTTP request failed for {safe_url}: {exc}") from exc

        if response.status_code != 200:
            raise SourceReadError(f"HTTP status {response.status_code} from {safe_url}.")
        raw_bytes = response.content
        if not raw_bytes:
            raise SourceReadError(f"Empty HTTP body from {safe_url}.")

        buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
        frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        bgr_frame = _normalize_bgr_frame(frame, safe_url)
        jpeg_bytes = raw_bytes if raw_bytes.startswith(b"\xff\xd8") else None
        return bgr_frame, jpeg_bytes

    def close(self) -> None:
        """Close the HTTP client if this source owns it."""
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None
        self._is_open = False


class VideoFileSource(FrameSource):
    """Local video file replay source for MP4 and similar formats."""

    source_type = "mp4"
    is_polling = True

    def __init__(self, config: SourceConfig, loop: bool = True) -> None:
        super().__init__(config)
        if not config.url:
            raise SourceOpenError("Video file source requires a file path.")
        self._path = Path(config.url).expanduser()
        self._loop = bool(loop)
        self._capture: cv2.VideoCapture | None = None
        self._frame_step: int = 1
        self._has_read_first: bool = False

    def open(self) -> None:
        """Open the local video file and compute the 1 Hz frame step."""
        self.close()
        if not self._path.is_file():
            raise SourceOpenError(f"Video file does not exist: {self._path}.")
        cap = cv2.VideoCapture(str(self._path))
        if not cap.isOpened():
            cap.release()
            raise SourceOpenError(f"Failed to open video file: {self._path}.")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps > 0.0 and self.config.poll_interval_s > 0.0:
            self._frame_step = max(1, int(round(fps * self.config.poll_interval_s)))
        else:
            self._frame_step = 1
        self._capture = cap
        self._has_read_first = False
        self._is_open = True

    def read(self) -> tuple[np.ndarray, bytes | None]:
        """Read the next sampled frame from the video file."""
        if self._capture is None or not self._capture.isOpened():
            self.open()
        assert self._capture is not None
        if self._has_read_first:
            for _ in range(self._frame_step - 1):
                if not self._capture.grab():
                    break
        ok, frame = self._capture.read()
        if not ok and self._loop:
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
            ok, frame = self._capture.read()
        if not ok:
            raise SourceReadError(f"End of video file reached: {self._path}.")
        self._has_read_first = True
        return _normalize_bgr_frame(frame, str(self._path)), None

    def close(self) -> None:
        """Release the video file capture handle."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self._is_open = False


class RtspSource(FrameSource):
    """Continuous RTSP stream source backed by OpenCV VideoCapture."""

    source_type = "rtsp"
    is_polling = False

    def __init__(self, config: SourceConfig) -> None:
        super().__init__(config)
        if not config.url:
            raise SourceOpenError("RTSP source requires a non-empty URL.")
        self._capture: cv2.VideoCapture | None = None

    def open(self) -> None:
        """Open the RTSP stream with minimal internal buffering."""
        self.close()
        cap = cv2.VideoCapture(self.config.url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.config.url)
        if not cap.isOpened():
            cap.release()
            safe_url = remove_url_credentials(self.config.url)
            raise SourceOpenError(f"Failed to open RTSP stream {safe_url}.")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        timeout_ms = int(self.config.timeout_s * 1000.0)
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms)
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms)
        self._capture = cap
        self._is_open = True

    def read(self) -> tuple[np.ndarray, bytes | None]:
        """Read one frame from the RTSP stream."""
        safe_url = remove_url_credentials(self.config.url)
        if self._capture is None or not self._capture.isOpened():
            raise SourceReadError(f"RTSP stream is not open: {safe_url}.")
        ok, frame = self._capture.read()
        if not ok:
            raise SourceReadError(f"Failed to read frame from RTSP stream {safe_url}.")
        return _normalize_bgr_frame(frame, safe_url), None

    def close(self) -> None:
        """Release the OpenCV capture handle."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self._is_open = False


class ImageFileSource(FrameSource):
    """Static local image source for deterministic tests."""

    source_type = "image_file"
    is_polling = True

    def __init__(self, config: SourceConfig) -> None:
        super().__init__(config)
        if not config.url:
            raise SourceOpenError("Image file source requires a file path.")
        self._path = Path(config.url).expanduser()

    def open(self) -> None:
        """Check that the image file exists on disk."""
        if not self._path.is_file():
            raise SourceOpenError(f"Image file does not exist: {self._path}.")
        self._is_open = True

    def read(self) -> tuple[np.ndarray, bytes | None]:
        """Read the image file from disk as a BGR array."""
        frame = cv2.imread(str(self._path), cv2.IMREAD_COLOR)
        return _normalize_bgr_frame(frame, str(self._path)), None

    def close(self) -> None:
        """Mark the image file source as closed."""
        self._is_open = False


SourceFactory = Callable[[SourceConfig, httpx.Client | None], FrameSource]


class SourceRegistry:
    """Registry that maps source type names to FrameSource factories."""

    def __init__(self) -> None:
        self._factories: dict[str, SourceFactory] = {}

    def register(self, source_type: str, factory: SourceFactory) -> None:
        """Register one source factory under a lowercase type name."""
        key = source_type.strip().lower()
        if not key:
            raise ValueError("Source type name must not be empty.")
        self._factories[key] = factory

    def create(
        self,
        config: SourceConfig,
        http_client: httpx.Client | None = None,
    ) -> FrameSource:
        """Create the FrameSource that matches config.type."""
        key = config.type.strip().lower()
        factory = self._factories.get(key)
        if factory is None:
            known = ", ".join(sorted(self._factories.keys()))
            raise ValueError(f"Unsupported source type {config.type!r}. Known types: {known}.")
        return factory(config, http_client)

    def list_types(self) -> list[str]:
        """Return all registered source type names in sorted order."""
        return sorted(self._factories.keys())


def build_default_registry() -> SourceRegistry:
    """Build a SourceRegistry with all standard camera sources."""
    registry = SourceRegistry()
    registry.register("http_jpeg", lambda cfg, client: HttpJpegSource(cfg, http_client=client))
    registry.register("mp4", lambda cfg, _client: VideoFileSource(cfg))
    registry.register("video_file", lambda cfg, _client: VideoFileSource(cfg))
    registry.register("rtsp", lambda cfg, _client: RtspSource(cfg))
    registry.register("image_file", lambda cfg, _client: ImageFileSource(cfg))
    return registry


DEFAULT_SOURCE_REGISTRY = build_default_registry()
