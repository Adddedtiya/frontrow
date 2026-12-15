"""Camera ingestion, health monitoring, and live preview subsystem."""

from camera_handler.handler import CameraHandler, write_bytes_atomic
from camera_handler.health import (
    CameraDriftGuard,
    CameraHealthFSM,
    CameraHealthMonitor,
    DriftResult,
    HealthEvaluation,
    HealthPolicy,
    compute_frame_fingerprint,
    is_within_schedule,
)
from camera_handler.sources import (
    DEFAULT_SOURCE_REGISTRY,
    FrameSource,
    HttpJpegSource,
    ImageFileSource,
    RtspSource,
    SourceError,
    SourceOpenError,
    SourceReadError,
    SourceRegistry,
    VideoFileSource,
    build_default_registry,
    create_shared_http_client,
    remove_url_credentials,
)

__all__ = [
    "CameraDriftGuard",
    "CameraHandler",
    "CameraHealthFSM",
    "CameraHealthMonitor",
    "DEFAULT_SOURCE_REGISTRY",
    "DriftResult",
    "FrameSource",
    "HealthEvaluation",
    "HealthPolicy",
    "HttpJpegSource",
    "ImageFileSource",
    "RtspSource",
    "SourceError",
    "SourceOpenError",
    "SourceReadError",
    "SourceRegistry",
    "VideoFileSource",
    "build_default_registry",
    "compute_frame_fingerprint",
    "create_shared_http_client",
    "is_within_schedule",
    "remove_url_credentials",
    "write_bytes_atomic",
]
