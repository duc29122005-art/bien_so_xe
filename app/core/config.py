"""Validated application and multi-NVR camera configuration."""
from __future__ import annotations

import os
import re
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand_env(value: str) -> str:
    def replace(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        if name in os.environ:
            return os.environ[name]
        if default is not None:
            return default
        raise ValueError(f"Missing environment variable: {name}")
    return _ENV.sub(replace, value)


class CameraConfig(BaseModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    name: str
    nvr_id: str
    rtsp_url: str
    enabled: bool = True
    target_fps: float = Field(default=5, gt=0, le=60)
    roi: tuple[float, float, float, float] | None = None
    detection_confidence: float = Field(default=0.25, ge=0, le=1)
    replay_realtime: bool = False

    @property
    def source_type(self) -> str:
        source = self.rtsp_url.lower()
        if source.startswith(("rtsp://", "rtsps://")):
            return "rtsp"
        if source.startswith("mock://"):
            return "mock"
        if Path(source.split("?", 1)[0]).suffix in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            return "offline_image"
        return "video_file"

    @field_validator("rtsp_url")
    @classmethod
    def source_not_empty(cls, value: str) -> str:
        value = _expand_env(value).strip()
        if not value:
            raise ValueError("source must not be empty")
        return value

    @field_validator("roi")
    @classmethod
    def valid_roi(cls, value: tuple[float, float, float, float] | None):
        if value and (any(v < 0 or v > 1 for v in value) or value[0] >= value[2] or value[1] >= value[3]):
            raise ValueError("roi must be normalized [x1,y1,x2,y2]")
        return value


class CameraFile(BaseModel):
    nvrs: dict[str, list[CameraConfig]]

    @model_validator(mode="after")
    def unique_ids(self):
        ids = [camera.id for cameras in self.nvrs.values() for camera in cameras]
        if len(ids) != len(set(ids)):
            raise ValueError("camera ids must be unique")
        return self

    @property
    def cameras(self) -> list[CameraConfig]:
        return [camera for cameras in self.nvrs.values() for camera in cameras]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ALPR_", env_file=".env", extra="ignore")
    app_name: str = "Multi-RTSP ALPR"
    camera_config: Path = Path("config/cameras.yaml")
    frame_buffer_size: int = Field(default=1, ge=1, le=30)
    open_timeout_ms: int = Field(default=5000, ge=1)
    read_timeout_ms: int = Field(default=5000, ge=1)
    reconnect_initial_seconds: float = Field(default=1, ge=0.05)
    reconnect_max_seconds: float = Field(default=30, ge=0.1)
    reconnect_jitter_fraction: float = Field(default=0.2, ge=0, lt=1)
    shutdown_timeout_seconds: float = Field(default=6, ge=0)
    read_failure_limit: int = Field(default=5, ge=1)
    max_batch_size: int = Field(default=4, ge=1)
    batch_timeout_ms: int = Field(default=30, ge=1)
    scheduler_poll_ms: int = Field(default=2, ge=1, le=30)
    max_frame_age_seconds: float = Field(default=0.7, gt=0)
    detector_model_path: Path = Path("models/license-plate-finetune-v1m.pt")
    detector_device: str = "auto"
    detector_image_size: int = Field(default=960, ge=320)
    detector_confidence: float = Field(default=0.25, ge=0, le=1)
    detector_iou: float = Field(default=0.40, ge=0, le=1)
    detector_max_detections: int = Field(default=100, ge=1)
    detector_geometry_filter: bool = True
    detector_half: bool = False
    notebook_confidence: float = Field(default=0.10, ge=0, le=1)
    notebook_full_image_size: int = Field(default=1600, ge=320)
    notebook_tile_image_size: int = Field(default=1280, ge=320)
    viewer_max_width: int = Field(default=1280, ge=320)
    viewer_fps: float = Field(default=2, gt=0, le=15)
    viewer_jpeg_quality: int = Field(default=80, ge=30, le=95)
    viewer_stale_seconds: float = Field(default=5, gt=0)
    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "INFO"


def load_cameras(path: Path) -> CameraFile:
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    if not path.exists():
        raise FileNotFoundError(f"Camera config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return CameraFile.model_validate(raw)


def load_settings(path: Path = Path("config/settings.yaml")) -> Settings:
    """Load YAML defaults while keeping environment variables authoritative."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    raw = raw or {}
    for key in list(raw):
        if f"ALPR_{key.upper()}" in os.environ:
            raw.pop(key)
    return Settings(**raw)

