"""Application configuration loaded securely from environment variables."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse, urlunparse

from dotenv import load_dotenv

DEFAULT_HF_SPACE_PAGE_URL = "https://huggingface.co/spaces/tejas2106/LipReader"
DEFAULT_API_BASE_URL = "https://tejas2106-lipreader.hf.space"
DEFAULT_CONNECT_TIMEOUT_SECONDS = 10.0
DEFAULT_REQUEST_TIMEOUT_SECONDS = 300.0
DEFAULT_MAX_VIDEO_SIZE_MB = 25
DEFAULT_MAX_VIDEO_DURATION_SECONDS = 60.0


class ConfigurationError(ValueError):
    """Raised when required environment configuration is invalid."""


def _load_environment() -> None:
    """Load environment variables from local .env files without overriding host env."""
    package_env = Path(__file__).resolve().parent / ".env"
    if package_env.is_file():
        load_dotenv(dotenv_path=package_env, override=False)
    else:
        load_dotenv(override=False)


def normalize_api_base_url(raw_url: str) -> str:
    """
    Normalize the configured inference API URL to a clean base URL.

    Supports direct API origins (e.g., https://tejas2106-lipreader.hf.space),
    trailing endpoint suffixes (/api/predict, /api/health, /predict, /health),
    and Hugging Face Space hub URLs (https://huggingface.co/spaces/<owner>/<space>),
    converting them to the corresponding *.hf.space inference host.
    """
    candidate = (raw_url or "").strip()
    if not candidate:
        candidate = DEFAULT_API_BASE_URL

    if "://" not in candidate:
        candidate = f"https://{candidate}"

    parsed = urlparse(candidate)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ConfigurationError(
            "LIP_READING_API_URL must be a valid http:// or https:// URL."
        )

    if parsed.username or parsed.password:
        raise ConfigurationError(
            "LIP_READING_API_URL must not embed credentials in the URL. "
            "Use API_AUTH_TOKEN in .env instead."
        )

    host = parsed.netloc.strip()
    path = parsed.path.rstrip("/")

    # Convert Hugging Face Space hub page URLs into direct *.hf.space API host URLs.
    if host.lower() in {"huggingface.co", "www.huggingface.co"}:
        match = re.match(r"^/spaces/([^/]+)/([^/]+)(?:/.*)?$", path)
        if not match:
            raise ConfigurationError(
                "Hugging Face Space URL must match "
                "https://huggingface.co/spaces/<owner>/<space>."
            )
        owner, space_name = match.group(1), match.group(2)
        subdomain = f"{owner}-{space_name}".lower().replace("_", "-")
        subdomain = re.sub(r"[^a-z0-9-]", "-", subdomain)
        return f"https://{subdomain}.hf.space"

    for suffix in ("/api/predict", "/api/health", "/predict", "/health", "/post-format"):
        if path.lower().endswith(suffix):
            path = path[: -len(suffix)]
            break

    normalized = urlunparse((parsed.scheme.lower(), host, path.rstrip("/"), "", "", ""))
    return normalized.rstrip("/")


def _parse_positive_float(
    env_name: str,
    default: float,
    minimum: float,
    maximum: float,
) -> float:
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(
            f"Environment variable {env_name} must be a number, got '{raw}'."
        ) from exc
    if not (minimum <= value <= maximum):
        raise ConfigurationError(
            f"Environment variable {env_name} must be between {minimum} and {maximum}."
        )
    return value


def _parse_positive_int(
    env_name: str,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(
            f"Environment variable {env_name} must be an integer, got '{raw}'."
        ) from exc
    if not (minimum <= value <= maximum):
        raise ConfigurationError(
            f"Environment variable {env_name} must be between {minimum} and {maximum}."
        )
    return value


@dataclass(frozen=True)
class AppConfig:
    """Immutable application settings sourced from environment variables."""

    api_base_url: str
    api_space_url: str = DEFAULT_HF_SPACE_PAGE_URL
    api_auth_token: str | None = field(default=None, repr=False)
    connect_timeout_seconds: float = DEFAULT_CONNECT_TIMEOUT_SECONDS
    request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS
    max_video_size_mb: int = DEFAULT_MAX_VIDEO_SIZE_MB
    max_video_duration_seconds: float = DEFAULT_MAX_VIDEO_DURATION_SECONDS

    @property
    def predict_url(self) -> str:
        return f"{self.api_base_url}/api/predict"

    @property
    def health_url(self) -> str:
        return f"{self.api_base_url}/api/health"

    @property
    def root_url(self) -> str:
        return f"{self.api_base_url}/"

    @property
    def max_video_size_bytes(self) -> int:
        return self.max_video_size_mb * 1024 * 1024

    @property
    def has_auth_token(self) -> bool:
        return bool(self.api_auth_token)


def load_config() -> AppConfig:
    """Load and validate application configuration from environment variables."""
    _load_environment()

    raw_api_url = (
        os.getenv("LIP_READING_API_URL")
        or os.getenv("API_BASE_URL")
        or DEFAULT_API_BASE_URL
    )
    api_base_url = normalize_api_base_url(raw_api_url)

    raw_token = os.getenv("API_AUTH_TOKEN") or os.getenv("HF_TOKEN")
    api_auth_token = raw_token.strip() if raw_token and raw_token.strip() else None

    connect_timeout = _parse_positive_float(
        "API_CONNECT_TIMEOUT_SECONDS",
        DEFAULT_CONNECT_TIMEOUT_SECONDS,
        minimum=1.0,
        maximum=60.0,
    )
    request_timeout = _parse_positive_float(
        "API_REQUEST_TIMEOUT_SECONDS",
        DEFAULT_REQUEST_TIMEOUT_SECONDS,
        minimum=5.0,
        maximum=600.0,
    )
    max_size_mb = _parse_positive_int(
        "MAX_VIDEO_SIZE_MB",
        DEFAULT_MAX_VIDEO_SIZE_MB,
        minimum=1,
        maximum=200,
    )
    max_duration_seconds = _parse_positive_float(
        "MAX_VIDEO_DURATION_SECONDS",
        DEFAULT_MAX_VIDEO_DURATION_SECONDS,
        minimum=1.0,
        maximum=600.0,
    )

    return AppConfig(
        api_base_url=api_base_url,
        api_space_url=DEFAULT_HF_SPACE_PAGE_URL,
        api_auth_token=api_auth_token,
        connect_timeout_seconds=connect_timeout,
        request_timeout_seconds=request_timeout,
        max_video_size_mb=max_size_mb,
        max_video_duration_seconds=max_duration_seconds,
    )
