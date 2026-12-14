"""HTTP client for the external pretrained Visual Speech Recognition API."""

from __future__ import annotations

import base64
import binascii
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import requests

from config import AppConfig


@dataclass(frozen=True)
class HealthCheckResult:
    """Result returned by probing the external inference API health endpoint."""

    healthy: bool
    status_code: int | None
    endpoint: str
    message: str
    model_loaded: bool | None = None
    device: str | None = None
    detectors_available: bool | None = None
    latency_ms: float | None = None
    checked_at: str = ""
    raw_status: str | None = None


@dataclass(frozen=True)
class PredictionResult:
    """Result returned by submitting an MP4 binary upload to POST /api/predict."""

    ok: bool
    text: str
    status: str
    confidence: float | str | None = None
    mouth_gif: str | None = None
    frame_count: int | None = None
    error_message: str | None = None
    status_code: int | None = None
    latency_ms: float | None = None
    payload_bytes: int = 0


def sanitize_filename(filename: str | None) -> str:
    """Normalize an uploaded filename to a safe .mp4 basename."""
    raw_name = os.path.basename((filename or "").strip())
    stem, _ext = os.path.splitext(raw_name)
    safe_stem = re.sub(r"[^A-Za-z0-9._-]", "_", stem).strip("._-")
    if not safe_stem:
        safe_stem = "sample"
    return f"{safe_stem[:80]}.mp4"


def encode_video_to_base64(video_bytes: bytes) -> str:
    """Encode raw MP4 video bytes into an ASCII Base64 string."""
    if not video_bytes:
        raise ValueError("Cannot Base64-encode an empty video payload.")
    return base64.b64encode(video_bytes).decode("ascii")


def decode_mouth_gif_bytes(mouth_gif: str | None) -> bytes | None:
    """Decode a validated GIF/PNG data URL or raw GIF Base64 into raw image bytes."""
    if not mouth_gif or not isinstance(mouth_gif, str):
        return None
    raw = mouth_gif.strip()
    match = re.match(
        r"^data:image/(?:gif|png|jpeg|webp);base64,([A-Za-z0-9+/=\s]+)$",
        raw,
        flags=re.IGNORECASE,
    )
    if match:
        try:
            decoded = base64.b64decode(match.group(1), validate=True)
            return decoded or None
        except (binascii.Error, ValueError):
            return None

    # Allow raw Base64 only if it decodes directly to a GIF or PNG magic header.
    try:
        decoded = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError):
        return None
    if decoded.startswith((b"GIF87a", b"GIF89a", b"\x89PNG\r\n\x1a\n")):
        return decoded
    return None


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _extract_error_detail(response: requests.Response) -> str:
    """Extract a safe, concise error detail message from an HTTP response."""
    try:
        data = response.json()
    except ValueError:
        text = (response.text or "").strip()
        if not text:
            return ""
        if "<html" in text.lower() or "<!doctype html" in text.lower():
            return "Upstream server returned an HTML error page."
        return text[:300]

    if isinstance(data, dict):
        for key in ("detail", "status", "error", "message"):
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()[:300]
            if key == "detail" and isinstance(value, list) and value:
                parts: list[str] = []
                for item in value[:3]:
                    if isinstance(item, dict) and item.get("msg"):
                        loc = ".".join(str(x) for x in (item.get("loc") or []))
                        msg = str(item["msg"]).strip()
                        parts.append(f"{loc}: {msg}" if loc else msg)
                    elif isinstance(item, str) and item.strip():
                        parts.append(item.strip())
                if parts:
                    return "; ".join(parts)[:300]
    return ""


def _http_status_guidance(status_code: int, detail: str) -> str:
    """Map HTTP status codes to clear user-facing diagnostics."""
    suffix = f" Details: {detail}" if detail else ""
    if status_code == 503:
        return (
            "Inference service unavailable (HTTP 503). The Hugging Face Space may be "
            "sleeping, building, starting up, missing model weights, or experiencing a runtime error."
            f"{suffix}"
        )
    if status_code in {502, 504}:
        return (
            f"Upstream gateway error (HTTP {status_code}). The inference backend did not "
            f"respond in time.{suffix}"
        )
    if status_code == 500:
        return f"Internal server error (HTTP 500) on the inference backend.{suffix}"
    if status_code in {401, 403}:
        return (
            f"Authentication or access denied (HTTP {status_code}). Check server-side "
            "API_AUTH_TOKEN configuration if this Space requires authorization."
        )
    if status_code == 413:
        return (
            "Uploaded video was rejected as too large (HTTP 413). Try a shorter or "
            "smaller MP4 clip."
        )
    if status_code == 422:
        return (
            "Video validation or lip/face detection failed (HTTP 422)."
            f"{suffix}"
        )
    if status_code == 400:
        return (
            "Video processing failed on the inference API (HTTP 400)."
            f"{suffix}"
        )
    return f"Unexpected HTTP status {status_code} from inference endpoint.{suffix}"


def _parse_confidence(raw_value: Any) -> float | str | None:
    if raw_value is None or isinstance(raw_value, bool):
        return None
    if isinstance(raw_value, (int, float)):
        return float(raw_value)
    if isinstance(raw_value, str):
        stripped = raw_value.strip()
        if not stripped:
            return None
        try:
            return float(stripped)
        except ValueError:
            return stripped[:64]
    return None


def _parse_frame_count(raw_value: Any) -> int | None:
    if raw_value is None or isinstance(raw_value, bool):
        return None
    if isinstance(raw_value, int):
        return raw_value if raw_value >= 0 else None
    if isinstance(raw_value, float):
        return int(raw_value) if raw_value >= 0 else None
    if isinstance(raw_value, str):
        stripped = raw_value.strip()
        if stripped.isdigit():
            return int(stripped)
    return None


class LipReadingAPIClient:
    """Client for communicating securely with the external Lip Reading API."""

    def __init__(self, config: AppConfig, session: requests.Session | None = None) -> None:
        self._config = config
        self._session = session or requests.Session()

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "User-Agent": "SilentLipReader/1.0",
        }
        # Authorization stays strictly in server-side outbound HTTP requests.
        if self._config.api_auth_token:
            headers["Authorization"] = f"Bearer {self._config.api_auth_token}"
        return headers

    def check_health(self, read_timeout_seconds: float | None = None) -> HealthCheckResult:
        """Probe GET /api/health to verify endpoint availability and model readiness."""
        connect_timeout = min(self._config.connect_timeout_seconds, 8.0)
        read_timeout = read_timeout_seconds or min(self._config.request_timeout_seconds, 10.0)
        timeout = (connect_timeout, read_timeout)
        checked_at = _utc_timestamp()
        url = self._config.health_url

        started = time.perf_counter()
        try:
            response = self._session.get(
                url,
                headers=self._build_headers(),
                timeout=timeout,
            )
        except requests.exceptions.Timeout:
            return HealthCheckResult(
                healthy=False,
                status_code=None,
                endpoint=url,
                message=(
                    f"Health check timed out after {read_timeout:.0f}s while waiting for "
                    f"{url}."
                ),
                checked_at=checked_at,
            )
        except requests.exceptions.SSLError:
            return HealthCheckResult(
                healthy=False,
                status_code=None,
                endpoint=url,
                message=(
                    "TLS/SSL certificate verification failed when connecting to the "
                    "inference endpoint."
                ),
                checked_at=checked_at,
            )
        except requests.exceptions.ConnectionError:
            return HealthCheckResult(
                healthy=False,
                status_code=None,
                endpoint=url,
                message=f"Could not establish a network connection to {url}.",
                checked_at=checked_at,
            )
        except requests.exceptions.RequestException as exc:
            return HealthCheckResult(
                healthy=False,
                status_code=None,
                endpoint=url,
                message=f"HTTP health check failed: {type(exc).__name__}.",
                checked_at=checked_at,
            )

        latency_ms = round((time.perf_counter() - started) * 1000.0, 1)

        if not (200 <= response.status_code < 300):
            detail = _extract_error_detail(response)
            return HealthCheckResult(
                healthy=False,
                status_code=response.status_code,
                endpoint=url,
                message=_http_status_guidance(response.status_code, detail),
                latency_ms=latency_ms,
                checked_at=checked_at,
            )

        try:
            payload = response.json()
        except ValueError:
            return HealthCheckResult(
                healthy=False,
                status_code=response.status_code,
                endpoint=url,
                message="Endpoint returned HTTP 200 but the body was not valid JSON.",
                latency_ms=latency_ms,
                checked_at=checked_at,
            )

        if not isinstance(payload, dict):
            return HealthCheckResult(
                healthy=False,
                status_code=response.status_code,
                endpoint=url,
                message="Endpoint returned unexpected non-object JSON payload.",
                latency_ms=latency_ms,
                checked_at=checked_at,
            )

        model_loaded = (
            payload.get("model_loaded")
            if isinstance(payload.get("model_loaded"), bool)
            else None
        )
        raw_status_val = payload.get("status")
        raw_status = str(raw_status_val).strip().lower() if raw_status_val is not None else ""

        if "ok" in payload:
            ok_flag = payload.get("ok") is True
            is_healthy = ok_flag and (model_loaded is not False)
            raw_status = raw_status or ("ok" if ok_flag else "error")
        elif raw_status:
            is_healthy = raw_status in {"ok", "ready", "healthy"} and (model_loaded is not False)
        else:
            is_healthy = False

        if is_healthy:
            message = "API endpoint is online and pretrained VSR model is loaded."
            if model_loaded is None:
                message = "API endpoint is online and ready for inference."
        elif model_loaded is False:
            message = "API endpoint is reachable, but model weights are not loaded (model_loaded=false)."
        else:
            message = f"API responded, but reported unhealthy status '{raw_status or 'unknown'}'."

        device = payload.get("device")
        detectors = payload.get("detectors_available")

        return HealthCheckResult(
            healthy=is_healthy,
            status_code=response.status_code,
            endpoint=url,
            message=message,
            model_loaded=model_loaded,
            device=str(device).upper() if device is not None else None,
            detectors_available=(
                bool(detectors) if isinstance(detectors, bool) else None
            ),
            latency_ms=latency_ms,
            checked_at=checked_at,
            raw_status=raw_status or None,
        )

    def predict(self, video_bytes: bytes, filename: str = "sample.mp4") -> PredictionResult:
        """Upload MP4 binary bytes via multipart/form-data to POST /api/predict."""
        if not video_bytes:
            return PredictionResult(
                ok=False,
                text="",
                status="Validation failed",
                error_message="Cannot submit an empty video file.",
            )

        safe_filename = sanitize_filename(filename)
        payload_bytes = len(video_bytes)
        timeout = (
            self._config.connect_timeout_seconds,
            self._config.request_timeout_seconds,
        )

        started = time.perf_counter()
        try:
            response = self._session.post(
                self._config.predict_url,
                files={"video": (safe_filename, video_bytes, "video/mp4")},
                headers=self._build_headers(),
                timeout=timeout,
            )
        except requests.exceptions.Timeout:
            return PredictionResult(
                ok=False,
                text="",
                status="Request timed out",
                error_message=(
                    f"Inference request timed out after {self._config.request_timeout_seconds:.0f}s. "
                    "Try a shorter clip or check API availability."
                ),
                payload_bytes=payload_bytes,
            )
        except requests.exceptions.SSLError:
            return PredictionResult(
                ok=False,
                text="",
                status="TLS verification failed",
                error_message=(
                    "TLS/SSL certificate verification failed while calling POST /api/predict."
                ),
                payload_bytes=payload_bytes,
            )
        except requests.exceptions.ConnectionError:
            return PredictionResult(
                ok=False,
                text="",
                status="Endpoint unreachable",
                error_message=(
                    f"Failed to connect to {self._config.predict_url}. Verify network "
                    "connectivity and LIP_READING_API_URL."
                ),
                payload_bytes=payload_bytes,
            )
        except requests.exceptions.RequestException as exc:
            return PredictionResult(
                ok=False,
                text="",
                status="Request error",
                error_message=f"Inference request failed: {type(exc).__name__}.",
                payload_bytes=payload_bytes,
            )

        latency_ms = round((time.perf_counter() - started) * 1000.0, 1)

        if not (200 <= response.status_code < 300):
            detail = _extract_error_detail(response)
            return PredictionResult(
                ok=False,
                text="",
                status=f"HTTP {response.status_code}",
                error_message=_http_status_guidance(response.status_code, detail),
                status_code=response.status_code,
                latency_ms=latency_ms,
                payload_bytes=payload_bytes,
            )

        try:
            data = response.json()
        except ValueError:
            return PredictionResult(
                ok=False,
                text="",
                status="Invalid API response",
                error_message="API returned HTTP 200, but the response was not valid JSON.",
                status_code=response.status_code,
                latency_ms=latency_ms,
                payload_bytes=payload_bytes,
            )

        if not isinstance(data, dict):
            return PredictionResult(
                ok=False,
                text="",
                status="Invalid API response",
                error_message="Expected a JSON object containing prediction results.",
                status_code=response.status_code,
                latency_ms=latency_ms,
                payload_bytes=payload_bytes,
            )

        if "text" not in data:
            return PredictionResult(
                ok=False,
                text="",
                status="Unexpected response schema",
                error_message="API JSON response is missing required field 'text'.",
                status_code=response.status_code,
                latency_ms=latency_ms,
                payload_bytes=payload_bytes,
            )

        recognized_text = str(data.get("text") or "").strip()
        confidence = _parse_confidence(data.get("confidence"))
        frame_count = _parse_frame_count(data.get("frame_count"))
        raw_mouth_gif = data.get("mouth_gif")
        mouth_gif = (
            raw_mouth_gif.strip()
            if isinstance(raw_mouth_gif, str) and decode_mouth_gif_bytes(raw_mouth_gif) is not None
            else None
        )

        # Never treat an empty transcript or explicit ok=false as success.
        if data.get("ok") is False or not recognized_text:
            return PredictionResult(
                ok=False,
                text="",
                status="No speech recognized",
                confidence=confidence,
                mouth_gif=mouth_gif,
                frame_count=frame_count,
                error_message=(
                    "Inference completed without recognizable spoken English words."
                ),
                status_code=response.status_code,
                latency_ms=latency_ms,
                payload_bytes=payload_bytes,
            )

        return PredictionResult(
            ok=True,
            text=recognized_text,
            status="Completed",
            confidence=confidence,
            mouth_gif=mouth_gif,
            frame_count=frame_count,
            error_message=None,
            status_code=response.status_code,
            latency_ms=latency_ms,
            payload_bytes=payload_bytes,
        )
