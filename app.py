"""SilentLipReader — Dark-themed Streamlit dashboard for Visual Speech Recognition."""

from __future__ import annotations

import hashlib
import html
import json
import os
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

import cv2
import streamlit as st

from api_client import (
    HealthCheckResult,
    LipReadingAPIClient,
    PredictionResult,
    decode_mouth_gif_bytes,
    sanitize_filename,
)
from config import AppConfig, ConfigurationError, load_config
from evaluation import EvaluationRecord, format_confidence_display, utc_timestamp

TEST_VIDEOS_DIR = Path(__file__).resolve().parent / "test_videos"
SAMPLE_SOURCE_PATH = TEST_VIDEOS_DIR / "speech_source.mp4"
SAMPLE_SILENT_PATH = TEST_VIDEOS_DIR / "silent_test.mp4"


@dataclass(frozen=True)
class VideoMetadata:
    """Technical metadata extracted from an uploaded MP4 via OpenCV."""

    filename: str
    file_size_bytes: int
    file_size_mb: float
    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float
    codec: str
    preview_frame_png: bytes | None = None


@dataclass(frozen=True)
class VideoValidationResult:
    """Validation outcome and extracted metadata for an uploaded MP4 clip."""

    is_valid: bool
    errors: list[str]
    warnings: list[str]
    metadata: VideoMetadata | None = None


def _inject_dark_theme_css() -> None:
    """Apply a modern high-contrast dark dashboard theme across Streamlit components."""
    st.markdown(
        """
        <style>
        :root {
            --slr-bg: #070B14;
            --slr-surface: #0F172A;
            --slr-card: #111A2E;
            --slr-card-alt: #16223B;
            --slr-border: rgba(148, 163, 184, 0.18);
            --slr-text: #F1F5F9;
            --slr-muted: #94A3B8;
            --slr-accent: #38BDF8;
            --slr-accent-2: #6366F1;
            --slr-success: #10B981;
            --slr-warning: #F59E0B;
            --slr-error: #EF4444;
        }

        html, body, .stApp, [data-testid="stAppViewContainer"] {
            background: radial-gradient(circle at top right, #111D38 0%, #070B14 52%, #05080F 100%);
            color: var(--slr-text);
        }

        [data-testid="stHeader"] {
            background: rgba(7, 11, 20, 0.85);
            backdrop-filter: blur(10px);
            border-bottom: 1px solid var(--slr-border);
        }

        [data-testid="stSidebar"] {
            background: #0A101E;
            border-right: 1px solid var(--slr-border);
        }

        [data-testid="stSidebar"] * {
            color: var(--slr-text);
        }

        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 3rem;
            max-width: 1320px;
        }

        h1, h2, h3, h4, p, li, label, span {
            color: var(--slr-text);
        }

        /* File uploader dark styling */
        [data-testid="stFileUploaderDropzone"] {
            background: rgba(15, 23, 42, 0.9);
            border: 1.5px dashed rgba(56, 189, 248, 0.42);
            border-radius: 14px;
            padding: 1.1rem;
        }

        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: var(--slr-accent);
            background: rgba(22, 34, 59, 0.95);
        }

        [data-testid="stFileUploaderDropzone"] small,
        [data-testid="stFileUploaderDropzoneInstructions"] span {
            color: var(--slr-muted) !important;
        }

        /* Buttons */
        [data-testid="stButton"] > button,
        [data-testid="stDownloadButton"] > button {
            border-radius: 10px;
            font-weight: 600;
            border: 1px solid var(--slr-border);
            transition: all 0.18s ease;
        }

        [data-testid="stButton"] > button[kind="primary"] {
            background: linear-gradient(135deg, #0284C7 0%, #4F46E5 100%);
            color: #FFFFFF;
            border: none;
            box-shadow: 0 8px 20px rgba(56, 189, 248, 0.22);
        }

        [data-testid="stButton"] > button[kind="primary"]:hover:not(:disabled) {
            filter: brightness(1.08);
            transform: translateY(-1px);
        }

        [data-testid="stButton"] > button[kind="primary"]:disabled {
            background: #1E293B;
            color: #64748B;
            box-shadow: none;
        }

        [data-testid="stButton"] > button[kind="secondary"],
        [data-testid="stDownloadButton"] > button {
            background: #141E33;
            color: #E2E8F0;
            border: 1px solid rgba(148, 163, 184, 0.28);
        }

        [data-testid="stButton"] > button[kind="secondary"]:hover,
        [data-testid="stDownloadButton"] > button:hover {
            border-color: var(--slr-accent);
            color: #FFFFFF;
        }

        /* Metrics & Expanders & Textareas */
        [data-testid="stMetric"] {
            background: rgba(17, 26, 46, 0.85);
            border: 1px solid var(--slr-border);
            border-radius: 12px;
            padding: 0.75rem 0.9rem;
        }

        [data-testid="stMetricLabel"] p {
            color: var(--slr-muted) !important;
            font-size: 0.78rem !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }

        [data-testid="stMetricValue"] {
            color: #F8FAFC !important;
            font-size: 1.25rem !important;
        }

        [data-testid="stExpander"] {
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid var(--slr-border);
            border-radius: 12px;
        }

        [data-testid="stTextArea"] textarea {
            background: #0B1220 !important;
            color: #F8FAFC !important;
            border: 1px solid rgba(56, 189, 248, 0.35) !important;
            border-radius: 12px !important;
            font-size: 1.05rem !important;
            line-height: 1.6 !important;
        }

        [data-testid="stCode"] pre {
            background: #0B1220 !important;
            border: 1px solid var(--slr-border) !important;
            border-radius: 10px !important;
        }

        code {
            background: rgba(15, 23, 42, 0.95) !important;
            color: #7DD3FC !important;
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 6px;
            padding: 0.1rem 0.35rem;
        }

        [data-testid="stAlert"] {
            background: rgba(15, 23, 42, 0.95) !important;
            border: 1px solid var(--slr-border) !important;
            color: var(--slr-text) !important;
            border-radius: 12px !important;
        }

        [data-testid="stAlert"] p,
        [data-testid="stAlert"] span {
            color: var(--slr-text) !important;
        }

        [data-baseweb="select"] > div {
            background: #0B1220 !important;
            border-color: var(--slr-border) !important;
            color: var(--slr-text) !important;
        }

        /* Custom Dashboard Components */
        .slr-hero {
            background: linear-gradient(135deg, rgba(17, 26, 46, 0.96) 0%, rgba(15, 23, 42, 0.92) 100%);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 18px;
            padding: 1.4rem 1.6rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 18px 40px rgba(2, 6, 23, 0.45);
        }

        .slr-hero-top {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.75rem;
            margin-bottom: 0.6rem;
        }

        .slr-title {
            font-size: 1.85rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 0;
            background: linear-gradient(90deg, #F8FAFC 0%, #7DD3FC 60%, #A5B4FC 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .slr-subtitle {
            color: #CBD5E1;
            font-size: 0.96rem;
            line-height: 1.55;
            margin: 0;
        }

        .slr-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 0.85rem;
        }

        .slr-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            border: 1px solid rgba(148, 163, 184, 0.24);
            background: rgba(15, 23, 42, 0.85);
            color: #CBD5E1;
        }

        .slr-pill--accent {
            border-color: rgba(56, 189, 248, 0.4);
            background: rgba(14, 116, 144, 0.22);
            color: #7DD3FC;
        }

        .slr-pill--ok {
            border-color: rgba(16, 185, 129, 0.45);
            background: rgba(6, 95, 70, 0.28);
            color: #6EE7B7;
        }

        .slr-pill--warn {
            border-color: rgba(245, 158, 11, 0.45);
            background: rgba(146, 64, 14, 0.26);
            color: #FCD34D;
        }

        .slr-pill--err {
            border-color: rgba(239, 68, 68, 0.45);
            background: rgba(127, 29, 29, 0.28);
            color: #FCA5A5;
        }

        .slr-card {
            background: rgba(17, 26, 46, 0.88);
            border: 1px solid var(--slr-border);
            border-radius: 14px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 1rem;
        }

        .slr-card-title {
            font-size: 0.95rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0 0 0.4rem 0;
        }

        .slr-muted {
            color: #94A3B8;
            font-size: 0.86rem;
            line-height: 1.5;
        }

        .slr-disclosure {
            background: rgba(15, 23, 42, 0.9);
            border-left: 3px solid #38BDF8;
            border-top: 1px solid var(--slr-border);
            border-right: 1px solid var(--slr-border);
            border-bottom: 1px solid var(--slr-border);
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-bottom: 1rem;
            font-size: 0.88rem;
            color: #CBD5E1;
            line-height: 1.5;
        }

        .slr-transcript-box {
            background: linear-gradient(180deg, #0A1222 0%, #0D172B 100%);
            border: 1px solid rgba(16, 185, 129, 0.42);
            border-radius: 14px;
            padding: 1.25rem 1.35rem;
            margin: 0.65rem 0 0.9rem 0;
            font-size: 1.2rem;
            font-weight: 600;
            color: #F8FAFC;
            line-height: 1.65;
            letter-spacing: 0.01em;
            word-break: break-word;
        }

        .slr-step-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 0.75rem;
            margin-top: 0.75rem;
        }

        .slr-step {
            background: rgba(15, 23, 42, 0.82);
            border: 1px solid var(--slr-border);
            border-radius: 12px;
            padding: 0.85rem 0.95rem;
        }

        .slr-step-num {
            color: #38BDF8;
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 0.25rem;
        }

        .slr-step-heading {
            font-size: 0.92rem;
            font-weight: 700;
            color: #F8FAFC;
            margin-bottom: 0.25rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _decode_fourcc(fourcc_int: int) -> str:
    if fourcc_int <= 0:
        return "Unknown"
    chars = [chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]
    codec = "".join(c if 32 <= ord(c) <= 126 else "?" for c in chars).strip()
    return codec or "Unknown"


def validate_and_inspect_mp4(
    video_bytes: bytes,
    filename: str,
    config: AppConfig,
) -> VideoValidationResult:
    """
    Validate an uploaded MP4 file and inspect its stream metadata using OpenCV.

    Does not extract audio or run any local ML model.
    """
    errors: list[str] = []
    warnings: list[str] = []
    safe_name = sanitize_filename(filename)

    if Path(filename or "").suffix.lower() != ".mp4":
        errors.append("Only .mp4 video files are supported.")

    file_size_bytes = len(video_bytes)
    if file_size_bytes == 0:
        errors.append("Uploaded file is empty (0 bytes).")
        return VideoValidationResult(is_valid=False, errors=errors, warnings=warnings)

    file_size_mb = file_size_bytes / (1024 * 1024)
    if file_size_bytes > config.max_video_size_bytes:
        errors.append(
            f"File size ({file_size_mb:.2f} MB) exceeds the configured limit of "
            f"{config.max_video_size_mb} MB."
        )

    # ISO Base Media File Format (MP4) containers declare an 'ftyp' box near byte 4.
    if b"ftyp" not in video_bytes[:64]:
        errors.append(
            "File header is missing the MP4 'ftyp' container signature. Ensure the file "
            "is a genuine MP4 video."
        )

    if errors:
        return VideoValidationResult(is_valid=False, errors=errors, warnings=warnings)

    temp_path: str | None = None
    cap: cv2.VideoCapture | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="slr_validate_",
            suffix=".mp4",
            delete=False,
        ) as temp_file:
            temp_file.write(video_bytes)
            temp_path = temp_file.name

        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            errors.append("OpenCV could not open the uploaded MP4 video stream.")
            return VideoValidationResult(is_valid=False, errors=errors, warnings=warnings)

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        codec = _decode_fourcc(int(cap.get(cv2.CAP_PROP_FOURCC) or 0))

        # Verify at least one video frame actually decodes.
        ok_read, first_frame = cap.read()
        if not ok_read or first_frame is None:
            errors.append(
                "No decodable video frames were found in the MP4 file. The file may be "
                "corrupted or audio-only."
            )
            return VideoValidationResult(is_valid=False, errors=errors, warnings=warnings)

        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]

        if width <= 0 or height <= 0:
            errors.append("Video frame dimensions are invalid.")
            return VideoValidationResult(is_valid=False, errors=errors, warnings=warnings)

        # Fallback frame counting if container metadata omitted frame_count.
        if frame_count <= 0:
            counted = 1
            while counted < 3000:
                ret, _ = cap.read()
                if not ret:
                    break
                counted += 1
            frame_count = counted

        duration_seconds = (frame_count / fps) if fps > 0 and frame_count > 0 else 0.0

        # Extract representative preview frame (middle frame when available).
        preview_frame = first_frame
        if frame_count > 2:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count // 2)
            mid_ok, mid_frame = cap.read()
            if mid_ok and mid_frame is not None:
                preview_frame = mid_frame

        preview_png: bytes | None = None
        if preview_frame is not None:
            h, w = preview_frame.shape[:2]
            if w > 640:
                new_h = max(1, int(h * (640 / w)))
                preview_frame = cv2.resize(
                    preview_frame,
                    (640, new_h),
                    interpolation=cv2.INTER_AREA,
                )
            encoded_ok, buffer = cv2.imencode(".png", preview_frame)
            if encoded_ok:
                preview_png = buffer.tobytes()
    finally:
        if cap is not None:
            cap.release()
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass

    if duration_seconds > config.max_video_duration_seconds:
        errors.append(
            f"Video duration ({duration_seconds:.1f}s) exceeds the configured limit of "
            f"{config.max_video_duration_seconds:.0f}s."
        )

    if 0 < duration_seconds < 0.3:
        warnings.append(
            "Clip duration is very short (< 0.3s); visual speech recognition needs "
            "enough lip movement frames to decode words."
        )

    if width < 160 or height < 120:
        warnings.append(
            f"Low video resolution ({width}x{height}). Face and lip detection may struggle "
            "on very small clips."
        )

    if fps <= 0:
        warnings.append("Container FPS metadata was not reported; duration is unknown.")

    metadata = VideoMetadata(
        filename=safe_name,
        file_size_bytes=file_size_bytes,
        file_size_mb=file_size_mb,
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_seconds=duration_seconds,
        codec=codec,
        preview_frame_png=preview_png,
    )

    return VideoValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        metadata=metadata,
    )


def _render_copy_button(text_to_copy: str) -> None:
    """Render an isolated client-side copy button with safe JSON escaping."""
    escaped_js_string = json.dumps(text_to_copy).replace("<", "\\u003c")
    component_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: Inter, system-ui, sans-serif; }}
        body {{ background: transparent; display: flex; align-items: center; }}
        button {{
          width: 100%;
          height: 40px;
          background: #141E33;
          color: #E2E8F0;
          border: 1px solid rgba(148, 163, 184, 0.32);
          border-radius: 10px;
          font-size: 14px;
          font-weight: 600;
          cursor: pointer;
          transition: all 0.18s ease;
        }}
        button:hover {{
          border-color: #38BDF8;
          color: #FFFFFF;
          background: #1B2842;
        }}
        button.copied {{
          border-color: #10B981;
          background: rgba(6, 95, 70, 0.35);
          color: #6EE7B7;
        }}
      </style>
    </head>
    <body>
      <button id="copy-btn" type="button">Copy Transcript</button>
      <script>
        const btn = document.getElementById("copy-btn");
        const transcript = {escaped_js_string};

        async function copyText() {{
          try {{
            if (navigator.clipboard && navigator.clipboard.writeText) {{
              await navigator.clipboard.writeText(transcript);
            }} else {{
              throw new Error("Clipboard API unavailable");
            }}
          }} catch (_err) {{
            const ta = document.createElement("textarea");
            ta.value = transcript;
            ta.style.position = "fixed";
            ta.style.left = "-9999px";
            document.body.appendChild(ta);
            ta.focus();
            ta.select();
            document.execCommand("copy");
            document.body.removeChild(ta);
          }}
          btn.textContent = "Copied to Clipboard";
          btn.classList.add("copied");
          setTimeout(() => {{
            btn.textContent = "Copy Transcript";
            btn.classList.remove("copied");
          }}, 2200);
        }}

        btn.addEventListener("click", copyText);
      </script>
    </body>
    </html>
    """
    if hasattr(st, "iframe"):
        st.iframe(component_html, height=44)
    else:
        import streamlit.components.v1 as components

        components.html(component_html, height=44)


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _render_sidebar(config: AppConfig, client: LipReadingAPIClient) -> None:
    """Render sidebar with API health diagnostics, config summary, and disclosures."""
    with st.sidebar:
        st.markdown("### Inference API Status")

        if st.button("Check API Health", use_container_width=True, key="btn_health_check"):
            with st.spinner("Probing GET /api/health..."):
                st.session_state["health_result"] = client.check_health()

        health: HealthCheckResult | None = st.session_state.get("health_result")
        if health is None:
            st.info("API health has not been checked yet.")
        elif health.healthy:
            model_txt = (
                "Loaded"
                if health.model_loaded is True
                else ("Not Loaded" if health.model_loaded is False else "Unknown")
            )
            extra_parts = [
                f"HTTP {health.status_code or '-'}",
                f"Latency: {health.latency_ms} ms" if health.latency_ms is not None else "Latency: N/A",
            ]
            details_line = f"Model Loaded: {model_txt}"
            if health.device:
                details_line += f" • Device: {health.device}"
            if health.detectors_available is not None:
                details_line += f" • Detectors: {'Available' if health.detectors_available else 'Unavailable'}"

            st.markdown(
                f"""
                <div class="slr-card" style="border-color: rgba(16, 185, 129, 0.45);">
                  <span class="slr-pill slr-pill--ok">Online &amp; Ready</span>
                  <p class="slr-muted" style="margin-top: 0.6rem; margin-bottom: 0.25rem;">
                    {html.escape(health.message)}
                  </p>
                  <p class="slr-muted" style="margin: 0; font-size: 0.78rem;">
                    {html.escape(" • ".join(extra_parts))}<br/>
                    {html.escape(details_line)}<br/>
                    Checked: {html.escape(health.checked_at)}
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            status_label = f"HTTP {health.status_code}" if health.status_code else "Unreachable"
            st.markdown(
                f"""
                <div class="slr-card" style="border-color: rgba(239, 68, 68, 0.45);">
                  <span class="slr-pill slr-pill--err">Unavailable ({html.escape(status_label)})</span>
                  <p class="slr-muted" style="margin-top: 0.6rem; margin-bottom: 0.25rem; color: #FCA5A5;">
                    {html.escape(health.message)}
                  </p>
                  <p class="slr-muted" style="margin: 0; font-size: 0.78rem;">
                    Checked: {html.escape(health.checked_at)}
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("### Active Configuration")
        auth_mode = "Configured (server-side only)" if config.has_auth_token else "Public (no token)"
        st.markdown(
            f"""
            <div class="slr-card">
              <div class="slr-muted">
                <strong>API Base URL:</strong><br/>
                <code>{html.escape(config.api_base_url)}</code><br/><br/>
                <strong>Auth Header:</strong> {html.escape(auth_mode)}<br/>
                <strong>Timeouts:</strong> {config.connect_timeout_seconds:.0f}s connect / {config.request_timeout_seconds:.0f}s read<br/>
                <strong>Upload Limits:</strong> {config.max_video_size_mb} MB &bull; {config.max_video_duration_seconds:.0f}s max
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### Pretrained Model Disclosure")
        st.markdown(
            f"""
            <div class="slr-disclosure">
              <strong>Pretrained Inference Only:</strong><br/>
              SilentLipReader uploads MP4 video via <code>multipart/form-data</code> to an
              external pretrained open-vocabulary Visual Speech Recognition API hosted on
              Hugging Face Spaces
              (<a href="{html.escape(config.api_space_url)}" target="_blank" style="color:#7DD3FC;">tejas2106/LipReader</a>,
              powered by Auto-AVSR LRS3 weights).
              <br/><br/>
              &bull; <strong>No model training</strong> or fine-tuning occurs here.<br/>
              &bull; <strong>No audio fallback</strong> (ASR/STT is never used).<br/>
              &bull; Credentials remain strictly in server-side environment variables.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### Recording Tips")
        st.markdown(
            """
            <div class="slr-card">
              <ul class="slr-muted" style="padding-left: 1.1rem; margin: 0;">
                <li>Upload an <strong>.mp4</strong> clip with spoken English words.</li>
                <li>Keep the speaker front-facing with clear, unoccluded lips.</li>
                <li>Use even lighting and minimal camera shake.</li>
                <li>Shorter clips (2–15s) reduce CPU inference time and timeout risk.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_hero(config: AppConfig, health: HealthCheckResult | None) -> None:
    """Render the top hero banner and explicit pretrained-model disclosure."""
    if health is None:
        health_pill = '<span class="slr-pill slr-pill--warn">API Status: Not Checked</span>'
    elif health.healthy:
        health_pill = '<span class="slr-pill slr-pill--ok">API Status: Online</span>'
    else:
        code_txt = f"HTTP {health.status_code}" if health.status_code else "Offline"
        health_pill = f'<span class="slr-pill slr-pill--err">API Status: {html.escape(code_txt)}</span>'

    st.markdown(
        f"""
        <div class="slr-hero">
          <div class="slr-hero-top">
            <h1 class="slr-title">SilentLipReader</h1>
            {health_pill}
          </div>
          <p class="slr-subtitle">
            Visual Speech Recognition dashboard that transcribes spoken English words from
            silent MP4 video using an external <strong>pretrained</strong> Auto-AVSR lip-reading
            model API. No local ML training is performed, and no audio or speech-to-text fallback is used.
          </p>
          <div class="slr-pill-row">
            <span class="slr-pill slr-pill--accent">Pretrained VSR Model (External API)</span>
            <span class="slr-pill">Zero Model Training</span>
            <span class="slr-pill">Video-Only &bull; No Audio Fallback</span>
            <span class="slr-pill">Endpoint: {html.escape(config.api_base_url)}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_video_column(
    config: AppConfig,
) -> tuple[bytes | None, VideoValidationResult | None, str | None]:
    """Render MP4 uploader or built-in sample selector, OpenCV validation, and preview."""
    st.markdown("### 1. Select & Validate Silent MP4")

    input_mode = st.radio(
        "Input Source",
        options=["Upload MP4 File", "Built-in Silent Sample (test_videos)"],
        horizontal=True,
        key="input_source_mode",
    )

    video_bytes: bytes | None = None
    filename: str | None = None
    file_signature: str | None = None

    if input_mode == "Built-in Silent Sample (test_videos)":
        if not SAMPLE_SILENT_PATH.is_file():
            if st.session_state.get("last_file_signature") is not None:
                st.session_state["last_file_signature"] = None
                st.session_state["prediction_result"] = None
            st.warning(
                "Sample silent clip `test_videos/silent_test.mp4` was not found. "
                "Follow the README instructions to download `test_videos/speech_source.mp4` "
                "and strip audio with FFmpeg into `test_videos/silent_test.mp4`."
            )
            return None, None, None

        if SAMPLE_SOURCE_PATH.is_file():
            with st.expander(
                "Original Research Sample Preview (test_videos/speech_source.mp4 — reference only)",
                expanded=True,
            ):
                st.caption(
                    "Original downloaded LRS3 sample containing audio. Shown for reference "
                    "only—this file is NOT sent to the inference API."
                )
                st.video(SAMPLE_SOURCE_PATH.read_bytes(), format="video/mp4")
        else:
            st.info(
                "Original source file `test_videos/speech_source.mp4` is absent; only the "
                "silent clip preview will be shown."
            )

        video_bytes = SAMPLE_SILENT_PATH.read_bytes()
        filename = SAMPLE_SILENT_PATH.name
        file_hash = hashlib.sha256(video_bytes).hexdigest()[:16]
        file_signature = f"sample:{filename}:{len(video_bytes)}:{file_hash}"
        st.markdown("#### Silent Video Input (`test_videos/silent_test.mp4`)")
        st.caption(
            "Audio stream stripped via FFmpeg (`-an`). Only this silent MP4 is validated "
            "and submitted to the visual-only lip-reading API."
        )
    else:
        uploaded_file = st.file_uploader(
            "Select an MP4 video file",
            type=["mp4"],
            accept_multiple_files=False,
            help=(
                f"MP4 only. Max size: {config.max_video_size_mb} MB. "
                f"Max duration: {config.max_video_duration_seconds:.0f}s."
            ),
        )

        if uploaded_file is None:
            if st.session_state.get("last_file_signature") is not None:
                st.session_state["last_file_signature"] = None
                st.session_state["prediction_result"] = None
            st.markdown(
                """
                <div class="slr-card">
                  <div class="slr-card-title">Awaiting MP4 Input</div>
                  <p class="slr-muted" style="margin: 0;">
                    Upload an <code>.mp4</code> clip showing a front-facing speaker pronouncing
                    English words, or switch to <strong>Built-in Silent Sample (test_videos)</strong>
                    above to test without uploading.
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return None, None, None

        video_bytes = uploaded_file.getvalue()
        filename = uploaded_file.name
        file_hash = hashlib.sha256(video_bytes).hexdigest()[:16]
        file_signature = f"upload:{filename}:{len(video_bytes)}:{file_hash}"

    if st.session_state.get("last_file_signature") != file_signature:
        st.session_state["last_file_signature"] = file_signature
        st.session_state["prediction_result"] = None

    validation = validate_and_inspect_mp4(video_bytes, filename, config)

    if not validation.is_valid:
        for err in validation.errors:
            st.error(err)
        return video_bytes, validation, filename

    for warn in validation.warnings:
        st.warning(warn)

    st.success("MP4 validated via OpenCV stream inspection.")
    st.video(video_bytes, format="video/mp4")

    meta = validation.metadata
    if meta is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Resolution", f"{meta.width}x{meta.height}")
        c2.metric("Duration", f"{meta.duration_seconds:.2f}s" if meta.duration_seconds > 0 else "Unknown")
        c3.metric("File Size", _format_bytes(meta.file_size_bytes))

        c4, c5, c6 = st.columns(3)
        c4.metric("Frame Rate", f"{meta.fps:.2f} fps" if meta.fps > 0 else "Unknown")
        c5.metric("Frames", f"{meta.frame_count}")
        c6.metric("Codec", meta.codec)

        if meta.preview_frame_png is not None:
            with st.expander("OpenCV Sample Frame & Stream Details", expanded=False):
                st.image(
                    meta.preview_frame_png,
                    caption=f"Representative decoded frame ({meta.width}x{meta.height}, codec: {meta.codec})",
                    use_container_width=True,
                )

    return video_bytes, validation, filename


def _render_inference_column(
    config: AppConfig,
    client: LipReadingAPIClient,
    video_bytes: bytes | None,
    validation: VideoValidationResult | None,
    raw_filename: str | None,
) -> None:
    """Render multipart upload submission, status diagnostics, and transcript output."""
    st.markdown("### 2. Visual Speech Recognition & Transcript")

    st.markdown(
        """
        <div class="slr-disclosure">
          <strong>Strict Video-Only Pretrained Pipeline:</strong> Only visual frames inside
          the MP4 payload are analyzed by the remote pretrained VSR model. Audio tracks are
          never used as fallback, and no model training is executed.
        </div>
        """,
        unsafe_allow_html=True,
    )

    ready_to_submit = (
        video_bytes is not None
        and validation is not None
        and validation.is_valid
    )

    run_clicked = st.button(
        "Recognize Spoken English Words",
        type="primary",
        use_container_width=True,
        disabled=not ready_to_submit,
    )

    if run_clicked and ready_to_submit and video_bytes is not None:
        safe_name = sanitize_filename(raw_filename)
        source_mode = (
            "Sample"
            if st.session_state.get("input_source_mode") == "Built-in Silent Sample (test_videos)"
            else "Upload"
        )
        with st.status("Running visual speech recognition...", expanded=True) as status_box:
            st.write(
                f"Uploading validated MP4 ({_format_bytes(len(video_bytes))}, field `video`, "
                f"filename `{safe_name}`) via `multipart/form-data` to `POST /api/predict`..."
            )
            result = client.predict(video_bytes=video_bytes, filename=safe_name)
            st.session_state["prediction_result"] = result

            history: list[EvaluationRecord] = st.session_state.setdefault("evaluation_history", [])
            history.append(
                EvaluationRecord(
                    record_id=uuid.uuid4().hex[:8],
                    timestamp=utc_timestamp(),
                    video_name=safe_name,
                    source_mode=source_mode,
                    api_ok=result.ok,
                    predicted_text=result.text,
                    ground_truth_text=None,
                    confidence=result.confidence,
                    inference_time_ms=result.latency_ms,
                    frame_count=result.frame_count,
                    mouth_gif=result.mouth_gif,
                    status_message=result.status,
                    wer_metrics=None,
                )
            )
            if result.ok:
                status_box.update(label="Inference completed", state="complete")
            else:
                status_box.update(label="Inference did not succeed", state="error")

    result: PredictionResult | None = st.session_state.get("prediction_result")
    if result is None:
        if not ready_to_submit:
            st.markdown(
                """
                <div class="slr-card">
                  <div class="slr-card-title">Ready After Video Validation</div>
                  <p class="slr-muted" style="margin: 0;">
                    Upload a valid MP4 video on the left to enable multipart binary upload and
                    remote VSR inference.
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info(
                "Video is validated and ready. Click **Recognize Spoken English Words** to "
                "upload the MP4 clip to the pretrained API."
            )
        return

    # Display processing telemetry & explicit failure/success state.
    latency_txt = f"{result.latency_ms:.0f} ms" if result.latency_ms is not None else "N/A"
    http_txt = f"HTTP {result.status_code}" if result.status_code is not None else "No HTTP response"

    if not result.ok:
        st.error(result.error_message or "Lip-reading inference failed.")
        st.markdown(
            f"""
            <div class="slr-card" style="border-color: rgba(239, 68, 68, 0.45);">
              <span class="slr-pill slr-pill--err">Inference Failed</span>
              <p class="slr-muted" style="margin-top: 0.6rem; margin-bottom: 0;">
                <strong>API Status:</strong> {html.escape(result.status)}<br/>
                <strong>Response:</strong> {html.escape(http_txt)} &bull;
                <strong>Elapsed:</strong> {html.escape(latency_txt)} &bull;
                <strong>Upload Size:</strong> {html.escape(_format_bytes(result.payload_bytes))}
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Genuine success: result.ok is True and result.text is non-empty.
    words = result.text.split()
    st.markdown(
        f"""
        <div class="slr-card" style="border-color: rgba(16, 185, 129, 0.45);">
          <span class="slr-pill slr-pill--ok">Speech Recognized</span>
          <p class="slr-muted" style="margin-top: 0.6rem; margin-bottom: 0;">
            <strong>API Status:</strong> {html.escape(result.status)}<br/>
            <strong>Response:</strong> {html.escape(http_txt)} &bull;
            <strong>Elapsed:</strong> {html.escape(latency_txt)}
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Recognized English Transcript")
    st.markdown(
        f'<div class="slr-transcript-box">{html.escape(result.text)}</div>',
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Word Count", len(words))
    m2.metric("Confidence", format_confidence_display(result.confidence))
    m3.metric(
        "Processed Frames",
        str(result.frame_count) if result.frame_count is not None else "Not provided",
    )
    m4.metric("Round-Trip Time", latency_txt)

    mouth_gif_bytes = decode_mouth_gif_bytes(result.mouth_gif)
    if mouth_gif_bytes is not None:
        with st.expander("Model Mouth-Crop Visualization", expanded=True):
            st.image(
                mouth_gif_bytes,
                caption="Tracked mouth region processed by the pretrained VSR model",
                width=220,
            )
    else:
        st.caption("Mouth visualization GIF: Not returned by the API.")

    st.text_area(
        "Transcript Text (selectable)",
        value=result.text,
        height=110,
        disabled=False,
        key=f"transcript_display_area_{st.session_state.get('last_file_signature', 'default')}",
    )

    base_stem = Path(sanitize_filename(raw_filename)).stem
    col_copy, col_dl = st.columns(2)
    with col_copy:
        _render_copy_button(result.text)
    with col_dl:
        st.download_button(
            label="Download Transcript (.txt)",
            data=result.text.encode("utf-8"),
            file_name=f"{base_stem}_transcript.txt",
            mime="text/plain",
            use_container_width=True,
        )


def _render_architecture_footer() -> None:
    """Render a bottom summary explaining the pretrained pipeline architecture."""
    st.markdown("---")
    st.markdown(
        """
        <div class="slr-card">
          <div class="slr-card-title">How SilentLipReader Works (Pretrained Inference Architecture)</div>
          <div class="slr-step-grid">
            <div class="slr-step">
              <div class="slr-step-num">Step 1 &bull; Local Validation</div>
              <div class="slr-step-heading">OpenCV MP4 Inspection</div>
              <p class="slr-muted" style="margin: 0;">
                Checks MP4 signature, size, duration, resolution, and frame decodability
                without reading audio or running local ML models.
              </p>
            </div>
            <div class="slr-step">
              <div class="slr-step-num">Step 2 &bull; Upload Transport</div>
              <div class="slr-step-heading">Multipart MP4 Upload</div>
              <p class="slr-muted" style="margin: 0;">
                Streams validated MP4 bytes under the <code>video</code> form field via
                <code>multipart/form-data</code> with a sanitized filename.
              </p>
            </div>
            <div class="slr-step">
              <div class="slr-step-num">Step 3 &bull; External VSR</div>
              <div class="slr-step-heading">Pretrained Lip-Reading API</div>
              <p class="slr-muted" style="margin: 0;">
                Sends <code>POST /api/predict</code> to the Hugging Face Space
                (<code>tejas2106/LipReader</code>). No training or audio fallback occurs.
              </p>
            </div>
            <div class="slr-step">
              <div class="slr-step-num">Step 4 &bull; Output</div>
              <div class="slr-step-heading">Verified Transcript &amp; Crops</div>
              <p class="slr-muted" style="margin: 0;">
                Verifies non-empty recognized <code>text</code> and renders confidence,
                processed frame count, mouth visualization, copy, and <code>.txt</code> download.
              </p>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Application entrypoint."""
    st.set_page_config(
        page_title="SilentLipReader | Visual Speech Recognition",
        page_icon="👄",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_dark_theme_css()

    try:
        config = load_config()
    except ConfigurationError as exc:
        st.title("SilentLipReader")
        st.error(f"Configuration Error: {exc}")
        st.info(
            "Verify your `.env` settings against `.env.example` and restart the Streamlit server."
        )
        return

    client = LipReadingAPIClient(config)

    if "health_result" not in st.session_state:
        st.session_state["health_result"] = client.check_health(read_timeout_seconds=5.0)

    _render_sidebar(config, client)
    _render_hero(config, st.session_state.get("health_result"))

    left_col, right_col = st.columns([1, 1], gap="large")
    with left_col:
        video_bytes, validation, raw_filename = _render_video_column(config)
    with right_col:
        _render_inference_column(config, client, video_bytes, validation, raw_filename)

    _render_architecture_footer()


if __name__ == "__main__":
    main()
