"""Automated mocked unit, validation, and UI tests for SilentLipReader."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import requests
from streamlit.testing.v1 import AppTest

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import app as slr_app  # noqa: E402
from api_client import (  # noqa: E402
    HealthCheckResult,
    LipReadingAPIClient,
    PredictionResult,
    decode_mouth_gif_bytes,
    sanitize_filename,
)
from config import (  # noqa: E402
    DEFAULT_API_BASE_URL,
    ConfigurationError,
    load_config,
    normalize_api_base_url,
)

# Valid minimal 1x1 GIF data URL for mocked mouth_gif testing.
SAMPLE_GIF_DATA_URL = (
    "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
)


def _make_synthetic_mp4(
    num_frames: int = 12,
    fps: float = 12.0,
    width: int = 320,
    height: int = 240,
) -> bytes:
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_path = tmp.name
    tmp.close()
    try:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(tmp_path, fourcc, fps, (width, height))
        assert writer.isOpened(), "Failed to open cv2.VideoWriter"
        for idx in range(num_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            cv2.circle(
                frame,
                (width // 2, height // 2),
                20 + (idx % 10),
                (180, 220, 255),
                -1,
            )
            writer.write(frame)
        writer.release()
        return Path(tmp_path).read_bytes()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


class TestConfig(unittest.TestCase):
    def test_defaults_and_normalization(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LIP_READING_API_URL", None)
            os.environ.pop("API_BASE_URL", None)
            os.environ.pop("API_REQUEST_TIMEOUT_SECONDS", None)
            cfg = load_config()
            self.assertEqual(cfg.api_base_url, DEFAULT_API_BASE_URL)
            self.assertEqual(cfg.health_url, "https://tejas2106-lipreader.hf.space/api/health")
            self.assertEqual(cfg.predict_url, "https://tejas2106-lipreader.hf.space/api/predict")
            self.assertEqual(cfg.request_timeout_seconds, 300.0)

        self.assertEqual(
            normalize_api_base_url("https://huggingface.co/spaces/tejas2106/LipReader"),
            "https://tejas2106-lipreader.hf.space",
        )
        self.assertEqual(
            normalize_api_base_url("https://tejas2106-lipreader.hf.space/api/predict"),
            "https://tejas2106-lipreader.hf.space",
        )
        self.assertEqual(
            normalize_api_base_url("https://tejas2106-lipreader.hf.space/api/health/"),
            "https://tejas2106-lipreader.hf.space",
        )

    def test_rejects_embedded_credentials_and_hides_token_in_repr(self) -> None:
        with self.assertRaises(ConfigurationError):
            normalize_api_base_url("https://user:secret@example.com")

        with patch.dict(os.environ, {"API_AUTH_TOKEN": "top-secret-token"}):
            cfg = load_config()
            self.assertTrue(cfg.has_auth_token)
            self.assertNotIn("top-secret-token", repr(cfg))


class TestAPIClientMocked(unittest.TestCase):
    def setUp(self) -> None:
        with patch.dict(os.environ, {"LIP_READING_API_URL": DEFAULT_API_BASE_URL}):
            self.cfg = load_config()
        self.session = MagicMock(spec=requests.Session)
        self.client = LipReadingAPIClient(self.cfg, session=self.session)
        self.sample_bytes = b"\x00\x00\x00\x18ftypmp42sample-bytes"

    def test_health_check_ok_and_model_not_loaded(self) -> None:
        ok_resp = MagicMock()
        ok_resp.status_code = 200
        ok_resp.json.return_value = {"ok": True, "model_loaded": True}
        self.session.get.return_value = ok_resp

        res = self.client.check_health()
        self.assertTrue(res.healthy)
        self.assertTrue(res.model_loaded)
        self.assertEqual(res.status_code, 200)
        self.session.get.assert_called_once()
        self.assertEqual(
            self.session.get.call_args.args[0],
            "https://tejas2106-lipreader.hf.space/api/health",
        )

        # model_loaded=False must NOT report healthy
        not_ready_resp = MagicMock()
        not_ready_resp.status_code = 200
        not_ready_resp.json.return_value = {"ok": True, "model_loaded": False}
        self.session.get.return_value = not_ready_resp

        res_not_ready = self.client.check_health()
        self.assertFalse(res_not_ready.healthy)
        self.assertFalse(res_not_ready.model_loaded)

    def test_health_check_503_and_timeout(self) -> None:
        resp_503 = MagicMock()
        resp_503.status_code = 503
        resp_503.json.return_value = {"detail": "Model weights not available."}
        self.session.get.return_value = resp_503

        res_503 = self.client.check_health()
        self.assertFalse(res_503.healthy)
        self.assertEqual(res_503.status_code, 503)
        self.assertIn("503", res_503.message)

        self.session.get.side_effect = requests.exceptions.Timeout("timed out")
        res_timeout = self.client.check_health()
        self.assertFalse(res_timeout.healthy)
        self.assertIsNone(res_timeout.status_code)
        self.assertIn("timed out", res_timeout.message.lower())

    def test_predict_multipart_success(self) -> None:
        pred_resp = MagicMock()
        pred_resp.status_code = 200
        pred_resp.json.return_value = {
            "text": "hello world",
            "confidence": 0.9134,
            "mouth_gif": SAMPLE_GIF_DATA_URL,
            "frame_count": 48,
        }
        self.session.post.return_value = pred_resp

        res = self.client.predict(self.sample_bytes, "../../dir/my clip!.mp4")
        self.assertTrue(res.ok)
        self.assertEqual(res.text, "hello world")
        self.assertEqual(res.confidence, 0.9134)
        self.assertEqual(res.frame_count, 48)
        self.assertEqual(res.mouth_gif, SAMPLE_GIF_DATA_URL)
        self.assertIsNotNone(decode_mouth_gif_bytes(res.mouth_gif))

        # Verify multipart/form-data files payload and no JSON content-type override
        call_kwargs = self.session.post.call_args.kwargs
        self.assertIn("files", call_kwargs)
        self.assertNotIn("json", call_kwargs)
        field_tuple = call_kwargs["files"]["video"]
        self.assertEqual(field_tuple[0], "my_clip.mp4")
        self.assertEqual(field_tuple[1], self.sample_bytes)
        self.assertEqual(field_tuple[2], "video/mp4")
        self.assertNotIn("Content-Type", call_kwargs["headers"])

    def test_predict_http_400_422_503_and_timeout(self) -> None:
        # HTTP 400
        r400 = MagicMock()
        r400.status_code = 400
        r400.json.return_value = {"detail": "Could not process video: bad stream"}
        self.session.post.return_value = r400
        res400 = self.client.predict(self.sample_bytes, "clip.mp4")
        self.assertFalse(res400.ok)
        self.assertEqual(res400.status_code, 400)
        self.assertIn("Could not process video", res400.error_message or "")

        # HTTP 422 (string detail)
        r422 = MagicMock()
        r422.status_code = 422
        r422.json.return_value = {"detail": "No face/mouth detected."}
        self.session.post.return_value = r422
        res422 = self.client.predict(self.sample_bytes, "clip.mp4")
        self.assertFalse(res422.ok)
        self.assertEqual(res422.status_code, 422)
        self.assertIn("No face/mouth detected", res422.error_message or "")

        # HTTP 422 (FastAPI validation error list)
        r422_list = MagicMock()
        r422_list.status_code = 422
        r422_list.json.return_value = {
            "detail": [{"loc": ["body", "video"], "msg": "Field required", "type": "missing"}]
        }
        self.session.post.return_value = r422_list
        res422_list = self.client.predict(self.sample_bytes, "clip.mp4")
        self.assertFalse(res422_list.ok)
        self.assertIn("Field required", res422_list.error_message or "")

        # HTTP 503
        r503 = MagicMock()
        r503.status_code = 503
        r503.json.side_effect = ValueError("non-json")
        r503.text = "Service Unavailable"
        self.session.post.return_value = r503
        res503 = self.client.predict(self.sample_bytes, "clip.mp4")
        self.assertFalse(res503.ok)
        self.assertEqual(res503.status_code, 503)
        self.assertIn("503", res503.error_message or "")

        # Timeout
        self.session.post.side_effect = requests.exceptions.Timeout("Read timed out")
        res_to = self.client.predict(self.sample_bytes, "clip.mp4")
        self.assertFalse(res_to.ok)
        self.assertIsNone(res_to.status_code)
        self.assertIn("timed out", (res_to.error_message or "").lower())

    def test_predict_rejects_empty_text_and_unsafe_mouth_gif(self) -> None:
        empty_resp = MagicMock()
        empty_resp.status_code = 200
        empty_resp.json.return_value = {
            "text": "   ",
            "confidence": 0.1,
            "mouth_gif": "javascript:alert(1)",
            "frame_count": 10,
        }
        self.session.post.return_value = empty_resp
        res = self.client.predict(self.sample_bytes, "clip.mp4")
        self.assertFalse(res.ok)
        self.assertEqual(res.text, "")
        self.assertIsNone(res.mouth_gif)

    def test_sanitize_filename(self) -> None:
        self.assertEqual(sanitize_filename("../../evil/path/my clip!.mp4"), "my_clip.mp4")
        self.assertEqual(sanitize_filename(""), "sample.mp4")


class TestOpenCVValidation(unittest.TestCase):
    def test_valid_and_invalid_mp4_inputs(self) -> None:
        cfg = load_config()
        mp4_bytes = _make_synthetic_mp4(num_frames=12, fps=12.0, width=320, height=240)
        res = slr_app.validate_and_inspect_mp4(mp4_bytes, "clip.mp4", cfg)
        self.assertTrue(res.is_valid, f"Unexpected errors: {res.errors}")
        self.assertIsNotNone(res.metadata)
        self.assertEqual(res.metadata.width, 320)
        self.assertEqual(res.metadata.height, 240)
        self.assertIsNotNone(res.metadata.preview_frame_png)

        self.assertFalse(slr_app.validate_and_inspect_mp4(b"not-mp4", "fake.mp4", cfg).is_valid)
        self.assertFalse(slr_app.validate_and_inspect_mp4(mp4_bytes, "clip.avi", cfg).is_valid)

        with patch.dict(os.environ, {"MAX_VIDEO_SIZE_MB": "1"}):
            small_cfg = load_config()
            oversized = slr_app.validate_and_inspect_mp4(
                mp4_bytes + (b"\x00" * (1024 * 1024)), "big.mp4", small_cfg
            )
            self.assertFalse(oversized.is_valid)

        with patch.dict(os.environ, {"MAX_VIDEO_DURATION_SECONDS": "1"}):
            dur_cfg = load_config()
            long_mp4 = _make_synthetic_mp4(num_frames=36, fps=12.0)
            self.assertFalse(
                slr_app.validate_and_inspect_mp4(long_mp4, "long.mp4", dur_cfg).is_valid
            )


class TestStreamlitUI(unittest.TestCase):
    def test_ui_mocked_health_and_prediction_states(self) -> None:
        mocked_health = HealthCheckResult(
            healthy=True,
            status_code=200,
            endpoint="https://tejas2106-lipreader.hf.space/api/health",
            message="API endpoint is online and pretrained VSR model is loaded.",
            model_loaded=True,
            latency_ms=35.0,
            checked_at="2026-12-14 14:45:00 UTC",
            raw_status="ok",
        )
        with patch("api_client.LipReadingAPIClient.check_health", return_value=mocked_health):
            at = AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=15)
            at.run()
            self.assertEqual(len(at.exception), 0)

            health_btn = [b for b in at.button if b.label == "Check API Health"][0]
            health_btn.click().run()
            self.assertEqual(len(at.exception), 0)

            # Render success result with confidence, frame_count, and mouth_gif
            at2 = AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=15)
            at2.session_state["health_result"] = mocked_health
            at2.session_state["prediction_result"] = PredictionResult(
                ok=True,
                text="hello world",
                status="Completed",
                confidence=0.875,
                mouth_gif=SAMPLE_GIF_DATA_URL,
                frame_count=42,
                status_code=200,
                latency_ms=1450.0,
                payload_bytes=8192,
            )
            at2.run()
            self.assertEqual(len(at2.exception), 0)
            metrics = {m.label: m.value for m in at2.metric}
            self.assertEqual(metrics.get("Word Count"), "2")
            self.assertEqual(metrics.get("Confidence"), "87.5%")
            self.assertEqual(metrics.get("Processed Frames"), "42")
            self.assertTrue(any(ta.value == "hello world" for ta in at2.text_area))

            # Render failed result -> error shown, transcript area omitted
            at3 = AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=15)
            at3.session_state["health_result"] = mocked_health
            at3.session_state["prediction_result"] = PredictionResult(
                ok=False,
                text="",
                status="HTTP 422",
                error_message="Video validation or lip/face detection failed (HTTP 422).",
                status_code=422,
                latency_ms=190.0,
                payload_bytes=4096,
            )
            at3.run()
            self.assertEqual(len(at3.exception), 0)
            self.assertGreaterEqual(len(at3.error), 1)
            self.assertEqual(len(at3.text_area), 0)

            # Render success result when optional fields are absent -> explicitly Not provided
            at4 = AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=15)
            at4.session_state["health_result"] = mocked_health
            at4.session_state["prediction_result"] = PredictionResult(
                ok=True,
                text="test phrase",
                status="Completed",
                confidence=None,
                mouth_gif=None,
                frame_count=None,
                status_code=200,
                latency_ms=500.0,
                payload_bytes=2048,
            )
            at4.run()
            self.assertEqual(len(at4.exception), 0)
            metrics4 = {m.label: m.value for m in at4.metric}
            self.assertEqual(metrics4.get("Confidence"), "Not provided")
            self.assertEqual(metrics4.get("Processed Frames"), "Not provided")

            # Built-in Silent Sample mode when test_videos files exist
            if (PROJECT_DIR / "test_videos" / "silent_test.mp4").is_file():
                at5 = AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=15)
                at5.session_state["health_result"] = mocked_health
                at5.run()
                radio = at5.radio[0]
                radio.set_value("Built-in Silent Sample (test_videos)").run()
                self.assertEqual(len(at5.exception), 0)
                run_btn = [b for b in at5.button if b.label == "Recognize Spoken English Words"][0]
                self.assertFalse(run_btn.disabled)
                metrics5 = {m.label: m.value for m in at5.metric}
                self.assertEqual(metrics5.get("Resolution"), "224x224")
                self.assertEqual(metrics5.get("Frames"), "55")


if __name__ == "__main__":
    unittest.main()
