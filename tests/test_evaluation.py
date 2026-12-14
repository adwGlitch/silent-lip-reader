"""Unit and UI tests for SilentLipReader WER evaluation and benchmarking."""

from __future__ import annotations

import csv
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from api_client import HealthCheckResult, PredictionResult  # noqa: E402
from evaluation import (  # noqa: E402
    EvaluationRecord,
    build_history_table_rows,
    calculate_wer,
    evaluate_record_with_ground_truth,
    export_history_csv,
    format_confidence_display,
    normalize_words,
    summarize_benchmark_history,
)

EVAL_PAGE_PATH = PROJECT_DIR / "pages" / "1_Evaluation_and_Benchmark.py"


class TestWERCalculation(unittest.TestCase):
    def test_normalize_words(self) -> None:
        self.assertEqual(
            normalize_words("Hello, World! Don't stop."),
            ["hello", "world", "don't", "stop"],
        )
        self.assertEqual(
            normalize_words("Hello, World!", normalize=False),
            ["Hello,", "World!"],
        )
        self.assertEqual(normalize_words("... !!! '' "), [])

    def test_exact_match_wer_zero(self) -> None:
        m = calculate_wer(
            "You get all this stuff on my mind, now!",
            "YOU GET ALL THIS STUFF ON MY MIND NOW",
        )
        self.assertEqual(m.wer, 0.0)
        self.assertEqual(m.word_accuracy, 1.0)
        self.assertEqual(m.substitutions, 0)
        self.assertEqual(m.deletions, 0)
        self.assertEqual(m.insertions, 0)
        self.assertEqual(m.correct_words, 9)
        self.assertEqual(m.reference_word_count, 9)
        self.assertEqual(m.predicted_word_count, 9)
        self.assertTrue(all(step.op == "equal" for step in m.alignment))

    def test_substitutions_deletions_insertions(self) -> None:
        # Reference: "the quick brown fox jumps" (5 words)
        # Predicted: "the fast fox jumps high today"
        # "quick"->sub("fast"), "brown"->del, "high"->ins, "today"->ins => S=1, D=1, I=2, edits=4 => WER=4/5=0.8
        m = calculate_wer(
            "the quick brown fox jumps",
            "the fast fox jumps high today",
        )
        self.assertEqual(m.reference_word_count, 5)
        self.assertEqual(m.predicted_word_count, 6)
        self.assertEqual(m.substitutions, 1)
        self.assertEqual(m.deletions, 1)
        self.assertEqual(m.insertions, 2)
        self.assertEqual(m.correct_words, 3)
        self.assertAlmostEqual(m.wer, 0.8)
        self.assertAlmostEqual(m.word_accuracy, 0.2)

    def test_wer_exceeding_one_clamps_accuracy_to_zero(self) -> None:
        # Reference: "hello" (1 word), Predicted: "a b c" (3 words) -> S=1, I=2 -> WER=3.0
        m = calculate_wer("hello", "a b c")
        self.assertEqual(m.wer, 3.0)
        self.assertEqual(m.word_accuracy, 0.0)
        self.assertEqual(m.substitutions + m.deletions + m.insertions, 3)

    def test_case_sensitive_mode_when_normalize_false(self) -> None:
        m = calculate_wer("Hello World", "hello world", normalize=False)
        self.assertEqual(m.substitutions, 2)
        self.assertEqual(m.wer, 1.0)
        self.assertEqual(m.word_accuracy, 0.0)

    def test_empty_reference_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            calculate_wer("", "hello world")
        with self.assertRaises(ValueError):
            calculate_wer("... !!", "hello world")


class TestEvaluationRecordsAndBenchmark(unittest.TestCase):
    def _make_record(
        self,
        record_id: str,
        name: str,
        predicted: str,
        api_ok: bool = True,
        confidence: float | None = 0.75,
        latency_ms: float | None = 1200.0,
    ) -> EvaluationRecord:
        return EvaluationRecord(
            record_id=record_id,
            timestamp="2026-12-14 15:00:00 UTC",
            video_name=name,
            source_mode="Upload",
            api_ok=api_ok,
            predicted_text=predicted,
            confidence=confidence,
            inference_time_ms=latency_ms,
            frame_count=30,
            status_message="Completed" if api_ok else "HTTP 422",
        )

    def test_evaluate_record_without_ground_truth_does_not_fabricate_wer(self) -> None:
        rec = self._make_record("r1", "clip1.mp4", "hello world")
        evaluated = evaluate_record_with_ground_truth(rec, "   ")
        self.assertIsNone(evaluated.ground_truth_text)
        self.assertIsNone(evaluated.wer_metrics)

    def test_evaluate_record_failed_api_does_not_compute_wer(self) -> None:
        rec = self._make_record("r2", "clip2.mp4", "", api_ok=False)
        evaluated = evaluate_record_with_ground_truth(rec, "hello world")
        self.assertEqual(evaluated.ground_truth_text, "hello world")
        self.assertIsNone(evaluated.wer_metrics)

    def test_benchmark_summary_and_csv_export(self) -> None:
        r1 = evaluate_record_with_ground_truth(
            self._make_record("r1", "a.mp4", "hello world", confidence=0.8, latency_ms=1000.0),
            "hello world",
        )
        r2 = evaluate_record_with_ground_truth(
            self._make_record("r2", "b.mp4", "good morning", confidence=0.6, latency_ms=2000.0),
            "good evening",
        )
        r3 = evaluate_record_with_ground_truth(
            self._make_record("r3", "c.mp4", "unlabeled clip", confidence=None, latency_ms=3000.0),
            None,
        )

        summary = summarize_benchmark_history([r1, r2, r3])
        self.assertEqual(summary.total_runs, 3)
        self.assertEqual(summary.successful_runs, 3)
        self.assertEqual(summary.annotated_runs, 2)
        # r1 WER=0.0, r2 WER=0.5 -> mean=0.25
        self.assertAlmostEqual(summary.mean_wer, 0.25)
        self.assertAlmostEqual(summary.mean_word_accuracy, 0.75)
        self.assertAlmostEqual(summary.mean_inference_time_ms, 2000.0)

        rows = build_history_table_rows([r1, r3])
        self.assertEqual(rows[0]["WER"], "0.0%")
        self.assertEqual(rows[1]["WER"], "—")
        self.assertEqual(rows[1]["Confidence"], "Not provided")

        csv_text = export_history_csv([r1, r3])
        parsed = list(csv.DictReader(io.StringIO(csv_text)))
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["Video Name"], "a.mp4")
        self.assertEqual(parsed[1]["WER"], "—")

    def test_format_confidence_display(self) -> None:
        self.assertEqual(format_confidence_display(None), "Not provided")
        self.assertEqual(format_confidence_display(0.5702), "57.0%")
        self.assertEqual(format_confidence_display("high"), "high")


class TestEvaluationPageUI(unittest.TestCase):
    def test_evaluation_page_renders_and_evaluates_multiple_videos_with_mocked_api(self) -> None:
        mocked_health = HealthCheckResult(
            healthy=True,
            status_code=200,
            endpoint="https://tejas2106-lipreader.hf.space/api/health",
            message="API endpoint is online and pretrained VSR model is loaded.",
            model_loaded=True,
            latency_ms=40.0,
            checked_at="2026-12-14 15:00:00 UTC",
            raw_status="ok",
        )

        # Render empty evaluation page
        with patch("api_client.LipReadingAPIClient.check_health", return_value=mocked_health):
            at = AppTest.from_file(str(EVAL_PAGE_PATH), default_timeout=15)
            at.run()
            self.assertEqual(len(at.exception), 0)
            metrics = {m.label: m.value for m in at.metric}
            self.assertEqual(metrics.get("Evaluated Videos"), "0")
            self.assertEqual(metrics.get("Mean WER"), "N/A")

            # Populate two evaluated videos (one without ground truth, one with ground truth)
            r1 = evaluate_record_with_ground_truth(
                EvaluationRecord(
                    record_id="rec01",
                    timestamp="2026-12-14 15:01:00 UTC",
                    video_name="video_one.mp4",
                    source_mode="Upload",
                    api_ok=True,
                    predicted_text="hello world",
                    confidence=0.90,
                    inference_time_ms=1100.0,
                    frame_count=25,
                    status_message="Completed",
                ),
                None,
            )
            r2 = evaluate_record_with_ground_truth(
                EvaluationRecord(
                    record_id="rec02",
                    timestamp="2026-12-14 15:02:00 UTC",
                    video_name="video_two.mp4",
                    source_mode="Upload",
                    api_ok=True,
                    predicted_text="we need more time",
                    confidence=0.80,
                    inference_time_ms=1500.0,
                    frame_count=38,
                    status_message="Completed",
                ),
                "we need some time",
            )

            at2 = AppTest.from_file(str(EVAL_PAGE_PATH), default_timeout=15)
            at2.session_state["health_result"] = mocked_health
            at2.session_state["evaluation_history"] = [r1, r2]
            at2.session_state["selected_eval_record_id"] = "rec02"
            at2.run()
            self.assertEqual(len(at2.exception), 0)

            metrics2 = {m.label: m.value for m in at2.metric}
            self.assertEqual(metrics2.get("Evaluated Videos"), "2")
            self.assertEqual(metrics2.get("With Ground Truth"), "1")
            self.assertEqual(metrics2.get("Mean WER"), "25.0%")
            self.assertEqual(metrics2.get("WER"), "25.0%")
            self.assertEqual(metrics2.get("Word Accuracy"), "75.0%")
            self.assertEqual(metrics2.get("Substitutions (S)"), "1")
            self.assertEqual(metrics2.get("Deletions (D)"), "0")
            self.assertEqual(metrics2.get("Insertions (I)"), "0")
            self.assertEqual(len(at2.dataframe), 1)

            # Verify mocked prediction execution when local silent sample exists
            if (PROJECT_DIR / "test_videos" / "silent_test.mp4").is_file():
                mocked_pred = PredictionResult(
                    ok=True,
                    text="mocked visual speech",
                    status="Completed",
                    confidence=0.65,
                    frame_count=55,
                    status_code=200,
                    latency_ms=850.0,
                    payload_bytes=119310,
                )
                with patch("api_client.LipReadingAPIClient.predict", return_value=mocked_pred):
                    at3 = AppTest.from_file(str(EVAL_PAGE_PATH), default_timeout=15)
                    at3.session_state["health_result"] = mocked_health
                    at3.run()
                    at3.radio[0].set_value("Local Silent Samples (test_videos)").run()
                    at3.text_area[0].set_value("mocked visual test").run()
                    run_btn = [
                        b for b in at3.button if b.label == "Run Visual-Only Evaluation"
                    ][0]
                    run_btn.click().run()
                    self.assertEqual(len(at3.exception), 0)
                    metrics3 = {m.label: m.value for m in at3.metric}
                    self.assertEqual(metrics3.get("Evaluated Videos"), "1")
                    self.assertEqual(metrics3.get("WER"), "33.3%")


if __name__ == "__main__":
    unittest.main()
