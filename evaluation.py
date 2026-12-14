"""Word Error Rate (WER), alignment diff, and benchmarking history utilities."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class WordAlignmentStep:
    """Single aligned operation between reference and hypothesis word tokens."""

    op: str  # "equal" | "sub" | "del" | "ins"
    reference_word: str | None
    predicted_word: str | None


@dataclass(frozen=True)
class WERMetrics:
    """Word Error Rate breakdown computed strictly from provided reference & prediction."""

    wer: float
    word_accuracy: float
    substitutions: int
    deletions: int
    insertions: int
    correct_words: int
    reference_word_count: int
    predicted_word_count: int
    normalized: bool
    alignment: tuple[WordAlignmentStep, ...]


@dataclass(frozen=True)
class EvaluationRecord:
    """Single video evaluation entry stored in session testing history."""

    record_id: str
    timestamp: str
    video_name: str
    source_mode: str
    api_ok: bool
    predicted_text: str
    ground_truth_text: str | None = None
    confidence: float | str | None = None
    inference_time_ms: float | None = None
    frame_count: int | None = None
    mouth_gif: str | None = None
    status_message: str = ""
    wer_metrics: WERMetrics | None = None


@dataclass(frozen=True)
class BenchmarkSummary:
    """Aggregate statistics across session testing history without fabricated scores."""

    total_runs: int
    successful_runs: int
    annotated_runs: int
    mean_wer: float | None
    mean_word_accuracy: float | None
    mean_inference_time_ms: float | None


def utc_timestamp() -> str:
    """Return a formatted UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def normalize_words(text: str, normalize: bool = True) -> list[str]:
    """
    Tokenize a transcript into words.

    When `normalize=True`, converts text to lowercase, strips punctuation (while
    preserving internal apostrophes in contractions), and collapses whitespace.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return []

    if not normalize:
        return cleaned.split()

    lowered = cleaned.lower()
    # Replace punctuation except word characters, whitespace, and apostrophes with spaces.
    no_punct = re.sub(r"[^\w\s']", " ", lowered)
    tokens: list[str] = []
    for raw_tok in no_punct.split():
        tok = raw_tok.strip("'")
        if tok:
            tokens.append(tok)
    return tokens


def calculate_wer(
    reference_text: str,
    predicted_text: str,
    normalize: bool = True,
) -> WERMetrics:
    """
    Compute Word Error Rate (WER), S/D/I counts, word accuracy, and alignment.

    Raises ValueError if the reference transcript is empty after tokenization so an
    accuracy score is never fabricated when ground truth is absent.
    """
    ref_words = normalize_words(reference_text, normalize=normalize)
    pred_words = normalize_words(predicted_text, normalize=normalize)

    n = len(ref_words)
    m = len(pred_words)
    if n == 0:
        raise ValueError(
            "Ground-truth reference transcript must contain at least one word to calculate WER."
        )

    # DP table storing minimum edit distance; trace back deterministically for S/D/I.
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        r_word = ref_words[i - 1]
        for j in range(1, m + 1):
            p_word = pred_words[j - 1]
            if r_word == p_word:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                sub_cost = dp[i - 1][j - 1] + 1
                del_cost = dp[i - 1][j] + 1
                ins_cost = dp[i][j - 1] + 1
                dp[i][j] = min(sub_cost, del_cost, ins_cost)

    # Backtrace from (n, m) to (0, 0). Tie-break order: equal/sub -> del -> ins.
    alignment_rev: list[WordAlignmentStep] = []
    substitutions = 0
    deletions = 0
    insertions = 0
    correct_words = 0

    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref_words[i - 1] == pred_words[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            alignment_rev.append(
                WordAlignmentStep(
                    op="equal",
                    reference_word=ref_words[i - 1],
                    predicted_word=pred_words[j - 1],
                )
            )
            correct_words += 1
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            alignment_rev.append(
                WordAlignmentStep(
                    op="sub",
                    reference_word=ref_words[i - 1],
                    predicted_word=pred_words[j - 1],
                )
            )
            substitutions += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            alignment_rev.append(
                WordAlignmentStep(
                    op="del",
                    reference_word=ref_words[i - 1],
                    predicted_word=None,
                )
            )
            deletions += 1
            i -= 1
        else:
            alignment_rev.append(
                WordAlignmentStep(
                    op="ins",
                    reference_word=None,
                    predicted_word=pred_words[j - 1],
                )
            )
            insertions += 1
            j -= 1

    alignment_rev.reverse()
    wer = (substitutions + deletions + insertions) / n
    word_accuracy = max(0.0, 1.0 - wer)

    return WERMetrics(
        wer=wer,
        word_accuracy=word_accuracy,
        substitutions=substitutions,
        deletions=deletions,
        insertions=insertions,
        correct_words=correct_words,
        reference_word_count=n,
        predicted_word_count=m,
        normalized=normalize,
        alignment=tuple(alignment_rev),
    )


def evaluate_record_with_ground_truth(
    record: EvaluationRecord,
    ground_truth_text: str | None,
    normalize: bool = True,
) -> EvaluationRecord:
    """
    Return an updated EvaluationRecord annotated with ground truth and WER if provided.

    If `ground_truth_text` is empty/whitespace or the prediction failed (`api_ok=False`),
    ground truth is stored only if non-empty and WER remains None unless both a valid
    reference and a successful predicted transcript exist.
    """
    cleaned_gt = (ground_truth_text or "").strip() or None
    wer_metrics: WERMetrics | None = None

    if cleaned_gt is not None and record.api_ok and record.predicted_text.strip():
        try:
            wer_metrics = calculate_wer(
                reference_text=cleaned_gt,
                predicted_text=record.predicted_text,
                normalize=normalize,
            )
        except ValueError:
            wer_metrics = None

    return EvaluationRecord(
        record_id=record.record_id,
        timestamp=record.timestamp,
        video_name=record.video_name,
        source_mode=record.source_mode,
        api_ok=record.api_ok,
        predicted_text=record.predicted_text,
        ground_truth_text=cleaned_gt,
        confidence=record.confidence,
        inference_time_ms=record.inference_time_ms,
        frame_count=record.frame_count,
        mouth_gif=record.mouth_gif,
        status_message=record.status_message,
        wer_metrics=wer_metrics,
    )


def summarize_benchmark_history(records: list[EvaluationRecord]) -> BenchmarkSummary:
    """Compute aggregate benchmark metrics over real recorded evaluations only."""
    total_runs = len(records)
    successful = [r for r in records if r.api_ok]
    annotated = [r for r in successful if r.wer_metrics is not None]
    latencies = [r.inference_time_ms for r in records if r.inference_time_ms is not None]

    mean_wer = (
        sum(r.wer_metrics.wer for r in annotated if r.wer_metrics is not None) / len(annotated)
        if annotated
        else None
    )
    mean_acc = (
        sum(r.wer_metrics.word_accuracy for r in annotated if r.wer_metrics is not None)
        / len(annotated)
        if annotated
        else None
    )
    mean_latency = sum(latencies) / len(latencies) if latencies else None

    return BenchmarkSummary(
        total_runs=total_runs,
        successful_runs=len(successful),
        annotated_runs=len(annotated),
        mean_wer=mean_wer,
        mean_word_accuracy=mean_acc,
        mean_inference_time_ms=mean_latency,
    )


def format_confidence_display(confidence: float | str | None) -> str:
    """Format confidence score cleanly without inventing missing values."""
    if confidence is None:
        return "Not provided"
    if isinstance(confidence, (int, float)):
        if 0.0 <= confidence <= 1.0:
            return f"{confidence * 100:.1f}%"
        return f"{confidence:.4g}"
    return str(confidence)


def build_history_table_rows(records: list[EvaluationRecord]) -> list[dict[str, Any]]:
    """Build tabular display rows for the Streamlit testing history table."""
    rows: list[dict[str, Any]] = []
    for rec in records:
        metrics = rec.wer_metrics
        rows.append(
            {
                "Timestamp": rec.timestamp,
                "Video Name": rec.video_name,
                "Source": rec.source_mode,
                "Status": "Success" if rec.api_ok else (rec.status_message or "Failed"),
                "Predicted Transcript": rec.predicted_text if rec.api_ok else "—",
                "Ground Truth": rec.ground_truth_text or "—",
                "Confidence": format_confidence_display(rec.confidence),
                "Inference Time": (
                    f"{rec.inference_time_ms / 1000:.2f}s ({rec.inference_time_ms:.0f} ms)"
                    if rec.inference_time_ms is not None
                    else "Not provided"
                ),
                "Frames": str(rec.frame_count) if rec.frame_count is not None else "Not provided",
                "WER": f"{metrics.wer * 100:.1f}%" if metrics is not None else "—",
                "Word Accuracy": (
                    f"{metrics.word_accuracy * 100:.1f}%" if metrics is not None else "—"
                ),
                "S / D / I": (
                    f"{metrics.substitutions} / {metrics.deletions} / {metrics.insertions}"
                    if metrics is not None
                    else "—"
                ),
            }
        )
    return rows


def export_history_csv(records: list[EvaluationRecord]) -> str:
    """Serialize testing history rows to RFC 4180 CSV text."""
    rows = build_history_table_rows(records)
    if not rows:
        return ""
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()
