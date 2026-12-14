"""SilentLipReader — Evaluation & Benchmarking Page."""

from __future__ import annotations

import html
import sys
import uuid
from pathlib import Path

import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from api_client import (  # noqa: E402
    HealthCheckResult,
    LipReadingAPIClient,
    decode_mouth_gif_bytes,
    sanitize_filename,
)
from app import (  # noqa: E402
    TEST_VIDEOS_DIR,
    _format_bytes,
    _inject_dark_theme_css,
    validate_and_inspect_mp4,
)
from config import AppConfig, ConfigurationError, load_config  # noqa: E402
from evaluation import (  # noqa: E402
    EvaluationRecord,
    WERMetrics,
    build_history_table_rows,
    evaluate_record_with_ground_truth,
    export_history_csv,
    format_confidence_display,
    summarize_benchmark_history,
    utc_timestamp,
)


def _inject_evaluation_css() -> None:
    """Add styling for side-by-side transcripts and word-level alignment badges."""
    st.markdown(
        """
        <style>
        .slr-compare-card {
            background: #0B1220;
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            min-height: 120px;
        }
        .slr-compare-card--ref {
            border-color: rgba(56, 189, 248, 0.42);
        }
        .slr-compare-card--hyp {
            border-color: rgba(16, 185, 129, 0.45);
        }
        .slr-compare-label {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin-bottom: 0.5rem;
        }
        .slr-compare-body {
            font-size: 1.08rem;
            font-weight: 600;
            color: #F8FAFC;
            line-height: 1.6;
            word-break: break-word;
        }
        .slr-diff-wrap {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            padding: 0.85rem;
            background: #0B1220;
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 12px;
            margin-top: 0.45rem;
        }
        .slr-tok {
            display: inline-block;
            padding: 0.22rem 0.55rem;
            border-radius: 8px;
            font-size: 0.86rem;
            font-weight: 600;
            border: 1px solid transparent;
        }
        .slr-tok--equal {
            background: rgba(6, 95, 70, 0.28);
            border-color: rgba(16, 185, 129, 0.4);
            color: #6EE7B7;
        }
        .slr-tok--sub {
            background: rgba(146, 64, 14, 0.3);
            border-color: rgba(245, 158, 11, 0.48);
            color: #FCD34D;
        }
        .slr-tok--del {
            background: rgba(127, 29, 29, 0.3);
            border-color: rgba(239, 68, 68, 0.48);
            color: #FCA5A5;
            text-decoration: line-through;
        }
        .slr-tok--ins {
            background: rgba(14, 116, 144, 0.3);
            border-color: rgba(56, 189, 248, 0.48);
            color: #7DD3FC;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _list_silent_sample_files() -> list[Path]:
    """Return local MP4 files in test_videos/, excluding raw speech_source.mp4 (contains audio)."""
    if not TEST_VIDEOS_DIR.is_dir():
        return []
    candidates: list[Path] = []
    for path in sorted(TEST_VIDEOS_DIR.iterdir()):
        if path.is_file() and path.suffix.lower() == ".mp4" and path.name != "speech_source.mp4":
            candidates.append(path)
    return candidates


def _render_sidebar(config: AppConfig, client: LipReadingAPIClient) -> None:
    """Render sidebar with live API health check and pretrained evaluation rules."""
    with st.sidebar:
        st.markdown("### Inference API Status")

        if st.button("Check API Health", use_container_width=True, key="eval_btn_health_check"):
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
            st.markdown(
                f"""
                <div class="slr-card" style="border-color: rgba(16, 185, 129, 0.45);">
                  <span class="slr-pill slr-pill--ok">Online &amp; Ready</span>
                  <p class="slr-muted" style="margin-top: 0.6rem; margin-bottom: 0.25rem;">
                    {html.escape(health.message)}
                  </p>
                  <p class="slr-muted" style="margin: 0; font-size: 0.78rem;">
                    HTTP {html.escape(str(health.status_code or "-"))} &bull;
                    Model Loaded: {html.escape(model_txt)}<br/>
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

        st.markdown("### Evaluation Policy")
        st.markdown(
            f"""
            <div class="slr-disclosure">
              <strong>Strict Visual-Only Benchmarking:</strong><br/>
              &bull; Uses the pretrained API at <code>{html.escape(config.api_base_url)}</code>.<br/>
              &bull; Zero training, zero fine-tuning, zero audio fallback.<br/>
              &bull; Ground-truth transcripts are strictly user-supplied.<br/>
              &bull; WER is marked <code>—</code> whenever ground truth is absent.
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_hero(config: AppConfig, health: HealthCheckResult | None) -> None:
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
            <h1 class="slr-title">Evaluation &amp; Benchmarking</h1>
            {health_pill}
          </div>
          <p class="slr-subtitle">
            Evaluate multiple silent MP4 test videos individually against the pretrained
            Visual Speech Recognition API, enter optional ground-truth transcripts, and
            inspect Word Error Rate (WER), substitutions, deletions, insertions, and word accuracy.
          </p>
          <div class="slr-pill-row">
            <span class="slr-pill slr-pill--accent">Pretrained API Only</span>
            <span class="slr-pill">Manual Ground-Truth Comparison</span>
            <span class="slr-pill">No Fabricated Accuracy Scores</span>
            <span class="slr-pill">Endpoint: {html.escape(config.api_base_url)}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_word_alignment_diff(metrics: WERMetrics) -> None:
    """Render color-coded word-level alignment chips for S/D/I inspection."""
    tokens_html: list[str] = []
    for step in metrics.alignment:
        if step.op == "equal":
            tokens_html.append(
                f'<span class="slr-tok slr-tok--equal" title="Match">{html.escape(step.reference_word or "")}</span>'
            )
        elif step.op == "sub":
            tokens_html.append(
                f'<span class="slr-tok slr-tok--sub" title="Substitution">'
                f'{html.escape(step.reference_word or "")} &rarr; {html.escape(step.predicted_word or "")}'
                f"</span>"
            )
        elif step.op == "del":
            tokens_html.append(
                f'<span class="slr-tok slr-tok--del" title="Deletion (missed)">'
                f'&minus;{html.escape(step.reference_word or "")}'
                f"</span>"
            )
        else:
            tokens_html.append(
                f'<span class="slr-tok slr-tok--ins" title="Insertion (extra)">'
                f'+{html.escape(step.predicted_word or "")}'
                f"</span>"
            )

    st.markdown(
        '<div class="slr-diff-wrap">' + "".join(tokens_html) + "</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Legend: Green = Match | Amber = Substitution (ref → pred) | "
        "Red strikethrough = Deletion (omitted reference word) | Blue = Insertion (extra predicted word)"
    )


def _render_active_comparison(
    history: list[EvaluationRecord],
    normalize_for_wer: bool,
) -> None:
    """Display side-by-side transcripts, WER metrics, and allow updating ground truth."""
    st.markdown("### 2. Side-by-Side Comparison & WER Breakdown")

    if not history:
        st.markdown(
            """
            <div class="slr-card">
              <div class="slr-card-title">No Evaluations Recorded Yet</div>
              <p class="slr-muted" style="margin: 0;">
                Select a silent MP4 test video on the left and click
                <strong>Run Visual-Only Evaluation</strong> to inspect the API prediction,
                compare transcripts side by side, and calculate WER metrics.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    selected_id = st.session_state.get("selected_eval_record_id")
    id_to_index = {rec.record_id: idx for idx, rec in enumerate(history)}
    default_idx = id_to_index.get(selected_id, len(history) - 1)

    record_labels = [
        f"#{idx + 1} — {rec.video_name} ({rec.timestamp})"
        for idx, rec in enumerate(history)
    ]
    chosen_idx = st.selectbox(
        "Inspect Evaluated Run",
        options=list(range(len(history))),
        index=default_idx,
        format_func=lambda idx: record_labels[idx],
        key="eval_history_selector",
    )
    active = history[chosen_idx]
    st.session_state["selected_eval_record_id"] = active.record_id

    if not active.api_ok:
        st.error(
            f"Inference failed for `{active.video_name}`: "
            f"{active.status_message or 'No transcript returned.'}"
        )

    # Side-by-side reference and predicted transcript cards.
    col_ref, col_pred = st.columns(2, gap="medium")
    with col_ref:
        ref_html = (
            html.escape(active.ground_truth_text)
            if active.ground_truth_text
            else '<span style="color:#94A3B8; font-weight:400;">Not provided — enter a ground-truth transcript below to calculate WER.</span>'
        )
        st.markdown(
            f"""
            <div class="slr-compare-card slr-compare-card--ref">
              <div class="slr-compare-label">Reference (Ground-Truth) Transcript</div>
              <div class="slr-compare-body">{ref_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_pred:
        pred_html = (
            html.escape(active.predicted_text)
            if active.api_ok and active.predicted_text
            else '<span style="color:#FCA5A5; font-weight:400;">No predicted transcript (inference failed or empty).</span>'
        )
        st.markdown(
            f"""
            <div class="slr-compare-card slr-compare-card--hyp">
              <div class="slr-compare-label">API Predicted Transcript (Visual-Only)</div>
              <div class="slr-compare-body">{pred_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Inference telemetry metrics (never fabricated).
    t1, t2, t3 = st.columns(3)
    t1.metric("Confidence", format_confidence_display(active.confidence))
    t2.metric(
        "Inference Time",
        f"{active.inference_time_ms / 1000:.2f}s" if active.inference_time_ms is not None else "Not provided",
    )
    t3.metric(
        "Processed Frames",
        str(active.frame_count) if active.frame_count is not None else "Not provided",
    )

    mouth_bytes = decode_mouth_gif_bytes(active.mouth_gif)
    if mouth_bytes is not None:
        with st.expander("Model Mouth-Crop Visualization", expanded=False):
            st.image(
                mouth_bytes,
                caption=f"Mouth region tracked for {active.video_name}",
                width=220,
            )

    # Allow adding or updating ground-truth transcript for this already-evaluated run.
    with st.expander("Edit Ground-Truth Transcript for Selected Run", expanded=False):
        updated_gt = st.text_area(
            "Ground-Truth Transcript",
            value=active.ground_truth_text or "",
            placeholder="Type exact spoken English words (leave empty to clear WER).",
            key=f"edit_gt_{active.record_id}",
        )
        if st.button("Recalculate WER", key=f"recalc_gt_{active.record_id}"):
            history[chosen_idx] = evaluate_record_with_ground_truth(
                active,
                updated_gt,
                normalize=normalize_for_wer,
            )
            st.rerun()

    # WER metrics breakdown (only when ground truth and prediction exist).
    if active.wer_metrics is not None:
        m = active.wer_metrics
        st.markdown("#### Word Error Rate (WER) Metrics")
        w1, w2, w3, w4, w5 = st.columns(5)
        w1.metric("WER", f"{m.wer * 100:.1f}%")
        w2.metric("Word Accuracy", f"{m.word_accuracy * 100:.1f}%")
        w3.metric("Substitutions (S)", m.substitutions)
        w4.metric("Deletions (D)", m.deletions)
        w5.metric("Insertions (I)", m.insertions)

        st.caption(
            f"Reference words: {m.reference_word_count} • Predicted words: {m.predicted_word_count} • "
            f"Correct matches: {m.correct_words} • Normalization: "
            f"{'lowercase + punctuation stripped' if m.normalized else 'exact tokens'} • "
            "Word Accuracy = max(0, 1 - WER)"
        )
        _render_word_alignment_diff(m)
    else:
        st.info(
            "WER, substitutions, deletions, insertions, and word accuracy are not calculated "
            "until both a successful prediction and a manual ground-truth transcript are present."
        )


def main() -> None:
    """Render the Evaluation & Benchmarking Streamlit page."""
    st.set_page_config(
        page_title="Evaluation & Benchmark | SilentLipReader",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_dark_theme_css()
    _inject_evaluation_css()

    try:
        config = load_config()
    except ConfigurationError as exc:
        st.title("Evaluation & Benchmarking")
        st.error(f"Configuration Error: {exc}")
        return

    client = LipReadingAPIClient(config)
    if "health_result" not in st.session_state:
        st.session_state["health_result"] = client.check_health(read_timeout_seconds=5.0)

    history: list[EvaluationRecord] = st.session_state.setdefault("evaluation_history", [])

    _render_sidebar(config, client)
    _render_hero(config, st.session_state.get("health_result"))

    # Top aggregate benchmark bar
    summary = summarize_benchmark_history(history)
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Evaluated Videos", summary.total_runs)
    b2.metric("With Ground Truth", summary.annotated_runs)
    b3.metric(
        "Mean WER",
        f"{summary.mean_wer * 100:.1f}%" if summary.mean_wer is not None else "N/A",
    )
    b4.metric(
        "Mean Latency",
        f"{summary.mean_inference_time_ms / 1000:.2f}s"
        if summary.mean_inference_time_ms is not None
        else "N/A",
    )

    st.markdown("")
    left_col, right_col = st.columns([1, 1.15], gap="large")

    with left_col:
        st.markdown("### 1. Select Test Video & Ground Truth")

        source_choice = st.radio(
            "Test Video Source",
            options=["Upload Multiple MP4 Videos", "Local Silent Samples (test_videos)"],
            horizontal=True,
            key="eval_video_source_choice",
        )

        selected_bytes: bytes | None = None
        selected_name: str | None = None
        source_label = "Upload"

        if source_choice == "Upload Multiple MP4 Videos":
            uploaded_files = st.file_uploader(
                "Upload one or more silent MP4 test videos",
                type=["mp4"],
                accept_multiple_files=True,
                key="eval_multi_uploader",
                help=(
                    f"MP4 only. Max {config.max_video_size_mb} MB and "
                    f"{config.max_video_duration_seconds:.0f}s per video."
                ),
            )
            if uploaded_files:
                file_labels = [
                    f"{uf.name} ({_format_bytes(len(uf.getvalue()))})"
                    for uf in uploaded_files
                ]
                chosen_file_idx = st.selectbox(
                    "Choose Individual Video to Evaluate",
                    options=list(range(len(uploaded_files))),
                    format_func=lambda idx: file_labels[idx],
                    key="eval_uploaded_video_picker",
                )
                chosen_file = uploaded_files[chosen_file_idx]
                selected_bytes = chosen_file.getvalue()
                selected_name = chosen_file.name
            else:
                st.info("Upload one or more `.mp4` files to evaluate them individually.")
        else:
            source_label = "Sample"
            silent_files = _list_silent_sample_files()
            if not silent_files:
                st.warning(
                    "No silent MP4 files found in `test_videos/`. Place silent test clips "
                    "(e.g., `test_videos/silent_test.mp4`) in that folder or switch to upload mode."
                )
            else:
                st.caption(
                    "Only silent clips in `test_videos/` are listed (`speech_source.mp4` is "
                    "excluded because it contains audio)."
                )
                chosen_sample_idx = st.selectbox(
                    "Choose Silent Sample Video",
                    options=list(range(len(silent_files))),
                    format_func=lambda idx: f"{silent_files[idx].name} ({_format_bytes(silent_files[idx].stat().st_size)})",
                    key="eval_local_sample_picker",
                )
                sample_path = silent_files[chosen_sample_idx]
                selected_bytes = sample_path.read_bytes()
                selected_name = sample_path.name

        video_valid = False
        if selected_bytes is not None and selected_name is not None:
            validation = validate_and_inspect_mp4(selected_bytes, selected_name, config)
            if not validation.is_valid:
                for err in validation.errors:
                    st.error(err)
            else:
                video_valid = True
                for warn in validation.warnings:
                    st.warning(warn)
                st.video(selected_bytes, format="video/mp4")
                if validation.metadata is not None:
                    m = validation.metadata
                    st.caption(
                        f"Validated via OpenCV: {m.width}x{m.height} • "
                        f"{m.fps:.2f} fps • {m.frame_count} frames • "
                        f"{m.duration_seconds:.2f}s • codec {m.codec}"
                    )

        ground_truth_input = st.text_area(
            "Manual Ground-Truth Transcript (Optional)",
            placeholder=(
                "Enter the exact spoken English transcript if known. Leave blank if unknown—"
                "no reference transcript or WER score will be fabricated."
            ),
            height=95,
            key="eval_manual_ground_truth",
        )
        normalize_for_wer = st.checkbox(
            "Normalize case & punctuation when computing WER (recommended)",
            value=True,
            key="eval_normalize_wer",
        )

        eval_clicked = st.button(
            "Run Visual-Only Evaluation",
            type="primary",
            use_container_width=True,
            disabled=not video_valid,
            key="eval_run_button",
        )

        if eval_clicked and video_valid and selected_bytes is not None and selected_name is not None:
            safe_name = sanitize_filename(selected_name)
            with st.status(f"Evaluating `{safe_name}` via pretrained API...", expanded=True) as status_box:
                st.write(
                    f"Submitting `{safe_name}` ({_format_bytes(len(selected_bytes))}) to "
                    "`POST /api/predict`..."
                )
                pred = client.predict(video_bytes=selected_bytes, filename=safe_name)
                base_record = EvaluationRecord(
                    record_id=uuid.uuid4().hex[:8],
                    timestamp=utc_timestamp(),
                    video_name=safe_name,
                    source_mode=source_label,
                    api_ok=pred.ok,
                    predicted_text=pred.text,
                    ground_truth_text=None,
                    confidence=pred.confidence,
                    inference_time_ms=pred.latency_ms,
                    frame_count=pred.frame_count,
                    mouth_gif=pred.mouth_gif,
                    status_message=pred.error_message or pred.status,
                    wer_metrics=None,
                )
                final_record = evaluate_record_with_ground_truth(
                    base_record,
                    ground_truth_input,
                    normalize=normalize_for_wer,
                )
                history.append(final_record)
                st.session_state["selected_eval_record_id"] = final_record.record_id
                if pred.ok:
                    status_box.update(label="Evaluation complete", state="complete")
                else:
                    status_box.update(label="Inference failed", state="error")
            st.rerun()

    with right_col:
        _render_active_comparison(history, normalize_for_wer)

    st.markdown("---")
    st.markdown("### 3. Testing History & Benchmark Log")

    if not history:
        st.caption("Testing history is empty. Evaluated videos will appear here automatically.")
    else:
        rows = build_history_table_rows(list(reversed(history)))
        st.dataframe(rows, use_container_width=True, hide_index=True)

        c_exp, c_clr = st.columns([1, 1])
        with c_exp:
            st.download_button(
                label="Download Benchmark History (.csv)",
                data=export_history_csv(history).encode("utf-8"),
                file_name="silent_lip_reader_benchmark.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with c_clr:
            if st.button("Clear Testing History", use_container_width=True, key="eval_clear_history"):
                st.session_state["evaluation_history"] = []
                st.session_state.pop("selected_eval_record_id", None)
                st.rerun()


if __name__ == "__main__":
    main()
