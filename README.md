# SilentLipReader

**Visual Speech Recognition from Silent Videos Using Pretrained AI Models**

---

## 1. Project Overview

**SilentLipReader** is a Python and Streamlit web application that recognizes spoken English words by analyzing visible lip movements in silent MP4 videos.

Instead of training a custom machine learning model or relying on audio speech recognition (ASR/STT), SilentLipReader validates video clips locally with OpenCV and submits strictly silent MP4 streams to an existing **pretrained visual speech recognition (VSR) inference API** (`tejas2106/LipReader` on Hugging Face Spaces, powered by open-vocabulary Auto-AVSR). No model training or fine-tuning is performed by this project, and audio is never used as a fallback.

---

## 2. Features

- **Silent MP4 Video Upload & Sample Mode:** Upload custom `.mp4` clips or evaluate local silent clips prepared in `test_videos/`.
- **Video Validation with OpenCV:** Checks `.mp4` container signatures (`ftyp`), file size and duration limits, stream decodability, resolution, FPS, frame count, codec, and extracts a preview frame.
- **Audio Removal via FFmpeg (Sample Preparation):** Documents and verifies audio-stream stripping (`-an`) using FFmpeg and FFprobe when preparing silent test samples from audio-bearing source clips.
- **Pretrained Visual Speech Recognition API Integration:** Connects to `GET /api/health` and `POST /api/predict` (`multipart/form-data` binary upload under field `video`) with configurable URL, optional server-side auth token, and timeout/error handling (`400`, `422`, `503`, timeouts).
- **Transcript Generation:** Displays recognized English text only when valid non-empty output is returned by the API.
- **Optional Response Telemetry:** Displays model **confidence** when supplied, **processed frame count** when supplied, inference latency, and **mouth-crop visualization GIF** when returned and validated.
- **Transcript Copy & Download:** One-click clipboard copy button and `.txt` transcript export.
- **Evaluation & Benchmarking Dashboard:** Dedicated Streamlit multipage interface (`Evaluation and Benchmark`) with:
  - Manual ground-truth transcript entry (optional; never fabricated).
  - Word Error Rate (**WER**), **substitutions**, **deletions**, **insertions**, and **word accuracy** calculation.
  - Side-by-side reference vs. predicted transcript cards.
  - Word-level token alignment diff visualization.
  - Session testing history table with video name, predicted transcript, confidence, inference time, and WER when ground truth is provided.
  - **CSV export** of benchmark history.
  - **Multiple-video evaluation** (multi-file upload queue or local sample selector evaluated individually).

---

## 3. System Architecture

```mermaid
flowchart TD
    A[Input Video MP4] --> B[Video Validation via OpenCV]
    B --> C[Silent Video Preparation - FFmpeg removes audio for samples]
    C --> D[Pretrained Visual Speech Recognition API - POST /api/predict]
    D --> E[Predicted Transcript & Optional Telemetry]
    E --> F[Evaluation Module - Optional Manual Ground Truth]
    F --> G[WER, S/D/I, Word Accuracy & Benchmark History CSV]
```

> **Audio Policy:** FFmpeg is used solely offline to strip audio tracks (`-an`) when preparing silent test clips such as `test_videos/silent_test.mp4`. SilentLipReader never extracts audio, runs Whisper, or falls back to audio speech-to-text during inference.

---

## 4. Technology Stack

- **Language:** Python 3.11+
- **Web Dashboard & Multipage UI:** Streamlit (`>=1.40.0`)
- **Video Inspection & Frame Decoding:** OpenCV (`opencv-python-headless>=4.9.0`)
- **HTTP Client & Multipart Uploads:** Requests (`>=2.31.0`)
- **Environment Configuration:** `python-dotenv` (`>=1.0.1`)
- **Media Preparation & Stream Verification:** FFmpeg and FFprobe (external CLI utilities for silent sample preparation)
- **Pretrained VSR Backend:** External Hugging Face Spaces API (`https://tejas2106-lipreader.hf.space`) running pretrained Auto-AVSR (`LRS3_V_WER19.1` + English subword RNN-LM)
- **Automated Testing:** Python `unittest`, `unittest.mock`, and `streamlit.testing.v1.AppTest`
- **Browser UI Verification:** Playwright (used externally during development to verify dark-theme rendering and capture UI screenshots)

---

## 5. Project Structure

```text
silent-lip-reader/
├── .streamlit/
│   └── config.toml                    # Streamlit dark theme configuration
├── docs/
│   └── screenshots/
│       ├── evaluation_page_comparison.png
│       └── evaluation_page_table.png
├── pages/
│   └── 1_Evaluation_and_Benchmark.py  # Multipage WER evaluation & benchmark UI
├── tests/
│   ├── test_silent_lip_reader.py      # Config, API client, OpenCV & main UI tests
│   └── test_evaluation.py             # WER calculation, history & evaluation UI tests
├── .env.example                       # Environment configuration template (no secrets)
├── .gitignore                         # Excludes .venv, .env, test MP4s, caches & logs
├── api_client.py                      # Multipart API client, health probe & error handling
├── app.py                             # Main Streamlit upload, preview & inference page
├── config.py                          # Env loader, URL normalization & validation limits
├── evaluation.py                      # Levenshtein WER, S/D/I, alignment & CSV export
├── README.md                          # Project documentation
└── requirements.txt                   # Direct Python dependencies
```

*(A local `test_videos/` directory containing downloaded sample MP4 files is excluded from Git by `.gitignore`.)*

---

## 6. Installation Instructions

### Prerequisites & Setup (Windows PowerShell)

```powershell
git clone https://github.com/adwGlitch/silent-lip-reader.git
cd silent-lip-reader

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

#### Handling PowerShell Execution Policy Errors Safely

If PowerShell blocks `Activate.ps1` with a script-execution policy error, allow locally signed/user scripts only for the current user (avoid setting `Bypass` machine-wide):

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then run `.\.venv\Scripts\Activate.ps1` again.

#### Installing FFmpeg and FFprobe (for Silent Sample Preparation)

Install FFmpeg on Windows using WinGet:

```powershell
winget install --id Gyan.FFmpeg -e
```

Restart your PowerShell terminal (or refresh `PATH`) and verify both binaries are available:

```powershell
ffmpeg -version
ffprobe -version
```

#### Preparing the Public Sample Video

1. Download the public LRS3-derived sample clip into `test_videos/speech_source.mp4`:

   ```powershell
   New-Item -ItemType Directory -Force -Path test_videos | Out-Null
   Invoke-WebRequest -Uri "https://raw.githubusercontent.com/filby89/spectre/master/samples/LRS3/QoT0S2vu9m4_00002.mp4" -OutFile "test_videos/speech_source.mp4"
   ```

2. Strip the audio track with FFmpeg to create `test_videos/silent_test.mp4`:

   ```powershell
   ffmpeg -i test_videos/speech_source.mp4 -an -c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart test_videos/silent_test.mp4
   ```

3. Verify with FFprobe that only a video stream exists and no audio stream remains:

   ```powershell
   ffprobe -v error -show_entries stream=index,codec_type,codec_name,width,height,r_frame_rate,nb_frames,duration -of json test_videos/silent_test.mp4
   ```

---

## 7. API Configuration

SilentLipReader reads configuration from environment variables using `python-dotenv`. Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Default configuration values in `.env.example`:

| Variable | Default | Description |
| --- | --- | --- |
| `LIP_READING_API_URL` | `https://tejas2106-lipreader.hf.space` | Base URL for the hosted pretrained API (`GET /api/health` and `POST /api/predict`). Also normalizes `https://huggingface.co/spaces/<owner>/<space>` URLs. |
| `API_AUTH_TOKEN` | *(commented / unset)* | Optional bearer token for private endpoints. Keep exclusively in local `.env`; never commit tokens or expose them in frontend code. |
| `API_CONNECT_TIMEOUT_SECONDS` | `10` | HTTP connection timeout in seconds. |
| `API_REQUEST_TIMEOUT_SECONDS` | `300` | Read timeout in seconds for `POST /api/predict`. |
| `MAX_VIDEO_SIZE_MB` | `25` | Maximum MP4 upload size in megabytes. |
| `MAX_VIDEO_DURATION_SECONDS` | `60` | Maximum video duration in seconds validated by OpenCV. |

> **Hosted Endpoint Notice:** The default endpoint (`https://tejas2106-lipreader.hf.space`) is a free community Hugging Face Space. It may sleep, experience cold-start delays, reject oversized payloads, change rate/size limits, or become temporarily unavailable (e.g., HTTP 503). If that happens, update `LIP_READING_API_URL` in `.env` to a compatible deployment.

---

## 8. Running the Application

Activate your virtual environment and start Streamlit:

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`).

- **Main Page (`app`):** Check API health in the sidebar, upload a silent `.mp4` video (or switch to **Built-in Silent Sample (`test_videos`)**), validate the video via OpenCV, run visual-only speech recognition, and copy or download the transcript.
- **Evaluation & Benchmarking Page (`Evaluation and Benchmark`):** Click **Evaluation and Benchmark** in the left sidebar navigation to upload multiple `.mp4` test videos or select local silent samples, evaluate clips individually, enter optional manual ground-truth transcripts, inspect WER and word-level diffs, and export the testing history table to CSV.

---

## 9. Evaluation Metrics

When a user supplies a non-empty manual ground-truth reference transcript alongside a valid API prediction, `evaluation.py` computes standard Levenshtein word-level edit metrics:

$$\text{WER} = \frac{S + D + I}{N}$$

Where:
- **$N$:** Number of words in the reference (ground-truth) transcript.
- **$S$ (Substitutions):** Reference words replaced by a different predicted word.
- **$D$ (Deletions):** Reference words omitted from the predicted transcript.
- **$I$ (Insertions):** Extra predicted words absent from the reference transcript.
- **Word Accuracy:** Computed and displayed as $\max(0, 1 - \text{WER})$.

Because insertions ($I$) are unbounded, **WER can exceed 100%** ($\text{WER} > 1.0$) when a prediction contains more total edit errors than reference words; in those cases, displayed Word Accuracy is clamped to `0.0%` rather than showing negative percentages. If no ground-truth transcript is entered, WER and Word Accuracy are not calculated or fabricated (`—`).

---

## 10. Testing

Run the full automated unit, mocked API, OpenCV validation, WER evaluation, and Streamlit `AppTest` suite:

```powershell
python -m unittest discover -s tests -v
```

Verified result on the latest codebase: **21 tests passed (`Ran 21 tests ... OK`)** covering `config.py`, `api_client.py` (mocked `/api/health`, multipart `/api/predict`, HTTP `400`/`422`/`503`, timeouts, empty/unsafe payloads), `evaluation.py` (normalization, WER, S/D/I, clamping, empty-reference rejection, benchmark summary, CSV export), OpenCV MP4 validation, and `AppTest` rendering for both `app.py` and `pages/1_Evaluation_and_Benchmark.py`.

---

## 11. Demonstration Results

Observed end-to-end visual-only test using the prepared silent sample (`test_videos/silent_test.mp4`, derived from `QoT0S2vu9m4_00002.mp4` with audio removed via FFmpeg):

- **Input:** 2.2-second silent MP4 (`119,310` bytes, H.264, `0` audio streams verified by `ffprobe`)
- **Resolution:** `224 × 224`
- **Frame Rate:** `25 FPS`
- **Frames Processed:** `55`
- **Actual Prediction:** `"YOU GET ALL THIS STUFF ON MY MIND NOW"`
- **Confidence Returned:** `57.02%` (`0.5702`, displayed as `57.0%`)
- **Ground-Truth Transcript:** Unavailable (not bundled in `filby89/spectre`; LRS3 text labels require separate dataset access)
- **WER:** Not calculated (`—`)

> **Important Note:** Transcript accuracy on this clip **could not be verified** because an authoritative ground-truth text transcript was unavailable. The returned API confidence score (`57.02%`) reflects internal token decoding probability from the model and is **not** a measure of ground-truth transcription accuracy.

---

## 12. Screenshots

Genuine screenshots captured from the live **Evaluation & Benchmarking** page after evaluating `test_videos/silent_test.mp4` (with ground truth left blank):

### Evaluation Overview & Side-by-Side Comparison

![SilentLipReader Evaluation & Benchmarking Top View](docs/screenshots/evaluation_page_comparison.png)

### Mouth-Crop Visualization & Testing History Table

![SilentLipReader Evaluation & Benchmarking History Table](docs/screenshots/evaluation_page_table.png)

---

## 13. Model and Dataset Licensing

Licensing terms apply separately to each layer of this stack:

- **Application Source Code:** The SilentLipReader client code in this repository is original application code written to integrate external pretrained inference APIs; no repository-wide `LICENSE` file has been added until ownership and downstream licensing preferences are finalized.
- **Pretrained Model Weights:** The external `tejas2106/LipReader` API loads pretrained **Auto-AVSR** weights (`Amanvir/LRS3_V_WER19.1` and `Amanvir/lm_en_subword`). Upstream Auto-AVSR pretrained checkpoints carry **Non-Commercial / Research-Only (`CC BY-NC-ND 4.0` / LRS3 non-commercial)** restrictions.
- **Dataset Terms:** The underlying **LRS3 (Lip Reading Sentences 3)** dataset and sample clip (`QoT0S2vu9m4_00002.mp4` via `filby89/spectre`) are subject to LRS3 academic/non-commercial research dataset terms.
- **Hosted API Provider Terms:** Remote inference through Hugging Face Spaces (`https://tejas2106-lipreader.hf.space`) is subject to Hugging Face Spaces Terms of Service and the Space maintainer's container configuration (wrapper source noted as MIT/Apache-2.0 while LRS3 weights remain non-commercial).

**Do not treat this application as cleared for commercial deployment** merely because surrounding framework or wrapper code uses permissive licenses (MIT / Apache-2.0); commercial use requires separately licensed models and data.

---

## 14. Limitations and Future Improvements

### Current Limitations

- **English-Only VSR:** The pretrained backend targets English visual speech (LRS3 unigram-5000 vocabulary).
- **Sensitivity to Video Conditions:** Recognition quality depends heavily on front-facing visibility of the mouth, speaker clarity, lighting, camera angle, speaking speed, and compression artifacts.
- **No Accuracy Guarantee:** Predicted transcripts can contain misrecognized words; returned confidence scores are not ground-truth accuracy guarantees.
- **External API Dependency:** Uptime, queue latency, and payload limits depend on an external free Hugging Face Space.
- **Unverified Sample Ground Truth:** Accuracy on the demonstration sample `QoT0S2vu9m4_00002.mp4` has not been verified against an official LRS3 reference transcript.

### Future Improvements

- Evaluate against larger, licensed multi-speaker benchmark sets with verified reference transcripts.
- Expand verified silent test clip coverage across varied lighting and speaking speeds.
- Add aggregate error-category analytics and batch evaluation summaries.
- Support multilingual pretrained VSR backends where licensing permits.
- Support optional local/self-hosted container deployment of pretrained VSR models, subject to applicable model and dataset licenses.
