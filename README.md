<!-- ═══════════════════════ HEADER ═══════════════════════ -->
<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=30&pause=1000&color=00F5D4&center=true&vCenter=true&width=900&lines=DeepFake+Detection+System;AI-Powered+Video+Forgery+Detection;Deep+Learning+%7C+Computer+Vision+%7C+Explainable+AI" alt="DeepFake Detection System" />

**Detect manipulated videos and *explain* the verdict — not just REAL / FAKE.**

<p>
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/timm-EfficientNet--B7-FF6F00?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/DeepfakeBench-Xception%20%2B%20UCF-6f42c1?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/OpenCV-4.12-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white"/>
  <img src="https://img.shields.io/badge/Flask-3.0-000000?style=for-the-badge&logo=flask&logoColor=white"/>
  <img src="https://img.shields.io/badge/React-19-61DAFB?style=for-the-badge&logo=react&logoColor=black"/>
  <img src="https://img.shields.io/badge/tests-62%20passed-3fb950?style=for-the-badge&logo=pytest&logoColor=white"/>
  <img src="https://img.shields.io/badge/status-active-00F5D4?style=for-the-badge"/>
</p>

<a href="#-quick-start">Quick Start</a> ·
<a href="#-how-it-works">How It Works</a> ·
<a href="#-project-structure">Structure</a> ·
<a href="#-training--evaluation">Training</a> ·
<a href="#-license--credits">Credits</a>

</div>

---

## 📖 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [How It Works](#-how-it-works)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)
- [Quick Start](#-quick-start)
- [Usage](#-usage)
  - [Web API](#-web-api-flask)
  - [React UI](#-react-ui)
  - [Gradio Demo](#-gradio-demo-optional)
  - [Command-line Inference](#-command-line-inference)
- [Training & Evaluation](#-training--evaluation)
- [Configuration](#-configuration)
- [Environment Variables](#-environment-variables)
- [Tests](#-tests)
- [Limitations](#-limitations)
- [Results](#-results)
- [Roadmap](#-roadmap)
- [License & Credits](#-license--credits)

---

## 🔍 Overview

**DFdetect** is an end-to-end system that determines whether an image or video
has been manipulated (deepfake) using **deep learning + computer vision**, and
returns an **explainable** result: a verdict, confidence, per-model scores, the
most suspicious frames, Grad-CAM heatmaps, forensic signals and a downloadable
PDF report.

It is built as a research-friendly codebase — preprocessing, datasets, models,
training, explainability, calibration, evaluation and inference are cleanly
separated under `src/`, while the API, demo and web UI live under `app/`.

> **Pipeline in one line:** sample frames → detect faces (MTCNN) → run B7 +
> Xception + UCF → aggregate a verdict with per-model scores → Grad-CAM on the
> top frames → four non-ML forensic checks → lip-sync proxy → PDF report.

The project now implements the execution plan in
[`docs/PROJECT_EXECUTION_PLAN.md`](docs/PROJECT_EXECUTION_PLAN.md): three
pretrained detectors, explainability, classical forensics, an audio-visual sync
proxy and a downloadable report. No model training and no dataset download are
required.

---

## ✨ Features

| | Feature | Description |
|---|---|---|
| 🎯 | **Three pretrained detectors** | DFDC EfficientNet-B7, DeepfakeBench Xception, DeepfakeBench UCF; missing checkpoints degrade gracefully |
| 🧠 | **Per-model ensemble** | Arithmetic mean fake probability + explicit per-model score table |
| 🧪 | **Non-ML forensics** | Extension/magic bytes, EXIF/XMP, ELA heatmaps, container + frame-duplication timeline |
| 🗣️ | **Lip-sync proxy** | Classical audio-energy vs mouth-motion correlation + lag (not a trained lip-sync detector) |
| 📄 | **PDF report** | Cover, verdict, model table, Grad-CAM, forensic signals, ELA, lip-sync, disclaimer |
| 🔎 | **Explainable AI** | Grad-CAM overlays + forgery reasoning + top suspicious frames |
| 🖼️ | **Image or video** | Same pipeline accepts still images and video clips |
| 📊 | **Calibration** | Temperature scaling, ECE, Brier score, reliability diagrams (illustrative on demo data) |
| 🌍 | **Cross-dataset eval** | Train on FF++ → test on Celeb-DF / DFDC |
| 🛡️ | **Robustness testing** | JPEG/CRF compression, blur and noise perturbation grids |
| 🧩 | **Swappable models** | Registry (`resnet_gap`, `srm`, `gwap`) + pretrained adapter zoo |
| 🖥️ | **Full web stack** | Flask REST API + React/Vite UI + Gradio demo |
| ✅ | **Tested** | 62 `pytest` tests across models, forensics, lip-sync, PDF and API |

---

## ⚙️ How It Works

```mermaid
flowchart LR
    A([📹 Image / video upload]) --> B[Frame sampling]
    B --> C[Face detection · MTCNN]
    C --> D1[EfficientNet-B7 · 380]
    C --> D2[Xception · 256]
    C --> D3[UCF · 256]
    D1 --> E[Per-model + ensemble scores]
    D2 --> E
    D3 --> E
    E --> F{Mean fake prob ≥ 0.5 ?}
    F -->|Yes| H([🚨 FAKE])
    F -->|No| I([✅ REAL])
    E --> G[Grad-CAM on top frames]
    A --> J[Forensics: magic · EXIF · ELA · duplicates]
    A --> K[Lip-sync proxy if audio]
    G --> L([📄 JSON + PDF report])
    J --> L
    K --> L
```

1. **Frame sampling** — frames are sampled based on video duration/FPS.
2. **Face detection & cropping** — MTCNN finds faces; each model applies its own input size and normalisation.
3. **Three detectors** — B7, Xception and UCF produce per-face fake probabilities.
4. **Ensemble** — the arithmetic mean of per-model mean probabilities gives the final verdict; every model score is shown.
5. **Explainability** — Grad-CAM on the top suspicious frames plus boundary/texture/lighting/temporal heuristics.
6. **Forensics** — independent, non-ML signals: container mismatch, metadata hints, ELA heatmaps, frame duplication.
7. **Lip-sync proxy** — audio energy vs mouth-region motion for videos with an audio stream.
8. **Report** — the same JSON is rendered to a PDF.

### Pretrained models

| Registry name | Architecture | Input | Checkpoint | Licence |
|---|---|---|---|---|
| `b7` | EfficientNet-B7 (DFDC) | 380×380 | `weights/model_v1` | Upstream DFDC release (see `LICENSE`) |
| `xception` | Xception (DeepfakeBench) | 256×256 | `weights/deepfakebench/xception_best.pth` | CC BY-NC 4.0 |
| `ucf` | UCF common branch (DeepfakeBench) | 256×256 | `weights/deepfakebench/ucf_best.pth` | CC BY-NC 4.0 |

`DFDETECT_MODELS` selects which detectors load. If a checkpoint is missing or
fails to load it is reported under `unavailable_models` and the remaining
models still produce a verdict; the app does not crash.

---

## 📂 Project Structure

```
deepfake-detection/
├── configs/                   # YAML experiment configs (base merged underneath)
│   ├── base.yaml              # seed, paths, image size, batch size
│   ├── train_ffpp.yaml        # train on FaceForensics++
│   └── eval_crossdata.yaml    # test on Celeb-DF / DFDC
├── data/                      # gitignored contents (skeletons tracked)
│   ├── raw/                   # ffpp/, celebdf/, dfdc/, fakeavceleb/
│   ├── frames/                # sampled frames
│   ├── faces/                 # cropped faces
│   ├── splits/                # train/val/test csv files
│   └── test/                  # committed demo clips (real/, fake/, lipsync/)
├── src/
│   ├── preprocessing/         # frame_sampler · face_detector · extract_faces · make_splits
│   ├── datasets/              # base · ffpp · celebdf · dfdc
│   ├── models/                # backbone · classifier · registry · pretrained_zoo · xception_df · ucf_df
│   ├── training/              # trainer · losses · augmentations · train
│   ├── explainability/        # gradcam · overlay
│   ├── calibration/           # temperature_scaling · metrics · report
│   ├── evaluation/            # evaluate · cross_dataset · robustness
│   ├── inference/             # predict_image · predict_video · analyze (full pipeline)
│   ├── forensics/             # container · metadata · ela · video · report
│   ├── audio/                 # lipsync proxy
│   ├── report/                # PDF builder (ReportLab)
│   ├── phase2/                # legacy stretch experiments (audio/lip-sync live in src/audio)
│   └── utils/                 # config · seed · logging · io · plotting
├── app/
│   ├── server.py              # Flask REST API (/analyze, /predict, /report.pdf)
│   ├── demo.py                # Gradio demo (legacy B7 predictor)
│   └── frontend/              # React + Vite web UI
├── notebooks/                 # EDA & result plots
├── results/
│   ├── checkpoints/           # model checkpoints
│   ├── figures/               # gradcam samples, ROC, reliability plots
│   └── tables/                # metrics per experiment (csv/json)
├── tests/                     # adapters, forensics, lip-sync, analysis, PDF and API tests
├── scripts/                   # setup · model downloads · run_demo · compression smoke test · legacy training
├── docs/                      # report, IEEE paper, presentation
├── requirements.txt
├── environment.yml
└── README.md
```

---

## 🛠️ Tech Stack

<table>
<tr>
<td valign="top" width="33%">

**Machine Learning**
- Python 3.10
- PyTorch 2.5
- timm · EfficientNet-B7
- OpenCV · facenet-pytorch
- albumentations

</td>
<td valign="top" width="33%">

**Backend / Serving**
- Flask + Flask-CORS
- REST API (`/analyze`, `/predict`, `/report.pdf`)
- PDF reports (ReportLab)
- Gradio demo (optional)
- NumPy-aware JSON

</td>
<td valign="top" width="33%">

**Frontend**
- React 19 + Vite
- React Router
- Tailwind CSS

</td>
</tr>
<tr>
<td valign="top">

**Explainability**
- Grad-CAM
- Forgery-reason heuristics
- Frame evidence gallery

</td>
<td valign="top">

**Evaluation**
- scikit-learn metrics
- Calibration (ECE, Brier)
- Cross-dataset & robustness

</td>
<td valign="top">

**Tooling**
- pytest
- PyYAML configs
- bash scripts + Git

</td>
</tr>
</table>

---

## 🚀 Quick Start

> **Requires Python 3.10.** The pinned ML dependencies do not build on newer Python.
> `requirements.txt` pins `torch==2.5.1`, whose default PyPI wheel is the **CUDA**
> build (~3 GB). On a machine **without an NVIDIA GPU**, install the CPU-only
> wheel first so those libraries are skipped — `setup.sh` does this for you.

```bash
# 1. Clone
git clone <your-repo-url> DeepFake_Detection_System
cd DeepFake_Detection_System

# 2. One-shot setup: venv + CPU-only PyTorch + deps + pretrained weights
./setup.sh
source .venv/bin/activate

# 3. Run the backend
python -m app.server            # → http://localhost:5000
```

<details>
<summary><b>Manual setup (equivalent)</b></summary>

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cpu     # CPU-only PyTorch
pip install -r requirements.txt
./scripts/download_weights.sh                            # → ./weights (B7)
./scripts/download_pretrained_models.sh                  # → Xception + UCF
python -m app.server
```
</details>

The analysis API loads the detectors listed in `DFDETECT_MODELS` (default
`b7,xception,ucf`) from `DFDETECT_WEIGHTS_DIR`. The legacy B7-only CLI can still
load the checkpoints named in `DFDETECT_WEIGHTS`; see
`scripts/download_weights.sh` for the optional 7-checkpoint set.

To verify the three-model analysis pipeline and produce a PDF for every demo
clip (written to `results/demo/`):

```bash
python -m scripts.run_demo
```

The analyzer samples 0.3 frames/s (8–24 frames) and runs Grad-CAM on the two most
suspicious frames for B7 and Xception. On a 4-core CPU a 30 s clip lands around
the two-minute target; for slower machines lower `DFDETECT_GRADCAM_K` /
`DFDETECT_SPS`, or set `DFDETECT_INPUT_SIZE=299`. PyTorch CPU threads default to
all available cores (capped at 8) and can be overridden with
`DFDETECT_TORCH_THREADS`.

---

## 🖥️ Usage

### 🔌 Web API (Flask)

```bash
python -m app.server            # http://localhost:5000
```

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check + model availability |
| `POST` | `/analyze` | Full analysis: per-model scores, Grad-CAM, forensics, lip-sync · multipart field **`file`** |
| `POST` | `/predict` | Backward-compatible verdict endpoint (same pipeline, trimmed response) |
| `GET` | `/report.pdf/<id>` | Download the PDF report produced by `/analyze` |
| `POST` | `/upload-test` | Save an upload without analyzing it |

```bash
# Full analysis (image or video)
curl -X POST -F "file=@path/to/clip.mp4" http://localhost:5000/analyze

# Old, minimal endpoint
curl -X POST -F "file=@path/to/clip.mp4" http://localhost:5000/predict
```

```jsonc
{
  "label": "FAKE",                    // or "REAL" / "NO_FACES"
  "confidence": 88.2,
  "video_probability": 0.882,
  "models": [
    { "name": "b7", "fake_probability": 0.91, "label": "FAKE", "input_size": 380 },
    { "name": "xception", "fake_probability": 0.87, "label": "FAKE", "input_size": 256 },
    { "name": "ucf", "fake_probability": 0.86, "label": "FAKE", "input_size": 256 }
  ],
  "ensemble": { "rule": "arithmetic mean of per-model mean fake probabilities" },
  "gradcam": [ { "model": "b7", "frame_idx": 148, "image_b64": "…", "path": "uploads/…/gradcam/b7_frame_000148.png" } ],
  "forensics": {
    "signals": [
      { "name": "container_type", "status": "ok", "summary": "Extension and magic bytes agree (mp4)." },
      { "name": "metadata", "status": "warn", "summary": "Container tags suggest re-encoding or editing." },
      { "name": "ela", "status": "ok", "summary": "Keyframe ELA error levels are broadly uniform." },
      { "name": "frame_duplication", "status": "ok", "summary": "Longest near-duplicate run: 2 frames." }
    ],
    "summary": { "overall": "warn", "counts": { "ok": 3, "warn": 1 } }
  },
  "lipsync": { "status": "unsupported", "summary": "No audio stream; lip-sync proxy not applicable." },
  "report": { "id": "a1b2c3d4e5f6", "pdf_url": "/report.pdf/a1b2c3d4e5f6" }
}
```

### ⚛️ React UI

```bash
cd app/frontend
npm install
npm run dev          # → http://localhost:5173
```

Vite proxies `/predict`, `/analyze`, `/report.pdf`, `/health` and `/upload-test`
to the Flask backend on `127.0.0.1:5000`, so run the backend first.

### 🎨 Gradio Demo (optional)

```bash
pip install gradio
python -m app.demo   # → http://localhost:7860
```

### ⌨️ Command-line Inference

```bash
# Single image (with optional Grad-CAM overlay)
python -m src.inference.predict_image --image face.jpg --weights weights/model_v1 --gradcam --out cam.jpg

# Batch videos → CSV
python -m src.inference.predict_video \
  --test-dir data/raw/test \
  --output results/tables/predictions.csv \
  --models final_111_DeepFakeClassifier_tf_efficientnet_b7_ns_0_36

# Or via the helper script (full 7-model ensemble)
./scripts/predict_submission.sh data/raw/test results/tables/predictions.csv
```

---

## 🧪 Training & Evaluation

```bash
# 1. Raw videos → faces → video-level splits
./scripts/run_preprocess.sh data/raw/ffpp data/faces/ffpp

# 2. Train on FaceForensics++
./scripts/train.sh configs/train_ffpp.yaml

# 3. Cross-dataset evaluation (Celeb-DF / DFDC)
python -m src.evaluation.cross_dataset \
  --checkpoint results/checkpoints/best.pt \
  --datasets celebdf dfdc \
  --out results/tables/cross_dataset.json

# 4. Robustness (compression / blur / noise)
python -m src.evaluation.robustness \
  --checkpoint results/checkpoints/best.pt \
  --dataset celebdf \
  --out results/tables/robustness.json

# …or everything end-to-end with one command
./scripts/run_all_experiments.sh
```

> **Note:** splits are always made **by video, not by frame** — otherwise
> near-identical frames leak across train/test and inflate metrics.

---

## 🗂️ Configuration

Training settings live in `configs/`; experiment configs are merged **on top of**
`configs/base.yaml`.

```yaml
# configs/base.yaml (excerpt)
seed: 42
data:
  image_size: 380
train:
  batch_size: 16
  epochs: 20
  loss: bce
  fake_weight: 1.4
model:
  name: resnet_gap            # resnet_gap | srm | gwap
  encoder: tf_efficientnet_b7_ns
```

---

## 🌱 Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `DFDETECT_MODELS` | `b7,xception,ucf` | Detectors to load for `/analyze` |
| `DFDETECT_WEIGHTS` | `model_v1` | B7 checkpoint name(s) |
| `DFDETECT_WEIGHTS_DIR` | `weights` | Directory containing checkpoints |
| `DFDETECT_DEVICE` | auto (`cuda` if available) | Force `cpu` / `cuda` |
| `DFDETECT_INPUT_SIZE` | `380` | B7 input resolution (e.g. `299` for a speed test) |
| `DFDETECT_TOP_K` | `8` | Number of evidence frames returned |
| `DFDETECT_GRADCAM_K` | `2` | Number of top frames to run Grad-CAM on |
| `DFDETECT_GRADCAM_MODELS` | `b7,xception` | Models to explain with Grad-CAM |
| `DFDETECT_TORCH_THREADS` | auto (`min(cpu_count, 8)`) | PyTorch CPU intra-op threads; `0` leaves PyTorch untouched |
| `DFDETECT_MIN_FRAMES` / `DFDETECT_MAX_FRAMES` | `8` / `24` | Analyzer frame-sampling bounds |
| `DFDETECT_SPS` | `0.3` | Analyzer frames sampled per second |
| `DFDETECT_BATCH` | `8` (CPU) / `128` (GPU) | Inference batch size |
| `DFDETECT_LIPSYNC_FRAMES` | `80` | Frames used by the lip-sync proxy |
| `DFDETECT_UPLOADS` | `uploads` | Upload/output directory |
| `PORT` | `5000` | Flask port |
| `GRADIO_PORT` | `7860` | Gradio port |
| `DFDETECT_EAGER_LOAD` | `1` | Load detectors at server startup |

---

## ✅ Tests

```bash
source .venv/bin/activate
python -m pytest -q
```

```
62 passed
```

Covers face geometry/detection, datasets, the pretrained adapters, container
and metadata checks, ELA, frame duplication, the lip-sync proxy, calibration,
the full analysis pipeline, PDF generation and the Flask endpoints. The test
suite does not require the model checkpoints: adapter tests skip when a
checkpoint is absent, and the API/pipeline tests use lightweight fake adapters.

---

## ⚠️ Limitations

This is a **research prototype**, not a forensic authority. Treat every output
as an indicator, not proof of manipulation.

- **Checkpoint provenance / generalisation.** B7 is the public DFDC checkpoint;
  Xception and UCF are DeepfakeBench checkpoints trained on FaceForensics++ c23.
  Performance on unseen manipulation methods, compression levels or domains is
  not guaranteed.
- **Tiny demo set.** The four clips under `data/test/` (two silent detection
  clips and two audio clips for the lip-sync proxy) are smoke tests. They are
  **not** an accuracy evaluation and must not be reported as one.
- **Lip-sync proxy is noisy.** Correlation between audio energy and mouth
  motion is affected by camera motion, off-screen speakers, music and
  compression. The proxy only interprets a lag when the correlation peak is
  clearly above the noise floor (peak z ≥ 3); on the committed DFDC pair the
  peaks are not distinct, so both clips correctly report `unsupported`
  ("lip-sync cannot be assessed") instead of a false desync warning.
- **Models can disagree.** The verdict is the arithmetic mean of per-model mean
  fake probabilities; always inspect the per-model table rather than only the
  final label.
- **Forensics are corroborating signals.** Metadata can be stripped or forged,
  ELA is affected by re-encoding, and frame duplication can occur naturally in
  static scenes. `unsupported` means the check was not applicable, not that the
  media is clean.
- **Lip-sync is a proxy.** It compares audio energy with mouth-region motion; it
  is not a trained lip-sync detector and is `unsupported` when there is no audio
  stream or no detectable face.
- **CPU demo trade-offs.** Frame sampling is capped (`DFDETECT_SPS=0.3`,
  8–24 frames) and Grad-CAM runs on the top two frames for B7 and Xception.
  Longer or busier clips will be less precise than a full-frame evaluation.
- **UCF wrapper.** Only the common-feature branch (`encoder_f`, `block_sha`,
  `head_sha`) is used for inference; the full multimodal UCF training graph is
  intentionally omitted.
- **Generated artifacts.** Uploads, Grad-CAM/ELA images and PDFs live under
  `uploads/<id>/`; the server removes stale uploads after one hour by default.

---

## 📊 Results

<div align="center">
  <img src="results/figures/prediction_graph.png" alt="Prediction results" width="640"/>
</div>

Example output from the three-model pipeline on the committed demo clips.

**Silent detection set** (`data/test/real`, `data/test/fake`):

| Clip | B7 | Xception | UCF | Ensemble | Verdict |
|---|---:|---:|---:|---:|---|
| `real/01__walk_down_hall_angry.mp4` | 0.256 | 0.531 | 0.619 | 0.469 | **REAL** 53.1% |
| `fake/01_02__walk_down_hall_angry__YVGY8LOK.mp4` | 0.873 | 0.797 | 0.869 | 0.846 | **FAKE** 84.6% |

**Audio lip-sync set** (`data/test/lipsync`, DFDC train part 6):

| Clip (ground truth) | Lip-sync proxy |
|---|---|
| `real/gcyltgbrhb.mp4` (REAL) | `unsupported` · no reliable peak (r=0.22, z=1.6) |
| `fake/hzxcrumscx.mp4` (FAKE) | `unsupported` · no reliable peak (r=0.31, z=1.8) |

> `unsupported` is the honest result here: the audio-energy vs mouth-motion
> correlation peak is not distinct from the noise floor, so no sync conclusion
> can be drawn for either clip. This audio path is kept separate from the face
> classifier's verdict.

Measured runtime with the default CPU demo settings: 68 s (15 s clip) and 75 s
(9 s clip) for the silent pair; 112 s and 49 s for the 10 s audio pair; a 30 s
looped clip completes in 39 s. Values vary with CPU load.

> ⚠️ **Reproducibility note:** `weights/model_v1` is the **upstream public
> checkpoint** from `selimsef/dfdc_deepfake_challenge`, not a model trained in
> this repo. The DeepfakeBench checkpoints are also used as published. Reported
> accuracy may differ from a custom-trained model. Use `scripts/train.sh` to
> train your own.

---

## 🔮 Roadmap

- [x] Video deepfake detection (frame → video aggregation)
- [x] Three-model ensemble (B7 + Xception + UCF) with per-model scores
- [x] Forgery reasoning + evidence frames
- [x] Grad-CAM explainability
- [x] Calibration & cross-dataset evaluation
- [x] Web API + React UI + Gradio demo
- [x] Four non-ML forensic checks (magic bytes, EXIF/XMP, ELA, frame duplication)
- [x] Audio / lip-sync proxy
- [x] Downloadable forensic PDF report
- [ ] URL-based video analysis
- [ ] GPU acceleration & cloud deployment

---

## 📜 License & Credits

This project is developed for **academic and research purposes**.

The EfficientNet-B7 deepfake classifier architecture and the pretrained weights
are derived from the public
[`selimsef/dfdc_deepfake_challenge`](https://github.com/selimsef/dfdc_deepfake_challenge)
release and remain under their original license — see [`LICENSE`](LICENSE).

The Xception and UCF checkpoints come from
[`SCLBD/DeepfakeBench`](https://github.com/SCLBD/DeepfakeBench) and are released
under **CC BY-NC 4.0** (non-commercial research use only). They are downloaded
by `scripts/download_pretrained_models.sh`; review the upstream licence before
redistributing them.

The silent detection clips in `data/test/real` and `data/test/fake` come from
[`angads24/deepfake-video`](https://huggingface.co/datasets/angads24/deepfake-video)
and are **CC-BY-SA-4.0**. The audio clips in `data/test/lipsync` are two DFDC
train-part-6 recordings (`gcyltgbrhb` = real, `hzxcrumscx` = fake), mirrored on
[`gonnerthetooner/DFDC`](https://huggingface.co/datasets/gonnerthetooner/DFDC);
DFDC is released for non-commercial research — see the
[DFDC terms](https://www.kaggle.com/c/deepfake-detection-challenge/data).

<div align="center">
<br/>
<b>⭐ If you find this project useful, consider giving it a star! ⭐</b>
<br/><br/>
<sub>Built with PyTorch · OpenCV · Flask · React</sub>
</div>
