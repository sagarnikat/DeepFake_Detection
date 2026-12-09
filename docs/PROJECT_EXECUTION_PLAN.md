# Project Execution Plan — Explainable Multi-Model DeepFake Detection with Forensic Analysis

> **Status:** implemented in code; demo validation and report writing remain.
>
> **Compiled:** 7 December 2026
>
> **Target submission:** 31 January 2027
>
> **Primary success:** a working, defensible demo that the guide accepts.
>
> **Companion documents:**
> - `docs/PRETRAINED_MODELS_RESEARCH.md`
> - `docs/MULTIMEDIA_FORENSIC_ANALYSIS_METHODS.md`

---

## 1. Plan at a glance

Build a local, CPU-only demo that takes an image or video and returns:

1. **Verdict + confidence** from three pretrained detectors (DFDC EfficientNet-B7, DeepfakeBench Xception, DeepfakeBench UCF).
2. **Per-model score breakdown** so the result is not a black box.
3. **Grad-CAM heatmap** on the top suspicious frames.
4. **Four non-ML forensic signals**: extension/magic bytes, EXIF/XMP metadata, ELA heatmap, container + frame-duplication timeline.
5. **Lip-sync proxy** for videos with audio: audio-energy vs mouth-motion correlation and lag.
6. **Downloadable PDF forensic report** containing all of the above.

No training. No FF++/Celeb-DF download. All models are public pretrained checkpoints.

---

## 2. Decisions locked in the interview

| # | Decision | Choice |
|---|---|---|
| 1 | Primary success | Working, defensible demo accepted by guide |
| 2 | Accuracy target | No fixed 95%; report best achievable with public models, with sources |
| 3 | Accuracy presentation | Published numbers only, clearly cited; qualitative demo |
| 4 | Uniqueness claim | Multiple pretrained models + classical forensic analysis in one system |
| 5 | Model ensemble | 3 models |
| 6 | Exact combo | **D: B7 + Xception + UCF** (~518 MB) |
| 7 | Forensic scope | **A: 6 checks**, then trimmed to **4 checks** to make room |
| 8 | Final forensic checks | Extension/magic, EXIF/XMP, ELA, container + frame duplication |
| 9 | Lip-sync method | **A: classical audio-energy vs mouth-motion proxy**, no ML |
| 10 | PDF report | **In scope** |
| 11 | Audio/lip-sync | **In scope** (Option 1) |
| 12 | Future scope | URL analysis, GPU/cloud deployment, training, full cross-dataset matrix |
| 13 | Demo media | 2 existing `data/test/` clips + 2 downloaded clips (1 real, 1 fake, with audio) |
| 14 | Build capacity | User directs; AI agent generates code; user runs, tests, reviews |

### Decision notes and trade-offs

- **518 MB** is 18 MB over the stated 300–500 MB cap. Accept unless the cap is strict.
- **D has the strongest in-domain FF++ story** (UCF 97.05% AUC, Xception 96.37%) but the **weakest cross-dataset story** (Celeb-DF ~75% AUC). Cross-dataset is already future scope, so this is consistent.
- **SBI was dropped**, so there is no dedicated compression-robustness model. A small compression smoke test is included in Week 6 to partially cover the Phase 1 promise.
- **Calibration** is implemented (module already exists) but can only be demonstrated on a tiny set. It will be labelled "illustrative, not statistically meaningful."
- **No FF++/Celeb-DF data** means all accuracy claims are cited, not measured. The report must say this explicitly.

---

## 3. Scope

### In scope

- Local Flask + React app (existing) extended with forensic and lip-sync panels.
- Three pretrained model adapters: B7 (existing), Xception, UCF.
- Ensemble aggregation with per-model breakdown.
- Grad-CAM for at least B7 and Xception; UCF best-effort.
- Four forensic checks + JSON schema + heatmap artifacts.
- Classical lip-sync proxy for videos with audio.
- Server-side PDF report (ReportLab or WeasyPrint).
- Minimal calibration demonstration (ECE + temperature scaling) on available clips.
- Small compression smoke test on the 4 demo clips (CRF 23/40).
- Documentation, tests, demo script, report/paper sections.

### Out of scope (future scope)

- Audio deepfake classification / multimodal fusion beyond the sync proxy.
- URL-based video analysis.
- GPU acceleration, cloud deployment, Docker refresh.
- Training or fine-tuning any model.
- Full FF++ → Celeb-DF → DFDC cross-dataset matrix.
- PRNU, copy-move, lighting, CFA, ENF, steganalysis.
- Mobile app, user accounts, database.

---

## 4. Assumptions (unconfirmed)

These were not answered in the interview and are assumed for the plan:

1. The final submission date is **31 January 2027**; internal guide reviews are ad hoc.
2. No exam block is assumed; if exams exist, Weeks 2–4 absorb the delay.
3. The user can run the AI agent several sessions per week and test on the laptop.
4. The 2 additional clips (1 real, 1 fake with audio) can be downloaded legally and are ready by Week 4.
5. Model weights can be downloaded from GitHub/Hugging Face/Google Drive.
6. The project can remain local; no public hosting is required.
7. A written report/presentation is still expected for the final-year evaluation.

If any assumption is wrong, adjust the week plan, not the scope.

---

## 5. Target architecture

```text
Upload (image / video)
        │
        ├── Media inspection
        │     ├── extension / magic bytes / MIME
        │     ├── EXIF / XMP
        │     └── ffprobe container summary
        │
        ├── Frame sampling + MTCNN face crops
        │     │
        │     ├── B7 adapter      (380×380) ─┐
        │     ├── Xception adapter(256×256) ─┼── ensemble score + per-model scores
        │     └── UCF adapter     (256×256) ─┘
        │
        ├── Grad-CAM on top-K suspicious frames
        │
        ├── Forensic checks
        │     ├── ELA heatmap (image / video keyframes)
        │     ├── container + frame-duplication timeline
        │     └── (extension + EXIF already above)
        │
        ├── Lip-sync proxy (if audio stream)
        │     ├── audio energy envelope
        │     ├── mouth-region motion energy
        │     └── cross-correlation + lag
        │
        └── PDF report + JSON response + UI panels
```

### Proposed file layout

```text
src/
├── models/
│   ├── pretrained_zoo.py        # registry: B7, Xception, UCF
│   ├── xception_df.py           # ported DeepfakeBench Xception
│   └── ucf_df.py                # ported DeepfakeBench UCF
├── inference/
│   ├── predict_video.py         # extend to multi-model adapters
│   └── predict_image.py         # extend Grad-CAM to all adapters
├── forensics/
│   ├── container.py             # magic bytes, MIME, extension
│   ├── metadata.py              # EXIF/XMP + flags
│   ├── ela.py                   # ELA for images/keyframes
│   ├── video.py                 # ffprobe + frame duplication
│   └── report.py                # fuse signals into JSON
├── audio/
│   └── lipsync.py               # audio energy vs mouth motion
├── calibration/                 # already exists; wire into eval
└── report/
    └── pdf.py                   # ReportLab/WeasyPrint report

app/
├── server.py                    # /analyze endpoint + /report.pdf
└── frontend/                    # Forensics + Lip-sync + Download tabs
```

---

## 6. Week-by-week plan

Dates are suggestions based on a 7 Dec start. Shift them if the real calendar differs.

### Week 1 — 8–14 Dec: foundation and baseline
- Confirm environment, weights, and current tests pass.
- Download/verify Xception and UCF checkpoints.
- Read DeepfakeBench model definitions; port Xception first.
- Run B7 baseline on `data/test/` and record time/accuracy.
- **Deliverable:** B7 baseline still works; Xception loads and scores one image.

### Week 2 — 15–21 Dec: second and third model
- Port UCF; match preprocessing (input size, normalization).
- Add `pretrained_zoo.py` registry with per-model transforms.
- Ensemble aggregation: mean probability + per-model breakdown.
- Extend video pipeline to run all three models.
- Grad-CAM for B7 and Xception; UCF best-effort.
- **Deliverable:** 3-model verdict on both test clips; per-model scores logged.

### Week 3 — 22–28 Dec: four forensic checks
- `container.py`: magic bytes, MIME, extension mismatch, double extension.
- `metadata.py`: EXIF/XMP, editing-software flags, thumbnail mismatch.
- `ela.py`: image/keyframe ELA heatmap.
- `video.py`: ffprobe summary + frame-duplication timeline.
- Define JSON signal schema (`ok` / `warn` / `fail` / `unsupported`).
- **Deliverable:** forensic JSON + ELA/FFT images for both test clips.

### Week 4 — 29 Dec–4 Jan: lip-sync proxy
- Download/verify 2 clips with audio (1 real, 1 fake).
- `lipsync.py`: ffmpeg audio extraction, energy envelope, mouth ROI motion, cross-correlation, lag.
- Add a synthetic desync test (offset audio by 1 s) to prove the check responds.
- **Deliverable:** lip-sync JSON + warning for desynced input.

### Week 5 — 5–11 Jan: PDF report + UI
- `report/pdf.py`: cover page, verdict, per-model table, Grad-CAM, ELA, metadata, lip-sync, disclaimer.
- Flask: `POST /analyze` (or extend `/predict`) + `GET /report.pdf`.
- React: "Forensics", "Lip-sync", "Download report" tabs.
- **Deliverable:** upload → verdict → download PDF, end to end.

### Week 6 — 12–18 Jan: calibration, robustness smoke test, performance
- Wire temperature scaling and ECE on available frames; label illustrative.
- Compression smoke test: re-encode 4 clips at CRF 23 and CRF 40; report verdict changes.
- Performance: cap frames (`DFDETECT_SPS=0.3`, min 8, max 24); optional 299 px; optional ONNX/OpenVINO.
- Add tests for forensics, lip-sync, PDF, adapters.
- **Deliverable:** calibration plot + compression table + acceptable runtime.

### Week 7 — 19–25 Jan: demo rehearsal and report
- Freeze features; fix bugs only.
- Build a 4-clip demo script with expected outputs.
- Write report/paper sections: literature survey, architecture, results (published + per-clip), limitations, future scope.
- Record a backup screen capture of the demo.
- **Deliverable:** rehearsal passes; report draft complete.

### Week 8 — 26–31 Jan: buffer and submission
- Buffer for integration failures, dependency issues, or guide feedback.
- Final test run on a fresh shell.
- Package code, weights download script, README, report, PDF sample.
- **Deliverable:** submitted project.

---

## 7. Model integration details

### 7.1 Checkpoints

| Model | Source | Size | Licence |
|---|---|---:|---|
| DFDC EfficientNet-B7 | `weights/model_v1` (already present) | 255 MB | upstream public checkpoint |
| DeepfakeBench Xception | `xception_best.pth` (release v1.0.1) | 84 MB | CC BY-NC 4.0 |
| DeepfakeBench UCF | `ucf_best.pth` (release v1.0.1) | 179 MB | CC BY-NC 4.0 |

Download commands are in `docs/PRETRAINED_MODELS_RESEARCH.md` §10.

### 7.2 Preprocessing

| Model | Input | Normalisation | Notes |
|---|---|---|---|
| B7 | 380×380 | ImageNet mean/std | existing pipeline |
| Xception | 256×256 | DeepfakeBench defaults | port exact transform |
| UCF | 256×256 | DeepfakeBench defaults | port exact transform |

Each adapter must expose:

```python
class DetectorAdapter:
    name: str
    input_size: int
    def preprocess(self, face_bgr) -> torch.Tensor: ...
    def predict_logits(self, batch) -> torch.Tensor: ...
    def gradcam_target_layer(self) -> torch.nn.Module | None: ...
```

### 7.3 Ensemble rule

- Default: arithmetic mean of fake probabilities.
- Show each model's score in the UI and PDF.
- Final verdict threshold: 0.5.
- If one model fails to load, run with the remaining models and mark the missing one as `unavailable`.

### 7.4 Grad-CAM

- B7 and Xception: standard Grad-CAM on the last convolutional block.
- UCF: best-effort; if the architecture makes it expensive, show score only.
- Generate heatmaps only for the top-K suspicious frames (K=4–8) to keep runtime down.

---

## 8. Forensic checks — exact scope

### 8.1 Extension / magic bytes / MIME

- Read first bytes; compare against known signatures.
- Detect extension mismatch and double extension.
- Use `python-magic` if available; fall back to a built-in signature table.

Output:

```json
{"name":"container_type","status":"ok","details":{"extension":".mp4","detected":"mp4"}}
```

### 8.2 EXIF / XMP

- Extract with `exiftool` if installed, else Pillow/`exifread`.
- Flag: editing software, missing camera fields, thumbnail mismatch, timestamp inconsistency.
- For video: ffprobe encoder/creation_time tags.

### 8.3 ELA

- Images: re-save at quality 90, absolute difference, amplify ×15, save heatmap PNG.
- Video: apply to keyframes only; label "keyframe ELA", not full-video ELA.
- Status is `unsupported` for non-JPEG sources.

### 8.4 Container + frame duplication

- ffprobe: format, codec, duration, bitrate, encoder, creation time.
- Frame duplication: perceptual hash / SSIM between consecutive sampled frames; report longest duplicate run.
- Flag long static runs in talking-head clips.

---

## 9. Lip-sync proxy

**Input:** video with an audio stream.

**Steps:**
1. Extract audio to 16 kHz mono WAV (`ffmpeg`).
2. Compute short-time energy envelope (25 ms window, 10 ms hop).
3. Use the MTCNN face box to define a mouth ROI (lower third of the face box).
4. Compute frame-difference energy in the mouth ROI for each video frame.
5. Resample both envelopes to a common rate.
6. Cross-correlate; report peak correlation and lag in milliseconds.
7. Flag if `|lag| > 200 ms` or `correlation < 0.2`.

**UI copy must say:** "Classical audio-visual sync proxy; not a trained lip-sync detector."

**Test:** synthetic desync — offset audio by 1 s and confirm the lag estimate moves.

---

## 10. PDF report

Use **ReportLab** (pure Python, no system dependencies) unless WeasyPrint is already available.

Sections:

1. Cover: filename, date, hash, verdict, confidence.
2. Per-model scores table.
3. Grad-CAM image(s).
4. Forensic signals table with status and explanation.
5. ELA heatmap (if image/keyframe).
6. Container / frame-duplication summary.
7. Lip-sync result (if audio).
8. Calibration note (if available).
9. Disclaimer: indicators, not proof; models are public and may fail on unseen manipulations.
10. Reproducibility: model names, checkpoint hashes, sampling settings.

---

## 11. Evaluation plan

### 11.1 What will be measured

| Item | Method |
|---|---|
| Model accuracy | **Published numbers only**, cited (DeepfakeBench/DFDC) |
| Demo behaviour | 4 clips: 2 real, 2 fake; per-clip verdict + score table |
| Forensic signals | Presence/absence and status on the 4 clips |
| Lip-sync proxy | Real clip vs synthetically desynced clip |
| Calibration | ECE before/after temperature scaling on available frames (illustrative) |
| Compression | Verdict on CRF 23 / CRF 40 re-encodes of the 4 clips (smoke test) |
| Runtime | Wall-clock time per clip on the i5 laptop |

### 11.2 What will not be claimed

- No "95% accuracy" claim.
- No cross-dataset accuracy claim.
- No claim that forensic signals prove manipulation.
- No claim that the lip-sync proxy is a deepfake detector.

### 11.3 Published numbers to cite

| Model | FF++ c23 | Celeb-DF v2 | DFDC |
|---|---:|---:|---:|
| Xception | 96.37% AUC | 73.65% | 70.77% |
| UCF | 97.05% AUC | 75.27% | 71.91% |
| B7 | — | — | DFDC-trained checkpoint |

Source: DeepfakeBench README / paper. Cite the table, not this plan.

---

## 12. Performance budget

Measured on this laptop:

- B7: 1.89 s/frame at 380 px.
- Pipeline overhead: ~3.3 s/frame.
- B7-only, 16 frames, 15 s clip: **82.98 s**.

Estimated for 3 models at default settings:

| Clip | Frames | Estimated |
|---|---:|---:|
| 15 s | 16 | ~2 min |
| 30 s | 30 | ~3 min 40 s |
| 60 s | 60 | ~7 min 20 s |

**Demo settings to use:**

```bash
DFDETECT_SPS=0.3
DFDETECT_MIN_FRAMES=8
DFDETECT_MAX_FRAMES=24
DFDETECT_INPUT_SIZE=299   # optional, if accuracy holds
```

Target: **≤ 2 minutes for a 30 s clip** on the i5 laptop.

The implemented analyzer uses `DFDETECT_SPS=0.3` (10 frames for 30 s),
`DFDETECT_GRADCAM_K=2`, and all CPU threads; a 30 s looped demo clip measured
**39 s** on the 4-core test machine. The estimates above assumed a higher
frame rate and were written before the gradcam cap.

If memory pressure causes swapping:

1. Load models lazily and run sequentially.
2. Drop UCF (fallback to 2 models).
3. Use ONNX/OpenVINO (optional, Week 6).

---

## 13. Risks and fallbacks

| Risk | Likelihood | Impact | Mitigation / fallback |
|---|---|---|---|
| Porting UCF is harder than expected | High | High | Timebox to 3 days; fallback to B7 + Xception |
| 3 models exceed RAM (1.9 GB free) | High | Medium | Lazy load; run sequentially; fallback 2 models |
| Runtime too slow for demo | Medium | High | 8–16 frames, 299 px, ONNX/OpenVINO |
| Lip-sync clips unavailable/legal issues | Medium | Medium | Synthetic desync test; label feature best-effort |
| Lip-sync proxy gives noisy results | High | Low | Report correlation + lag; never a hard verdict |
| PDF generation adds UI complexity | Low | Medium | ReportLab; timebox to 2 days |
| No real accuracy data | Certain | High | Cite published numbers; per-clip demo table; state limitation |
| Cross-dataset/compression promises unmet | Certain | Medium | Descope openly; small compression smoke test |
| 518 MB > 500 MB cap | Certain | Low | Accept or drop UCF |
| Agent-generated code is untested | High | High | User runs tests each week; no feature without a test |
| Guide rejects "not novel" | Medium | High | Frame uniqueness as integration + forensics + explainability, not a new detector |

---

## 14. Definition of done

The project is done when all of these are true:

- [ ] App starts locally on the i5 laptop with one command.
- [x] Upload image or video → verdict + confidence in the UI.
- [x] Three model scores are shown separately.
- [x] Grad-CAM heatmap is shown for at least B7 and Xception.
- [x] Four forensic signals render with `ok`/`warn`/`fail`/`unsupported`.
- [ ] Lip-sync proxy works on a clip with audio and flags a synthetic desync.
- [x] PDF report downloads and contains all sections.
- [ ] Demo runs on 4 clips without crashing.
- [x] 30 s clip completes in ≤ 2 minutes with demo settings.
- [x] Tests pass; at least 20 tests total.
- [x] README documents setup, models, licences, and limitations.
- [ ] Report/paper draft includes literature survey, architecture, published results, limitations, future scope.

---

## 15. Weekly checkpoints

| Week | Checkpoint question |
|---|---|
| 1 | Does B7 still produce the known result? Does Xception load? |
| 2 | Do all 3 models run on both test clips? |
| 3 | Do the 4 forensic signals produce stable JSON + images? |
| 4 | Does the lip-sync proxy react to a deliberate 1 s desync? |
| 5 | Can I upload a clip and download a PDF end to end? |
| 6 | Is a 30 s clip under 2 minutes? Do tests pass? |
| 7 | Does the full demo run twice in a row without failure? |
| 8 | Is everything packaged and submitted? |

If a checkpoint fails, cut scope in this order:

1. UCF (drop to 2 models).
2. Lip-sync (keep code, label future scope).
3. PDF polish (keep a minimal PDF).
4. Compression smoke test.
5. Calibration demo.

Do **not** cut: verdict, per-model scores, Grad-CAM, the 4 forensic checks, or the demo clips.

---

## 16. Open items

These are not blockers for starting, but must be resolved before the final demo:

- Exact dates for guide review and final submission.
- Who provides the 2 audio clips, and their licence.
- Whether the 500 MB cap is strict (518 MB currently).
- Whether a written report/paper is required, and its deadline.
- Whether the guide expects a live demo or a recorded video.
- Whether the college provides any GPU or cloud credits (currently assumed no).

---

## 17. Immediate next actions (Week 1)

1. Verify environment and run the existing test suite.
2. Download `xception_best.pth` and `ucf_best.pth`.
3. Port Xception into `src/models/xception_df.py`.
4. Add a registry entry and a smoke test on one face crop.
5. Record B7 baseline time and score on both `data/test/` clips.
6. Only after that, start UCF.

No training. No dataset download. No UI work in Week 1.

---

## 18. Implementation status (7 Dec 2026)

The code for the plan is now in place. What exists:

| Area | Implemented in | Notes |
|---|---|---|
| Model registry / adapters | `src/models/pretrained_zoo.py`, `xception_df.py`, `ucf_df.py` | B7 + Xception + UCF; missing checkpoints degrade gracefully |
| Download script | `scripts/download_pretrained_models.sh` | SHA-256 verified DeepfakeBench release assets |
| Full analysis pipeline | `src/inference/analyze.py` | image + video, per-model scores, ensemble, Grad-CAM, artifacts |
| Forensics | `src/forensics/` | container/magic, EXIF/XMP, ELA, ffprobe + frame duplication, fusion |
| Lip-sync proxy | `src/audio/lipsync.py` | audio energy vs mouth motion, lag + correlation, synthetic-desync testable |
| PDF report | `src/report/pdf.py` | ReportLab; cover, model table, Grad-CAM, signals, ELA, lip-sync, disclaimer |
| API | `app/server.py` | `/analyze`, `/report.pdf/<id>`, backward-compatible `/predict` |
| UI | `app/frontend/pages/DetectVideo.jsx` | image/video upload, model table, Grad-CAM, forensics, lip-sync, report download |
| Calibration | `src/calibration/report.py` | ECE / Brier / NLL + temperature scaling (illustrative) |
| Compression smoke test | `scripts/compression_smoke_test.py` | CRF 23/40 re-encode table |
| Demo runner | `scripts/run_demo.py` | Runs both clips, writes `results/demo/summary.json` + PDFs |
| Tests | `tests/` | 58 passing tests |

Measured on the 4-core demo laptop with the default analyzer settings
(`DFDETECT_SPS=0.3`, 8–24 frames, `DFDETECT_GRADCAM_K=2`, B7 at 380 px):

| Clip | Duration | Frames | Runtime |
|---|---:|---:|---:|
| `data/test/real/01__walk_down_hall_angry.mp4` | 15 s | 8 | 68 s |
| `data/test/fake/01_02__walk_down_hall_angry__YVGY8LOK.mp4` | 9 s | 8 | 75 s |
| looped real clip | 30 s | 10 | 39 s |

The 30 s measurement used `-stream_loop` on the real clip and the default
settings above, so it satisfies the ≤ 2 minute target. Runtimes vary with CPU
load; lower `DFDETECT_GRADCAM_K`, `DFDETECT_SPS` or set
`DFDETECT_INPUT_SIZE=299` on slower hardware.

Remaining work is evaluation and writing, not new features: record the final
per-clip outputs and runtime, fill the report/paper sections, and record a
backup demo video. The demo settings from section 12 are now the defaults for
the analyzer (`DFDETECT_SPS=0.3`, min 8, max 24 frames).

