# Publicly Available Pretrained DeepFake Detection Models — Research Notes

> **Purpose:** catalogue of public, pretrained deepfake / AI-generated media detectors so the
> project does **not** have to train a model from scratch.
>
> **Project:** Explainable Multi-Modal DeepFake Detection System (SPPU final-year major project)
>
> **Compiled:** 6 December 2026
>
> **How this was verified:** GitHub REST API (repos, releases, release assets) and Hugging Face
> Hub API (model metadata, file lists, model cards). Every GitHub release asset listed below was
> read from the live GitHub API, not from memory. Google Drive / Baidu / RecDrive links are
> taken from the official repository READMEs and may require a browser and/or a password.

---

## 1. Executive summary

- The repository **already contains** a public pretrained model:
  `weights/model_v1` = Selim Seferbekov's DFDC EfficientNet-B7 checkpoint
  (`final_111_DeepFakeClassifier_tf_efficientnet_b7_ns_0_36`).
  `scripts/download_weights.sh` can fetch the remaining models of that 7-model ensemble.
  Source: <https://github.com/selimsef/dfdc_deepfake_challenge>
- Therefore the project **does not need to train a CNN from zero** to have a working system.
- Several research-grade, publicly downloadable detectors can be added for comparison,
  cross-dataset evaluation, Grad-CAM, calibration and compression-robustness experiments.
- The strongest single source of pretrained face-forgery detectors is **DeepfakeBench**
  (13 checkpoints, FF++ c23, CC BY-NC 4.0).
- The cleanest licence among research-grade models is **GenD** (MIT, Hugging Face).
- Many high-accuracy Hugging Face ViT checkpoints are **in-domain only** and should not be used
  to claim cross-dataset generalization without testing.

---

## 2. Assets already in this repository

| Asset | What it is | Source | Notes |
|---|---|---|---|
| `weights/model_v1` | DFDC EfficientNet-B7 classifier | <https://github.com/selimsef/dfdc_deepfake_challenge> | Upstream public checkpoint, not trained in this repo |
| `scripts/download_weights.sh` | Downloads the rest of the 7-model DFDC ensemble | same | Run to get the full ensemble |
| `src/inference/predict_video.py` | Frame sampling + ensemble + aggregation | local | Already wired to Flask, Gradio and CLI |
| `src/explainability/gradcam.py` | Grad-CAM implementation | local | Currently wired only through `predict_image` |
| `src/calibration/temperature_scaling.py` | Temperature scaling class | local | Implemented, not yet integrated into inference/eval |

---

## 3. Model zoos (many pretrained detectors in one place)

### 3.1 DeepfakeBench — primary recommendation

- Repo: <https://github.com/SCLBD/DeepfakeBench>
- Paper: *DeepfakeBench: A Comprehensive Benchmark of Deepfake Detection* (NeurIPS 2023 D&B)
- Paper: <https://arxiv.org/abs/2307.01426>
- Pretrained weights release: <https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1>
- **Licence: CC BY-NC 4.0** (non-commercial; fine for a college project, not for a commercial product)
- All listed checkpoints are trained on **FaceForensics++ c23**, frame-level, 256×256 face crops.

Verified release assets (name, size, download count at time of research):

| Checkpoint | Size | Downloads | Notes |
|---|---:|---:|---|
| `xception_best.pth` | 84 MB | 4,687 | Classic Xception baseline; best Grad-CAM candidate |
| `ucf_best.pth` | 179 MB | 2,831 | Strong FF++ + cross-dataset AUC |
| `recce_best.pth` | 183 MB | 1,830 | RECCE robust detector |
| `srm_best.pth` | 212 MB | 1,500 | Noise/frequency artifacts |
| `f3net_best.pth` | 86 MB | 1,776 | Frequency-aware |
| `spsl_best.pth` | 84 MB | 1,953 | Phase-spectrum |
| `core_best.pth` | 84 MB | 1,252 | CORE |
| `ffd_best.pth` | 84 MB | 1,148 | FFD |
| `capsule_best.pth` | 15 MB | 1,165 | Capsule network |
| `cnnaug_best.pth` | 81 MB | 999 | CNN augmentation |
| `effnb4_best.pth` | 68 MB | 2,137 | EfficientNet-B4 |
| `meso4_best.pth` | < 1 MB | 1,239 | Lightweight baseline |
| `meso4Incep_best.pth` | < 1 MB | 1,033 | Lightweight baseline |

Reference FF++ c23 → cross-dataset frame AUC (from DeepfakeBench README):

| Detector | FF++ c23 | Celeb-DF v2 | DFDC |
|---|---:|---:|---:|
| Xception | 0.9637 | 0.7365 | 0.7077 |
| UCF | 0.9705 | 0.7527 | 0.7191 |
| RECCE | 0.9621 | 0.7319 | 0.7133 |
| SRM | 0.9576 | 0.7552 | 0.6995 |
| SPSL | 0.9610 | 0.7650 | 0.7040 |

These numbers are useful for an honest cross-dataset table.

### 3.2 DeepfakeBench-MM — for the Phase 2 stretch goal

- Repo: <https://github.com/SCLBD/DeepfakeBench-MM>
- Paper: <https://arxiv.org/abs/2510.22622>
- Dataset: Mega-MMDF — 100k real + 1.2M forged audiovisual clips, 30 forgery methods,
  22 forgery pipelines.
- Contains `pretrained/README.md` describing required backbone/method weights.
- **Licence: CC BY-NC 4.0**
- Cleanest path if audio-visual / lip-sync fusion is ever added.

---

## 4. Video-level pretrained detectors

These are trained on video clips (temporal information), not single frames. They are the standard
names in cross-dataset deepfake papers.

| Model | Venue | Weights | Code licence | Integration notes |
|---|---|---|---|---|
| **FTCN + TT** | ICCV 2021 | `ftcn_tt.pth` — <https://github.com/yinglinzheng/FTCN/releases/download/weights/ftcn_tt.pth> | No explicit licence (research) | PyTorch, FF++-trained, temporal convolution. Single public `.pth`, moderately easy. |
| **LipForensics** | CVPR 2021 | `lipforensics_ff.pth` via Google Drive link in README — <https://github.com/ahaliassos/LipForensics> | MIT (code) | Needs lip landmarks/crops; excellent compression robustness. |
| **RealForensics** | CVPR 2022 | Several FF++ / LRW checkpoints via Google Drive links — <https://github.com/ahaliassos/RealForensics> | MIT (code) | Strong cross-dataset; heavier setup (stage-2 prober). |
| **AltFreezing** | CVPR 2023 Highlight | RecDrive / Baidu (password `altf`) — <https://github.com/ZhendongWang6/AltFreezing> | MIT (code) | Strong general video detector; manual download only. |
| **VideoMAE FF++ c23** | HF fine-tune | `Vansh180/VideoMae-ffc23-deepfake-detector` — <https://huggingface.co/Vansh180/VideoMae-ffc23-deepfake-detector> | MIT | Easiest to integrate: 16 frames, 224×224, `transformers`. Reported 88.0% acc / 0.836 AUC on FF++ c23 held-out split. |
| **GenD CLIP video variant** | WACV 2026 / HF | `HoopitAI/video-deepfake-detection-GenD_CLIP_L_14_FF` — <https://huggingface.co/HoopitAI/video-deepfake-detection-GenD_CLIP_L_14_FF> | MIT | Frame-level model applied per face crop. Reported video AUROC 94.26%, mAP 93.30%, acc 87.56%. Easy HF loading. |

Fastest to integrate: **VideoMAE** and **HoopitAI GenD CLIP**.
Most academically defensible: **LipForensics**, **RealForensics**, **AltFreezing**, **FTCN**.

---

## 5. Image-level generalizers (modern AI-generated faces)

FF++ and DFDC mainly cover 2018–2019 face-swap methods. Diffusion/GAN face generators need
additional detectors.

| Model | Venue | Weights | Licence | Notes |
|---|---|---|---|---|
| **SBI (Self-Blended Images)** | CVPR 2022 Oral | EfficientNet-B4, FF++ raw + c23; Google Drive links in <https://github.com/mapooon/SelfBlendedImages> | Research (NOASSERTION) | Excellent generalization + compression robustness. |
| **NPR** | CVPR 2024 | `NPR.pth` linked from <https://github.com/chuangchuangtan/NPR-DeepfakeDetection> | No explicit licence | Strong cross-generator generalization (upsampling artifacts). |
| **UniversalFakeDetect (UFD)** | CVPR 2023 | CLIP ViT-L/14 linear probe (`pretrained_weights/fc_weights.pth`); <https://github.com/WisconsinAIVision/UniversalFakeDetect> | MIT | Detects GAN + diffusion images; not face-specific. |
| **CNNDetection** | CVPR 2020 | `blur_jpg_prob0.5.pth`, `blur_jpg_prob0.1.pth` via `weights/download_weights.sh`; <https://github.com/PeterWang512/CNNDetection> | Research (NOASSERTION) | Classic ResNet-50 baseline trained on ProGAN. |
| **GenD (CLIP-L/14, PE-L, DINOv3-L)** | WACV 2026 | <https://huggingface.co/collections/yermandy/gend> | **MIT** | ~304M params, strong cross-benchmark, easy HF `transformers` loading. |
| **AIDE** | ICLR 2025 | Checkpoints released in <https://github.com/shilinyan99/AIDE> | MIT (code) | Hybrid visual + noise experts; evaluated on hard Chameleon benchmark. |
| **Face X-ray** | CVPR 2020 | Code only in public repo; no clear public checkpoint found | GPL-3.0 | Skip if a pretrained checkpoint is required. |

---

## 6. Hugging Face models loadable in minutes

Judge these by whether the model card reports **cross-dataset** results, not only in-domain
accuracy. Several report very high accuracy on random splits that likely contain near-duplicate
frames.

| Model ID | Backbone | Reported performance | Licence | Verdict |
|---|---|---|---|---|
| `yermandy/GenD_CLIP_L_14` | CLIP ViT-L/14 | WACV 2026, cross-benchmark | MIT | Best research-grade HF option |
| `yermandy/GenD_PE_L` | PE-L | WACV 2026 | MIT | Alternative GenD backbone |
| `yermandy/GenD_DINOv3_L` | DINOv3-L | WACV 2026 | MIT | Alternative GenD backbone |
| `HoopitAI/video-deepfake-detection-GenD_CLIP_L_14_FF` | CLIP ViT-L/14 | 94.26% video AUROC | MIT | Video-ready, easy |
| `Vansh180/VideoMae-ffc23-deepfake-detector` | VideoMAE-base | 88.0% acc, 0.836 AUC | MIT | Video-ready, easy |
| `prithivMLmods/open-deepfake-detection` | SigLIP2-base | 94.44% acc (19,999) | Apache-2.0 | In-domain only |
| `prithivMLmods/Deep-Fake-Detector-v2-Model` | ViT-base | 92.12% acc (56,001) | Apache-2.0 | In-domain only |
| `dima806/deepfake_vs_real_image_detection` | ViT | 99.27% acc (76,161) | Apache-2.0 | Likely near-duplicate leakage; verify cross-dataset |
| `Wvolf/ViT_Deepfake_Detection` | ViT | 98.70% acc | Not stated | No licence, weak provenance — avoid |
| `faisalishfaq2005/deepfake-detection-efficientnet-vit` | EfficientViT | FF++/Celeb-DF subset | MIT | Small training set |
| `fabar1/vit-detection-celebdf-deepfake` | ViT | Not documented | Not stated | Skip |

### Audio models (Phase 2 stretch goal only)

| Model ID | Licence | Notes |
|---|---|---|
| `mo-thecreator/Deepfake-audio-detection` | Apache-2.0 | ~29k downloads |
| `MelodyMachine/Deepfake-audio-detection-V2` | Apache-2.0 | ~7.8k downloads |
| `Bisher/wav2vec2_ASV_deepfake_audio_detection` | Apache-2.0 | wav2vec2-based anti-spoofing |

---

## 7. Recommended model selection for this project

Phase 1 commitments: visual CNN classifier, face extraction, Grad-CAM, confidence calibration,
cross-dataset evaluation, compression robustness. Eight weeks remaining.

### Keep
- **DFDC EfficientNet-B7 ensemble** — already working, no training needed. Baseline for
  real-world DFDC-style forgeries.

### Add for academic comparison (cheap, high value)
- **DeepfakeBench Xception** — frame-level, Grad-CAM works naturally, heavily cited baseline.
- **DeepfakeBench UCF** or **RECCE** — stronger FF++ detector, gives a second published number.
- **SBI EfficientNet-B4 (c23)** — compression-robustness and generalization model.
- **NPR** — modern generalizer, cross-generator performance.

### Add one video-level model
- Easiest: **`Vansh180/VideoMae-ffc23-deepfake-detector`** or
  **`HoopitAI/video-deepfake-detection-GenD_CLIP_L_14_FF`**.
- Most defensible: **FTCN** (single public `.pth`) or **LipForensics** (needs landmarks).

### Use for modern fakes
- **GenD (CLIP-L/14)** — MIT, Hugging Face, covers diffusion-era forgeries that FF++ does not.

### Avoid
- Random high-accuracy ViT checkpoints with no licence and no cross-dataset evidence. They will
  not survive a "how does it generalize?" question from a guide or reviewer.

---

## 8. Suggested experiment matrix (no training required)

| Source model | Test on | Purpose |
|---|---|---|
| DFDC B7 (pretrained) | FF++ c23, Celeb-DF v2, DFDC test | Baseline real-world performance |
| DeepfakeBench Xception (FF++ c23) | FF++ c40, Celeb-DF v2 | Cross-dataset + compression |
| DeepfakeBench UCF (FF++ c23) | Celeb-DF v2, DFDC | Stronger published baseline |
| SBI (FF++ c23) | Celeb-DF v2, compressed FF++ | Robustness claim |
| NPR (ProGAN) | FF++, Celeb-DF, diffusion faces | Generalization claim |
| GenD CLIP | FF++, Celeb-DF, DF40 | Modern-generator claim |
| FTCN / VideoMAE | Celeb-DF v2 | Video-level comparison |

Report:
- frame-level AUC and video-level AUC
- ECE before/after temperature scaling
- AUC vs JPEG/CRF compression curve
- Grad-CAM panels for real/fake examples

This gives a complete, publishable Phase 1 without training a network.

---

## 9. Licensing and access warnings

- **DeepfakeBench weights:** CC BY-NC 4.0 — research/non-commercial only.
- **FF++-derived weights** (Xception, SBI, FTCN, LipForensics, AltFreezing): FaceForensics++
  requires a signed academic agreement; weights are public but the underlying data is
  research-only.
- **Celeb-DF v2:** non-commercial research licence.
- **DFDC:** competition data had terms; the Selimsef weights/code are public.
- **GenD:** MIT — cleanest licence in this list.
- **UniversalFakeDetect / CNNDetection:** code MIT / research respectively.
- If publishing or releasing code: do **not** redistribute FF++/Celeb-DF data; redistribute only
  code and download scripts.

---

## 10. Integration plan for this codebase

Add one adapter module that:

1. downloads a checkpoint,
2. wraps it as `predict(face_crop) -> fake_probability`,
3. plugs into the existing `VideoPredictor` frame loop.

Proposed files:

```text
src/models/pretrained_zoo.py      # adapters: DFDC-B7, DeepfakeBench Xception/UCF,
                                  #           SBI, NPR, GenD, VideoMAE
scripts/download_pretrained_models.sh
```

Recommended first additions:

1. `xception_best.pth` from DeepfakeBench (Grad-CAM-friendly).
2. `Vansh180/VideoMae-ffc23-deepfake-detector` (video-level, MIT).
3. `yermandy/GenD_CLIP_L_14` (modern fakes, MIT).

Each adapter should expose logits so that temperature scaling and ECE can be applied uniformly.

### Download commands (verified sources)

```bash
# DeepfakeBench Xception (84 MB)
mkdir -p weights/deepfakebench
curl -L -o weights/deepfakebench/xception_best.pth \
  https://github.com/SCLBD/DeepfakeBench/releases/download/v1.0.1/xception_best.pth

# FTCN + TT
curl -L -o weights/ftcn_tt.pth \
  https://github.com/yinglinzheng/FTCN/releases/download/weights/ftcn_tt.pth

# Hugging Face models (examples)
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("yermandy/GenD_CLIP_L_14", local_dir="weights/gend_clip_l14")
snapshot_download("Vansh180/VideoMae-ffc23-deepfake-detector", local_dir="weights/videomae_ffc23")
PY
```

Manual downloads (browser required):
- LipForensics: Google Drive link in <https://github.com/ahaliassos/LipForensics>
- RealForensics: Google Drive links in <https://github.com/ahaliassos/RealForensics>
- AltFreezing: RecDrive/Baidu, password `altf`
- SBI: Google Drive links in <https://github.com/mapooon/SelfBlendedImages>
- NPR: `NPR.pth` linked in <https://github.com/chuangchuangtan/NPR-DeepfakeDetection>
- UniversalFakeDetect: `pretrained_weights/fc_weights.pth` per repo README

---

## 11. Caveats and open questions

- **Licence compatibility** must be checked before publishing code that bundles weights.
  Prefer MIT (`GenD`, `UFD`, `VideoMAE`, `FTCN` code) for anything public.
- **Face alignment:** DeepfakeBench and SBI expect tightly cropped/aligned faces. The project's
  MTCNN pipeline already produces compatible crops, but each model's expected input size and
  normalisation must be matched.
- **Grad-CAM compatibility:** CNN/ViT/CLIP backbones work; temporal models (FTCN, LipForensics)
  need per-frame or temporal-saliency adaptation.
- **Calibration:** fit temperature on a held-out real/fake split, not the test set. Report ECE
  before/after.
- **Dataset access:** FF++, Celeb-DF, DFDC and FakeAVCeleb all require forms/agreements. Public
  weights do not remove the need for legal dataset access when evaluating.
- **Effort (AIGI detector)** repository appeared unavailable/renamed during research
  (`YZY-stack/Effort-AIGI-Detection` returned 404). Re-check before citing.
- Hugging Face download counts and reported accuracies change over time; re-verify before the
  final report.

---

## 12. Source list

Model zoos / frameworks:
- <https://github.com/SCLBD/DeepfakeBench>
- <https://github.com/SCLBD/DeepfakeBench-MM>

Video-level:
- <https://github.com/yinglinzheng/FTCN>
- <https://github.com/ahaliassos/LipForensics>
- <https://github.com/ahaliassos/RealForensics>
- <https://github.com/ZhendongWang6/AltFreezing>
- <https://huggingface.co/Vansh180/VideoMae-ffc23-deepfake-detector>
- <https://huggingface.co/HoopitAI/video-deepfake-detection-GenD_CLIP_L_14_FF>

Image-level:
- <https://github.com/mapooon/SelfBlendedImages>
- <https://github.com/chuangchuangtan/NPR-DeepfakeDetection>
- <https://github.com/WisconsinAIVision/UniversalFakeDetect>
- <https://github.com/PeterWang512/CNNDetection>
- <https://github.com/yermandy/GenD>
- <https://huggingface.co/collections/yermandy/gend>
- <https://github.com/shilinyan99/AIDE>
- <https://github.com/AlgoHunt/Face-Xray>

Already used by this project:
- <https://github.com/selimsef/dfdc_deepfake_challenge>

Audio (Phase 2):
- <https://huggingface.co/mo-thecreator/Deepfake-audio-detection>
- <https://huggingface.co/MelodyMachine/Deepfake-audio-detection-V2>
- <https://huggingface.co/Bisher/wav2vec2_ASV_deepfake_audio_detection>

---

## 13. Companion document: non-ML multimedia forensic analysis

Deepfake classifiers answer "does this face look manipulated?" They do **not** flag renamed
files, re-saved images, spliced regions, frame duplication, edited audio, or inconsistent
metadata. Those checks need no ML and can run alongside the CNN as independent evidence.

Full details: **`docs/MULTIMEDIA_FORENSIC_ANALYSIS_METHODS.md`**

Summary of the non-ML method families:

| Family | Examples | No ML? |
|---|---|---|
| Container / metadata | extension vs magic bytes, EXIF/XMP, encoder strings, C2PA | ✅ |
| JPEG compression | quantization tables, double JPEG, ELA, JPEG ghost, block grid, DCT/Benford | ✅ |
| Sensor / noise | PRNU, noise residual inconsistency, CFA artifacts | ✅ |
| Geometry | resampling detection, rotation/scale, copy-move (SIFT/ORB) | ✅ |
| Physics | lighting direction, shadows, eye catchlights, colour/illuminant | ✅ |
| Frequency | FFT peaks, DCT/DWT statistics, high-pass residual | ✅ |
| Video temporal | frame duplication, flicker, optical flow, GOP/QP, motion vectors | ✅ |
| Audio | spectrogram, ENF, phase/stereo, noise floor, compression history, A/V sync | ✅ |
| Steganography | chi-square LSB, RS analysis, binwalk/foremost | ✅ |

Minimum viable suite for the UI: file-type/extension check, metadata report, JPEG quantization
+ quality estimate, ELA heatmap, FFT/GAN spectrum, frame-duplication timeline, container/codec
summary, audio spectrogram, and audio-visual energy correlation.

These signals should be returned as structured JSON (`ok` / `warn` / `fail` / `unsupported`) and
presented as corroborating evidence, never as a replacement for the CNN verdict.
