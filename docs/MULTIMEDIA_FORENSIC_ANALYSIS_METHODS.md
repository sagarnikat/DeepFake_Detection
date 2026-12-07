# Non-ML Multimedia Forensic Analysis Methods

> **Purpose:** classical (non-machine-learning) forensic checks that can run alongside the
> CNN deepfake detector. They are cheap, fast, explainable, and work without training data.
>
> **Companion document:** `docs/PRETRAINED_MODELS_RESEARCH.md`
>
> **Scope:** images, video, audio, containers/metadata.
>
> **Note on "no ML":** these methods use signal processing, statistics, cryptography, classical
> computer vision (SIFT/ORB, optical flow) and metadata parsing. None require a trained neural
> network. Some classical detectors (e.g. dlib face landmarks) are ML-based and are excluded.

---

## 1. Why add non-ML forensics

A deepfake classifier answers one question: "does this face look manipulated?" It does not answer:

- Was the file renamed from `.mp4` to `.jpg`?
- Was the image re-saved in Photoshop?
- Was a region spliced or copied?
- Was the video re-encoded or frame-duplicated?
- Is the metadata consistent with the claimed device/time?
- Is the audio track edited or re-compressed?

Non-ML checks provide **independent evidence**, are easy to explain in a viva, and can be shown
as a "forensic report" panel in the UI. They also expose **failure modes** of the neural model
(e.g., social-media re-encoding destroys many signals).

These methods are **indicators, not proof**. Each one has false positives and can be defeated by
re-encoding, screenshots, or deliberate anti-forensics. Always combine signals and state
confidence.

---

## 2. Taxonomy

```text
Non-ML multimedia forensics
├── 1. Container & metadata
│   ├── extension vs magic bytes / MIME
│   ├── EXIF / XMP / IPTC / ICC
│   ├── thumbnails and embedded resources
│   ├── video container atoms, encoder strings, timestamps
│   └── C2PA / Content Credentials (cryptographic provenance)
├── 2. JPEG / image compression
│   ├── quantization tables and quality estimation
│   ├── double JPEG compression
│   ├── Error Level Analysis (ELA)
│   ├── JPEG ghost maps
│   ├── 8×8 block-grid misalignment
│   └── DCT coefficient statistics (Benford, histograms)
├── 3. Sensor / noise
│   ├── PRNU camera fingerprint
│   ├── noise residual inconsistency
│   └── CFA demosaicing artifacts
├── 4. Geometry & resampling
│   ├── resampling / interpolation detection
│   ├── rotation / scale estimation
│   └── copy-move detection (SIFT/ORB, block matching)
├── 5. Physics & consistency
│   ├── lighting direction
│   ├── shadow geometry
│   ├── eye catchlight / specular highlights
│   ├── perspective / vanishing points
│   └── color / white-balance consistency
├── 6. Frequency domain
│   ├── FFT / power spectrum peaks
│   ├── DCT / DWT statistics
│   └── high-pass residual / spectral residual
├── 7. Video temporal
│   ├── frame duplication / drop
│   ├── temporal flicker / brightness
│   ├── optical-flow inconsistency
│   ├── GOP / I-frame / QP structure
│   ├── motion-vector analysis
│   └── double compression history
├── 8. Audio
│   ├── spectrogram inspection
│   ├── ENF (electric network frequency)
│   ├── phase / stereo consistency
│   ├── noise-floor / silence consistency
│   ├── compression history
│   └── audio-energy vs visual-motion correlation
└── 9. Steganography / hidden data
    ├── chi-square LSB test
    ├── RS analysis
    ├── sample-pair analysis
    └── appended / embedded payloads (binwalk, foremost)
```

---

## 3. Container and metadata analysis

### 3.1 Extension analysis (explicitly requested)

**Question:** does the file extension match the actual bytes?

| Check | How | Tool |
|---|---|---|
| Magic bytes / file signature | Compare first bytes against known signatures | `python-magic`, `file`, custom parser |
| MIME sniffing | libmagic content-type vs extension | `python-magic` |
| Double extension | Filename pattern `*.jpg.exe`, `*.mp4.pdf` | `pathlib` |
| Polyglot files | File valid as two formats (e.g. GIF+JS, JPEG+ZIP) | `binwalk`, manual parsers |
| Trailing data | Bytes after end-of-image / end-of-container | `binwalk`, `foremost`, custom parser |
| Embedded files | ZIP/PDF/EXE hidden inside media | `binwalk`, `foremost`, `strings` |

Typical magic bytes:

| Format | Signature |
|---|---|
| JPEG | `FF D8 FF` |
| PNG | `89 50 4E 47 0D 0A 1A 0A` |
| GIF | `47 49 46 38` (`GIF8`) |
| WebP | `52 49 46 46` … `57 45 42 50` (`RIFF....WEBP`) |
| MP4 / MOV | bytes 4–8 = `66 74 79 70` (`ftyp`) |
| AVI | `52 49 46 46` … `41 56 49 20` (`RIFF....AVI `) |
| MKV / WebM | `1A 45 DF A3` (EBML) |
| MP3 | `49 44 33` (`ID3`) or `FF FB`/`FF F3` frame sync |
| WAV | `52 49 46 46` … `57 41 56 45` (`RIFF....WAVE`) |
| PDF | `25 50 44 46` (`%PDF`) |
| ZIP | `50 4B 03 04` (`PK..`) |

What it catches:
- renamed downloads (`video.mp4` actually WebM)
- screenshots saved with wrong extension
- files exported by editors under a misleading name
- polyglot / disguised payloads

Limitations:
- A correct extension says nothing about authenticity.
- Some formats are ambiguous (e.g. raw H.264 vs MP4).

### 3.2 EXIF / XMP / IPTC / ICC

Extract with **ExifTool** (`exiftool -a -G1 -s file`) or Python `exifread`/`piexif`/`Pillow`.

Useful fields:

| Field | Why it matters |
|---|---|
| `Make`, `Model`, `LensModel` | claimed camera/phone |
| `Software` | Photoshop, GIMP, Snapseed, FaceApp, etc. |
| `DateTimeOriginal` vs `CreateDate` vs filesystem mtime | timeline inconsistency |
| `GPSLatitude/Longitude` | location claims |
| `Orientation` | rotation vs pixel content |
| `ExifImageWidth/Height` vs actual | resized after capture |
| `ThumbnailOffset/Length` | embedded thumbnail may show the pre-edit image |
| `XMP-xmpMM:History` | editing steps (Photoshop, Lightroom) |
| `XMP-crs:*` | RAW development settings |
| `ICC_Profile` | colour pipeline / screenshot |
| `MakerNote` | device-specific data; often stripped by editors |

Strong signals:
- `Software = Adobe Photoshop` on an allegedly camera-original photo.
- EXIF thumbnail does **not** match the main image (hash or SSIM).
- `DateTimeOriginal` missing while other camera fields exist.
- MP4 `©too` / encoder string = `Lavf`, `HandBrake`, `x264`, `ffmpeg`.

Reality check:
- Most social platforms strip EXIF entirely. Absence of EXIF is **not** proof of tampering.
- EXIF can be forged trivially (`exiftool -Make=...`).

### 3.3 Video container analysis

`ffprobe -v error -show_format -show_streams -show_chapters input.mp4`

Check:

| Signal | Interpretation |
|---|---|
| `format.format_name` vs extension | container mismatch |
| `format.tags.encoder` / `major_brand` | editing/transcoding chain |
| `creation_time` vs file mtime | timeline mismatch |
| stream duration vs container duration | trimmed / concatenated |
| number of streams (extra audio/data) | added tracks |
| `r_frame_rate` vs `avg_frame_rate` | variable frame rate / re-encode |
| `codec_tag_string` (`avc1`, `hvc1`, `vp09`) | expected codec |
| bitrate spikes / near-constant bitrate | re-encode |
| missing `moov`/`mdat` ordering anomalies | unusual muxer |

Use `hachoir` or `mp4parse` to list atoms (`ftyp`, `moov`, `mdat`, `free`, `udta`). Atom order and
size anomalies can indicate concatenation or post-processing.

### 3.4 C2PA / Content Credentials (cryptographic provenance)

- Standard: <https://c2pa.org/>
- Verifies a signed manifest of capture/edit history.
- Verification is cryptographic, no ML.
- Useful when present (some cameras, Adobe tools), but **absence is common** and not proof.

---

## 4. JPEG and image-compression forensics

### 4.1 Quantization tables and quality estimation

Every JPEG stores quantization tables in `DQT` segments. Read them with `jpegio`, `Pillow`
(`img.quantization`), or `exiftool`.

Signals:

- Tables matching standard libjpeg quality → likely normal export.
- **Non-standard tables** → custom encoder/editor.
- Very high quality (small quantization values) followed by low-quality re-encode → double
  compression.
- Different tables in different regions (rare; requires DCT-level parsing).
- Table mismatch with claimed camera model.

Estimate quality from tables (standard IJG tables scaled by quality factor).

### 4.2 Double JPEG compression (DJPEG)

If an image is JPEG-compressed twice with different quality/quantization, DCT histograms show
periodicity, gaps or "comb" patterns.

Methods:
- Histogram of DCT coefficients (periodicity / missing bins).
- Benford's law on first digits of DCT coefficients.
- Quantization-table mismatch between estimated and stored tables.
- Blocking-artifact periodicity.

Tools: `jpegio` (read DCT coefficients), NumPy/SciPy for histograms, MATLAB reference code from
the Fridrich lab.

Limitations: re-encoding at the same quality, cropping, or resizing can hide it.

### 4.3 Error Level Analysis (ELA)

Algorithm (no ML):

1. Load image.
2. Re-save at a fixed JPEG quality (commonly 90 or 95).
3. Compute absolute difference between original and re-saved image.
4. Amplify (e.g. ×10–×20) and display as a heatmap.

Interpretation:
- Uniformly dark map → image likely saved once at similar quality.
- Bright patches → regions with different compression history (possible splice/retouch).
- Edges always light up; compare regions of similar texture.

Limitations:
- Only meaningful for JPEG inputs (convert PNG/WebP first and state that).
- Highly textured areas give false positives.
- Does not prove manipulation; only flags inconsistency.
- Re-saving the image (including by the tool itself) destroys the signal.

### 4.4 JPEG ghost maps

Re-save the image at a range of qualities (e.g. 60–100). For each, compute the difference. The
quality that minimises the difference estimates the original compression quality; spatial
variation of that minimum ("ghosts") localises differently-compressed regions.

This is a stronger, quantitative cousin of ELA.

### 4.5 Block-artifact grid misalignment

JPEG operates on 8×8 blocks. Compute blockiness for each of the 64 possible grid offsets
(sum of absolute differences across candidate block boundaries). A spliced region often has a
grid shifted relative to the host image.

Also useful for:
- detecting cropping that is not a multiple of 8
- detecting re-compression after a crop

### 4.6 DCT coefficient statistics

- First-digit distribution (Benford) of DCT coefficients.
- Histogram symmetry / periodicity.
- AC coefficient energy distribution.
- Quantization index histogram.

Deviations can indicate double compression, splicing, or synthetic generation (some GANs leave
characteristic DCT statistics).

### 4.7 PNG / WebP / HEIC specifics

- PNG: `tEXt`, `iTXt`, `zTXt`, `pHYs`, `iCCP`, `eXIf` chunks; chunk order anomalies.
  - `IDAT` chunk count and zlib compression level can hint at the encoder.
  - Multiple `IDAT` chunks with odd sizes can indicate stitching.
- WebP: `RIFF` chunks (`VP8 `, `VP8L`, `VP8X`, `EXIF`, `XMP`).
- HEIC: `ftyp` brand (`heic`, `heix`, `mif1`), multiple image items.

### 4.8 Image hashing / near-duplicate matching (optional)

- Perceptual hashes (pHash, dHash, wHash) to find re-used or near-duplicate images.
- Cryptographic hashes (SHA-256) for exact-match lookup.
- No ML required. Useful to detect recycled profile photos or dataset leakage.

---

## 5. Sensor and noise forensics

### 5.1 PRNU (Photo Response Non-Uniformity)

Each camera sensor has a stable noise pattern. Estimate a fingerprint from multiple images of the
same camera, then correlate the noise residual of a questioned image with the fingerprint.

Steps:
1. Denoise image (wavelet / Gaussian) and subtract → noise residual.
2. Remove CFA/demosaicing artifacts.
3. Normalised cross-correlation with camera fingerprint.
4. High correlation → likely same camera; low → different source or heavy processing.

Limitations:
- Needs reference images from the claimed camera.
- Destroyed by resizing, strong denoising, heavy compression, screenshots, social media.
- Not practical for a generic web upload; useful for a controlled dataset experiment.

### 5.2 Noise-residual inconsistency

Split the image into blocks; estimate local noise variance. Spliced regions often have different
noise levels from the host.

Simple implementation:
- High-pass filter (e.g. median or wavelet denoise).
- Compute local standard deviation map.
- Flag blocks whose noise level deviates from neighbours.

### 5.3 CFA / demosaicing artifacts

Most cameras use a colour filter array and demosaicing, leaving periodic correlations between
neighbouring pixels. Spliced or synthetic regions may lack these correlations.

Detection: variance of the second derivative, periodic peaks in the Fourier domain, or
correlation maps per channel.

---

## 6. Geometry and resampling forensics

### 6.1 Resampling / interpolation detection

Scaling and rotation introduce periodic correlations. Popescu & Farid's method estimates a
probability map of each pixel being interpolated (EM algorithm over a linear predictor).

Simple proxies:
- FFT of the second derivative → periodic peaks.
- Autocorrelation of high-pass residual.
- Histogram gaps from repeated scaling.

### 6.2 Rotation / scale estimation

Estimate the resampling factor from the periodicity of the interpolation artifacts. Useful to
check whether a face was resized/pasted into a different-resolution image.

### 6.3 Copy-move detection

Detect duplicated regions inside the same image.

Classical approaches:
- **Keypoint matching:** SIFT/ORB + descriptor matching + clustering (OpenCV, no ML).
- **Block matching:** divide into overlapping blocks, compare DCT/feature vectors, find
  near-duplicate pairs at different locations.
- **Autocorrelation:** peaks in the autocorrelation of the image indicate repeating structure.

Post-processing: filter matches by geometric consistency, ignore uniform regions.

Limitations: fails on uniform textures; can miss rotated/scaled copies unless handled.

### 6.4 Splicing localisation via compression/noise inconsistency

Combine:
- block-grid misalignment
- local noise variance
- local JPEG quality estimate
- ELA/ghost maps

Fuse into a single heatmap. No ML needed (simple thresholding / averaging).

---

## 7. Physics and consistency forensics

### 7.1 Lighting direction

Estimate the dominant light direction from Lambertian shading over the face/object. Compare the
estimated direction on the face vs the background or between two faces.

Classical implementation:
- Fit a low-order spherical-harmonic or Lambertian model to pixel intensities.
- Estimate light direction per region.
- Flag large angular disagreement.

### 7.2 Shadow geometry

Check whether shadows agree with the claimed light direction and with object geometry
(vanishing points, contact shadows).

### 7.3 Eye catchlight / specular highlights

In real portraits, the two eyes usually show consistent catchlights (same shape/position relative
to the pupil). Inconsistent catchlights suggest compositing.

Classical: threshold bright regions inside the eye, compare shape, orientation and relative
position. No ML required (manual eye ROI or classical eye detection).

### 7.4 Perspective / vanishing points

Estimate vanishing points from straight lines (Hough transform). Check consistency of the face
scale and orientation with the scene.

### 7.5 Colour / white-balance consistency

- Estimate illuminant colour (grey-world, white-patch, shades-of-grey).
- Compare illuminant estimates for face vs background.
- Large mismatch → possible splice or different capture conditions.

### 7.6 Face geometry checks (non-ML proxies)

- Inter-ocular distance vs face width ratio.
- Symmetry of landmarks (if using classical detectors).
- Skin-texture frequency statistics.
- Edge sharpness at face boundary (compositing often leaves a sharpness/blur mismatch).

Caveat: many landmark detectors (dlib, MediaPipe) are ML-based. If the requirement is strictly
no ML, use manual ROIs or simple image-processing heuristics.

---

## 8. Frequency-domain analysis

### 8.1 FFT / power spectrum

Compute the 2-D FFT of the high-pass residual and inspect the power spectrum.

Look for:
- periodic peaks from GAN upsampling (e.g. 2×, 4× grid)
- checkerboard artifacts
- unusual high-frequency energy
- spectral gaps from resizing

Visualise the log-magnitude spectrum and the azimuthal average (radial profile).

Limitations:
- JPEG compression and resizing attenuate these artifacts.
- Real images can also show periodic peaks (sensor, demosaicing).

### 8.2 DCT / DWT statistics

- DCT coefficient histograms.
- Wavelet sub-band energy ratios.
- Noise variance per sub-band.

### 8.3 High-pass / spectral residual

- High-pass residual (image minus blurred image) → local noise/edges.
- Spectral residual saliency (Hou & Zhang) → anomaly map, no ML.

---

## 9. Video temporal forensics

### 9.1 Frame duplication / drop detection

- Hash each frame (pHash/dHash) and find consecutive identical frames.
- Compute SSIM or mean absolute difference between consecutive frames.
- Long runs of zero motion in a talking-head video are suspicious.
- Frame drops show as irregular timestamp gaps (`ffprobe -show_frames`).

### 9.2 Temporal flicker / brightness inconsistency

- Track mean brightness, contrast, colour histograms per frame.
- Sudden jumps or periodic flicker can indicate frame-level manipulation or splicing.

### 9.3 Optical-flow inconsistency

- Compute dense optical flow (Farnebäck, classical OpenCV).
- Check smoothness and consistency around the face.
- Warping artifacts often produce abnormal flow around the face boundary.

### 9.4 GOP / I-frame / QP structure

Use `ffprobe -show_frames -select_streams v:0`:

- `pict_type` (I/P/B) and `key_frame`.
- `qp` (quantization parameter) per frame/macroblock.
- GOP length regularity.
- Sudden QP changes → re-encode or splice.
- Unusual I-frame density → editing/transcoding.

### 9.5 Motion vectors

Export motion vectors with:

```bash
ffmpeg -flags2 +export_mvs -i input.mp4 -vf codecview=mv=pf+bf+bb -f null -
```

Or parse them with `ffprobe`/`ffmpeg` side data. Inconsistent motion inside the face region vs the
background can indicate compositing.

### 9.6 Double compression history

- Re-encode detection via GOP/bitrate/QP anomalies.
- Blockiness in the spatial domain.
- P-frame residual statistics.

### 9.7 Audio-video sync (model-free proxy)

- Extract audio energy envelope and visual motion energy (frame difference in the mouth ROI).
- Cross-correlate the two envelopes; a large lag or low correlation suggests dubbing/lip-sync
  manipulation.
- A stricter version needs lip landmarks (often ML); the energy proxy is fully classical.

---

## 10. Audio forensics

### 10.1 Spectrogram inspection

- STFT spectrogram (librosa / scipy).
- Look for spectral holes, cut-offs, unnatural harmonics, vocoder artifacts.
- Check sample rate, bit depth, channel count.

### 10.2 ENF (Electric Network Frequency)

The 50/60 Hz mains hum is embedded in many recordings. Extract the ENF signal and compare with a
reference database to estimate recording time/location, or check continuity across an edited
file.

Limitations: needs a continuous recording and a reference ENF database; often absent in
post-produced audio.

### 10.3 Phase / stereo consistency

- Inter-channel phase and correlation.
- Sudden phase changes → edits or channel replacement.

### 10.4 Noise floor / silence consistency

- Estimate noise floor in silent regions.
- Inconsistent noise floor between segments → concatenation or noise gating.

### 10.5 Compression history

- MP3/AAC spectral cut-off frequency indicates bitrate.
- Double compression leaves characteristic spectral holes.
- Re-encoding at a different bitrate than the container claims is suspicious.

### 10.6 Audio tampering checks

- Waveform discontinuity at splice points.
- Click/pop detection.
- DC offset changes.
- Room impulse response inconsistency (harder; needs reference).

---

## 11. Steganography and hidden-data checks (optional)

| Method | Detects | Tool |
|---|---|---|
| Chi-square LSB test | sequential LSB embedding | custom NumPy |
| RS analysis | LSB replacement | custom NumPy |
| Sample-pair analysis | LSB matching | custom NumPy |
| Histogram pair analysis | steganographic embedding | custom NumPy |
| `binwalk` / `foremost` | appended/embedded files | CLI tools |
| `strings` | hidden text/URLs | CLI |
| Entropy analysis | encrypted/compressed payloads | custom |

These are related to "tampering of data" but are usually out of scope for a deepfake project.
Mention them as optional checks in the forensic report.

---

## 12. Practical method comparison

| Method | Detects | Input | Output | Cost | Explainability | Survives re-encode? |
|---|---|---|---|---|---|---|
| Extension / magic bytes | renamed/disguised files | any | pass/fail + detected type | very low | high | yes |
| EXIF / XMP | editing software, timeline, device | image/video | field table + flags | very low | high | no (often stripped) |
| Thumbnail match | pre-edit image | JPEG | similarity score | low | high | no |
| Quantization tables | encoder/editor, quality | JPEG | table + estimate | low | high | partial |
| Double JPEG | re-compression | JPEG | score/heatmap | medium | medium | partial |
| ELA | local compression inconsistency | JPEG | heatmap | very low | high | no |
| JPEG ghost | original quality + regions | JPEG | quality estimate + map | medium | medium | no |
| Block-grid misalignment | splice/crop | JPEG | offset map | low | medium | partial |
| DCT histogram / Benford | double compression | JPEG | statistic | medium | medium | partial |
| PRNU | camera source | images + reference | correlation | high | medium | no |
| Noise inconsistency | splice | image/video | heatmap | low | medium | partial |
| CFA artifacts | camera vs synthetic | image | score | medium | medium | no |
| Resampling detection | resize/rotate | image | probability map | medium | medium | partial |
| Copy-move (SIFT/ORB) | duplicated regions | image | matched regions | medium | high | partial |
| Lighting direction | compositing | image/video | direction comparison | medium | high | partial |
| Eye catchlight | compositing | face image | consistency score | low | high | partial |
| Colour/illuminant | splice | image/video | mismatch score | low | high | partial |
| FFT spectrum | GAN fingerprints | image/video | spectrum/peaks | low | medium | no |
| Frame duplication | static/frozen video | video | duplicate runs | low | high | partial |
| Temporal flicker | frame edits | video | time series | low | high | partial |
| Optical flow | warping artifacts | video | flow map | medium | medium | partial |
| GOP/QP structure | re-encode/splice | video | frame table | low | high | partial |
| Motion vectors | local inconsistency | video | vector map | medium | medium | partial |
| Spectrogram | vocoder/edits | audio | spectrogram | low | high | partial |
| ENF | recording time/location | audio | ENF trace | high | medium | no |
| Noise floor | concatenation | audio | level track | low | high | partial |
| Compression history (audio) | bitrate/re-encode | audio | cut-off estimate | low | high | partial |
| Audio-visual sync | dubbing/lip-sync | video+audio | correlation/lag | low | high | partial |
| C2PA verification | signed provenance | any | valid/invalid | low | high | yes |
| Perceptual hash | recycled/near-duplicate | any | distance | very low | high | partial |

---

## 13. Recommended "minimum viable forensic suite" for this project

These are cheap, fully non-ML, and easy to expose in the Flask/React UI:

1. **File-type / extension check** — magic bytes, MIME, double extension.
2. **Metadata report** — EXIF/XMP/ffprobe fields, editing-software flags, timeline checks.
3. **JPEG quantization table + quality estimate**.
4. **ELA heatmap** (for JPEG inputs).
5. **JPEG ghost / double-compression score** (optional, medium effort).
6. **8×8 block-grid misalignment map** (optional).
7. **FFT / high-pass residual spectrum** — GAN artifact visual.
8. **Video frame-duplication and flicker timeline**.
9. **Container / codec / GOP summary** for video.
10. **Audio spectrogram + noise-floor summary** if an audio track exists.
11. **Audio-visual energy correlation** as a cheap lip-sync proxy.

Design each as an independent "signal" with:

```json
{
  "name": "ela",
  "status": "ok | warn | fail | unsupported",
  "score": 0.0,
  "details": {},
  "artifacts": ["path/to/heatmap.png"]
}
```

Then the final report can show `CNN verdict + signal list + explanation`, which is exactly the
"explainable" part of the project.

---

## 14. Suggested module layout

```text
src/forensics/
├── __init__.py
├── container.py      # magic bytes, MIME, extension, polyglot, trailing data
├── metadata.py       # EXIF/XMP/IPTC, thumbnails, video ffprobe fields
├── jpeg.py           # quantization tables, quality, double JPEG, DCT stats
├── ela.py            # ELA + JPEG ghost
├── blocks.py         # 8x8 grid misalignment, blockiness
├── noise.py          # noise residual, PRNU (optional), CFA
├── resample.py       # resampling detection, rotation/scale
├── copymove.py       # SIFT/ORB + block matching
├── physics.py        # lighting, catchlight, colour consistency
├── frequency.py      # FFT, DCT/DWT, high-pass
├── video.py          # frame duplication, flicker, optical flow, GOP/QP
├── audio.py          # spectrogram, ENF (optional), noise floor, sync
└── report.py         # fuse signals into JSON/HTML/PDF
```

Dependencies (all non-ML):

```text
Pillow, numpy, scipy, opencv-contrib-python, PyWavelets,
jpegio, exifread, piexif, python-magic, hachoir,
imagehash, librosa, soundfile, ffmpeg/ffprobe (system),
exiftool (system), binwalk/foremost (system, optional)
```

---

## 15. Integration notes for the existing app

- Add a `POST /analyze/forensics` endpoint that accepts the same upload as `/predict`.
- Run the forensic suite in parallel with the CNN inference.
- Return a single JSON with `media_info`, `signals`, `artifacts`, and the CNN verdict.
- Generate downloadable heatmaps (ELA, FFT, block grid) as PNGs.
- In React, add a "Forensic details" tab next to the verdict and suspicious frames.
- Keep each signal's status explicit (`ok`, `warn`, `fail`, `unsupported`) so the UI can explain
  *why* a file is flagged.
- Do not let a single signal override the CNN; present them as corroborating evidence.

Suggested response shape:

```json
{
  "verdict": "FAKE",
  "confidence": 0.97,
  "model": "dfdc_effnet_b7",
  "signals": [
    {"name": "extension", "status": "ok", "details": {"extension": ".mp4", "detected": "mp4"}},
    {"name": "metadata", "status": "warn", "details": {"encoder": "Lavf58.76.100"}},
    {"name": "frame_duplication", "status": "warn", "details": {"max_run": 14}},
    {"name": "ela", "status": "unsupported", "details": {"reason": "video input"}}
  ],
  "artifacts": ["/static/forensics/fft.png"],
  "reasons": ["Temporal flicker detected", "Encoder metadata suggests re-encoding"]
}
```

---

## 16. Limitations and anti-forensics

- **Social-media re-encoding** destroys most compression/noise signals.
- **Screenshots** remove EXIF and resample the image.
- **Strong denoising / resizing** defeats PRNU and CFA checks.
- **Adversarial editing** can deliberately normalise block grids, noise and metadata.
- **No single method is proof.** State confidence and combine signals.
- **Privacy:** metadata may contain GPS and identities; handle uploads responsibly and document
  retention.
- **Legal:** forensic findings are indicators for a report, not court-grade evidence unless the
  full chain of custody is maintained.

---

## 17. References and further reading

- Farid, H. *Image Forgery Detection* (IEEE Signal Processing Magazine, 2009).
- Farid, H. *Error Level Analysis* — popularised in JPEG forensic literature.
- Popescu, A. C., & Farid, H. *Exposing Digital Forgeries by Detecting Traces of Resampling*
  (IEEE TSP, 2005).
- Fridrich, J., & Pevný, T. *Detection of Double-Compression in JPEG Images* (IEEE TIFS, 2007).
- Lukáš, J., Fridrich, J., & Goljan, M. *Detecting Digital Image Forgeries Using Sensor Pattern
  Noise* (SPIE, 2006).
- Amerini, I. et al. *A SIFT-Based Forensic Method for Copy-Move Attack Detection* (IEEE TIFS,
  2011).
- Fu, D., Shi, Y. Q., & Su, W. *A Generalized Benford's Law for JPEG Coefficients* (2007).
- Hou, X., & Zhang, L. *Saliency Detection: A Spectral Residual Approach* (CVPR 2007).
- C2PA specification — <https://c2pa.org/specifications/>
- ExifTool documentation — <https://exiftool.org/>
- FFmpeg/ffprobe documentation — <https://ffmpeg.org/ffprobe.html>
- OpenCV feature matching (SIFT/ORB) — <https://docs.opencv.org/>
