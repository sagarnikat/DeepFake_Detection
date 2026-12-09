# Test videos

Small clips for smoke-testing the full pipeline (face detection →
classification → aggregation → explainability → forensics → lip-sync → PDF).

## Detection set (silent, 1080p)

| Path | Label |
|---|---|
| `real/01__walk_down_hall_angry.mp4` | **REAL** (original DFDC recording) |
| `fake/01_02__walk_down_hall_angry__YVGY8LOK.mp4` | **FAKE** (DFDC manipulated face) |

Both are 24 fps, ~9–16 s, contain multiple faces and **have no audio track**, so
the lip-sync proxy correctly reports `unsupported` for them.

## Lip-sync set (with audio)

| Path | Label | Details |
|---|---|---|
| `lipsync/real/gcyltgbrhb.mp4` | **REAL** | 720×1280, 10 s, 1 face, AAC mono |
| `lipsync/fake/hzxcrumscx.mp4` | **FAKE** | 720×1280, 10 s, 1 face, AAC mono |

These two clips were pulled from **DFDC train part 6** so that the
audio-video path is exercised end to end. They are the same shape and length
but different subjects, and they are *not* a matched pair.

The lip-sync proxy only interprets a lag when the audio/mouth-motion
cross-correlation peak is clearly above the noise floor (peak z ≥ 3). On both
clips it reports `unsupported` ("lip-sync cannot be assessed") rather than a
desync warning.

## Provenance

- Detection set: [angads24/deepfake-video](https://huggingface.co/datasets/angads24/deepfake-video),
  licence **CC-BY-SA-4.0**.
- Lip-sync set: DFDC (`dfdc_train_part_06/dfdc_train_part_6`,
  `gcyltgbrhb.mp4` = REAL, `hzxcrumscx.mp4` = FAKE), mirrored on
  [gonnerthetooner/DFDC](https://huggingface.co/datasets/gonnerthetooner/DFDC).
  DFDC is released by Meta for **non-commercial research**; see the
  [DFDC dataset page](https://www.kaggle.com/c/deepfake-detection-challenge/data)
  for the full terms.
- Filenames use the DFDC naming convention; the `fake/` clip is a
  face-manipulated counterpart of the same recording family.

## Example output

Using the three-model CPU pipeline (`b7,xception,ucf`, demo settings):

```
data/test/real/01__walk_down_hall_angry.mp4              -> REAL 53.13%
data/test/fake/01_02__walk_down_hall_angry__YVGY8LOK.mp4 -> FAKE 84.63%
```

The models can disagree on individual clips (on the real clip above,
Xception/UCF lean FAKE and B7 leans REAL); the ensemble mean is what produces
the final verdict. These clips are smoke tests, **not** an accuracy
evaluation.

## Run them

```bash
# activate first (bash: source .venv/bin/activate · fish: source .venv/bin/activate.fish)
export PYTHONPATH=.

# Full pipeline on the silent detection set
python -m scripts.run_demo            # -> results/demo/summary.json

# Full pipeline on the audio lip-sync set
python -m scripts.run_demo \
  --input data/test/lipsync --out results/demo/lipsync

# Skim the lip-sync section only
python -c "import json;d=json.load(open('results/demo/lipsync/summary.json'));print(json.dumps(d,indent=2))"
```

For a quick ad-hoc check of the proxy on any clip with audio:

```bash
python - <<'PY'
import json
from src.audio.lipsync import analyse_lipsync
print(json.dumps(analyse_lipsync("data/test/lipsync/real/gcyltgbrhb.mp4"), indent=2))
PY
```

Or through the web UI: start `python -m app.server` and
`cd app/frontend && npm run dev`, then upload any of these files.

> `data/` is intended for local data; these clips are small enough to commit if
> you want them shipped with the project. If you prefer to keep the repo light,
> add `data/test/` to `.gitignore`.
