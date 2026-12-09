"""Run the demo clips end-to-end and record verdicts, runtime and reports.

Usage:
    .venv/bin/python -m scripts.run_demo
    .venv/bin/python -m scripts.run_demo --input data/test --out results/demo
    DFDETECT_SPS=0.3 DFDETECT_GRADCAM_K=1 .venv/bin/python -m scripts.run_demo

For every clip under ``data/test/real`` and ``data/test/fake`` this writes:

* ``<out>/<split>/<clip>/analysis.json`` — lean analysis (artifacts kept,
  base64 frame/Grad-CAM blobs dropped),
* ``<out>/<split>/<clip>/report.pdf`` — the forensic PDF report,
* ``<out>/summary.json`` — one row per clip for the dissertation table.

The clip labels (real/fake) are directory names only.  They are demo clips,
not an evaluation set; do not report these numbers as accuracy.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

from src.inference.analyze import MediaAnalyzer
from src.report.pdf import build_pdf
from src.utils.io import list_videos, save_json
from src.utils.logging import get_logger

logger = get_logger("dfdetect.demo")


def _lean(analysis: dict) -> dict:
    lean = copy.deepcopy(analysis)
    lean["frames"] = []
    for item in lean.get("gradcam", []):
        item["image_b64"] = None
    return lean


def main() -> None:
    parser = argparse.ArgumentParser(description="Run demo clips through the full pipeline")
    parser.add_argument("--input", default="data/test", help="folder containing real/ and fake/")
    parser.add_argument("--out", default="results/demo")
    parser.add_argument("--models", default=None, help="comma-separated model names")
    parser.add_argument("--no-gradcam", action="store_true")
    parser.add_argument("--no-lipsync", action="store_true")
    args = parser.parse_args()

    root = Path(args.input)
    out_root = Path(args.out)
    clips: list[tuple[str, Path]] = []
    for split in ("real", "fake"):
        folder = root / split
        if folder.is_dir():
            clips.extend((split, folder / name) for name in list_videos(folder))
    if not clips:
        raise SystemExit(f"No clips found under {root}")

    analyzer = MediaAnalyzer.from_pretrained(models=args.models)
    logger.info("Models: %s", [a.name for a in analyzer.adapters])

    rows = []
    for split, clip in clips:
        save_dir = out_root / split / clip.stem
        started = time.time()
        result = analyzer.analyze(
            clip,
            save_dir=save_dir,
            include_gradcam=not args.no_gradcam,
            include_lipsync=not args.no_lipsync,
        )
        elapsed = time.time() - started
        save_json(_lean(result), save_dir / "analysis.json")
        report = build_pdf(result, save_dir / "report.pdf")
        row = {
            "split": split,
            "clip": clip.name,
            "label": result.get("label"),
            "confidence": result.get("confidence"),
            "fake_probability": result.get("video_probability"),
            "models": {m["name"]: m.get("fake_probability") for m in result.get("models", [])},
            "forensics": (result.get("forensics") or {}).get("summary", {}).get("overall"),
            "lipsync": (result.get("lipsync") or {}).get("status"),
            "runtime_seconds": round(elapsed, 2),
            "analysis_json": str(save_dir / "analysis.json"),
            "report_pdf": str(report),
        }
        rows.append(row)
        logger.info(
            "%-36s -> %-8s %.1f%% (%s) in %.1fs",
            clip.name,
            row["label"],
            row["confidence"] or 0,
            row["forensics"],
            elapsed,
        )

    summary_path = save_json(
        {
            "note": "Demo clips only; not an accuracy evaluation.",
            "clips": rows,
        },
        out_root / "summary.json",
    )
    print(json.dumps(rows, indent=2))
    print(f"\nWrote {summary_path}")


if __name__ == "__main__":
    main()
