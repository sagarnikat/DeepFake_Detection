"""Compression smoke test (Week 6).

Re-encodes each demo clip at CRF 23 and CRF 40 and reports verdict changes.
This measures robustness only on the four demo clips — it is not a substitute
for a full dataset evaluation.

Usage:
    python -m scripts.compression_smoke_test --input data/test --out results/tables/compression.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from src.inference.analyze import MediaAnalyzer
from src.utils.io import list_videos, save_json
from src.utils.logging import get_logger

logger = get_logger("dfdetect.compression")


def reencode(src: Path, dst: Path, crf: int) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    cmd = [
        ffmpeg, "-v", "error", "-y", "-i", str(src),
        "-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast",
        "-c:a", "aac", "-b:a", "96k", str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        logger.warning("ffmpeg re-encode failed for %s: %s", src, proc.stderr[:300])
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="CRF 23/40 compression smoke test")
    parser.add_argument("--input", default="data/test")
    parser.add_argument("--out", default="results/tables/compression.json")
    parser.add_argument("--models", default=None, help="comma-separated model names")
    args = parser.parse_args()

    clips = []
    for sub in ("real", "fake"):
        folder = Path(args.input) / sub
        if folder.is_dir():
            for name in list_videos(folder):
                clips.append((sub, folder / name))
    if not clips:
        raise SystemExit(f"No clips found under {args.input}")

    analyzer = MediaAnalyzer.from_pretrained(models=args.models)
    rows = []
    with tempfile.TemporaryDirectory(prefix="dfdetect_crf_") as tmp:
        tmpdir = Path(tmp)
        for label, clip in clips:
            variants = [("original", clip)]
            for crf in (23, 40):
                dst = tmpdir / f"{clip.stem}_crf{crf}.mp4"
                if reencode(clip, dst, crf):
                    variants.append((f"crf{crf}", dst))
            for variant, path in variants:
                result = analyzer.analyze(
                    path, save_dir=None, include_gradcam=False,
                    include_lipsync=False, include_forensics=False,
                )
                rows.append(
                    {
                        "source_label": label,
                        "clip": clip.name,
                        "variant": variant,
                        "verdict": result.get("label"),
                        "confidence": result.get("confidence"),
                        "fake_probability": result.get("video_probability"),
                        "models": {
                            m["name"]: m.get("fake_probability") for m in result.get("models", [])
                        },
                    }
                )
                logger.info("%s / %s -> %s (%.2f)", clip.name, variant, result.get("label"), result.get("confidence", 0))

    save_json({"rows": rows}, args.out)
    print(json.dumps(rows, indent=2))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
