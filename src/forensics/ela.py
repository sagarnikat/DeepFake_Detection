"""Error Level Analysis (ELA).

ELA re-saves an image at a known JPEG quality and measures the absolute
difference.  Regions that were spliced/re-saved often show a different error
level.  It is a *visual aid*, not proof: strong edges, text and repeated JPEG
compression also produce high error levels.

For videos, ELA is computed only on a few sampled keyframes and labelled
"keyframe ELA" — never as full-video ELA.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.forensics.common import media_type_from_path, signal
from src.preprocessing.frame_sampler import VideoReader
from src.utils.io import ensure_dir
from src.utils.logging import get_logger

logger = get_logger("dfdetect.forensics.ela")


def ela_array(image_bgr: np.ndarray, quality: int = 90, scale: int = 15) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return ``(heatmap_bgr, amplified_gray, metrics)`` for one image."""
    ok, encoded = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise ValueError("JPEG re-encoding failed")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    diff = cv2.absdiff(image_bgr, decoded)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    amplified = np.clip(gray.astype(np.int32) * scale, 0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(amplified, cv2.COLORMAP_JET)

    metrics = {
        "quality": quality,
        "amplification": scale,
        "mean_abs_diff": round(float(gray.mean()), 3),
        "p95_abs_diff": round(float(np.percentile(gray, 95)), 3),
        "p99_abs_diff": round(float(np.percentile(gray, 99)), 3),
        "max_abs_diff": int(gray.max()),
        "hotspot_fraction": round(float((gray > 40).mean()), 4),
    }
    return heatmap, amplified, metrics


def _ela_status(metrics: dict) -> tuple[str, str]:
    suspicious = metrics["p99_abs_diff"] > 80 or (
        metrics["hotspot_fraction"] > 0.08 and metrics["mean_abs_diff"] > 8
    )
    if suspicious:
        return "warn", "ELA shows concentrated high-error regions; inspect the heatmap."
    return "ok", "ELA error levels are broadly uniform."


def ela_image(path: str | Path, artifacts_dir: str | Path | None = None) -> dict:
    path = Path(path)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return signal("ela", "unsupported", "Image could not be decoded.")
    try:
        heatmap, amplified, metrics = ela_array(image)
    except Exception as exc:
        return signal("ela", "unsupported", f"ELA failed: {exc}")

    artifacts = {}
    if artifacts_dir is not None:
        out = ensure_dir(artifacts_dir)
        heat_path = out / f"ela_{path.stem}.png"
        gray_path = out / f"ela_{path.stem}_gray.png"
        cv2.imwrite(str(heat_path), heatmap)
        cv2.imwrite(str(gray_path), amplified)
        artifacts = {"heatmap": str(heat_path), "amplified": str(gray_path)}

    if path.suffix.lower() not in {".jpg", ".jpeg", ".jpe"}:
        return signal(
            "ela",
            "unsupported",
            "ELA is only meaningful for JPEG sources; computed for reference only.",
            {**metrics, "source_format": path.suffix.lower()},
            artifacts,
        )
    status, summary = _ela_status(metrics)
    return signal("ela", status, summary, metrics, artifacts)


def ela_video(path: str | Path, artifacts_dir: str | Path | None = None, max_frames: int = 3) -> dict:
    reader = VideoReader(verbose=False)
    result = reader.read_frames(path, num_frames=max_frames)
    if result is None:
        return signal("ela", "unsupported", "Video could not be decoded for keyframe ELA.")
    frames, idxs = result
    out = ensure_dir(artifacts_dir) if artifacts_dir is not None else None
    artifacts = {}
    per_frame = []
    for frame, idx in zip(frames, idxs):
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        try:
            heatmap, amplified, metrics = ela_array(bgr)
        except Exception:
            continue
        key = f"frame_{int(idx):06d}"
        if out is not None:
            heat_path = out / f"ela_keyframe_{key}.png"
            cv2.imwrite(str(heat_path), heatmap)
            artifacts[key] = str(heat_path)
        per_frame.append({"frame_idx": int(idx), **metrics})
    if not per_frame:
        return signal("ela", "unsupported", "No keyframes could be analysed.")

    mean_p99 = float(np.mean([m["p99_abs_diff"] for m in per_frame]))
    worst_hotspot = max(m["hotspot_fraction"] for m in per_frame)
    suspicious = mean_p99 > 80 or (worst_hotspot > 0.08)
    status = "warn" if suspicious else "ok"
    summary = (
        "Keyframe ELA shows concentrated high-error regions; inspect the heatmaps."
        if suspicious
        else "Keyframe ELA error levels are broadly uniform."
    )
    return signal(
        "ela",
        status,
        summary,
        {
            "scope": "keyframes_only",
            "frames_analysed": len(per_frame),
            "mean_p99_abs_diff": round(mean_p99, 3),
            "worst_hotspot_fraction": round(worst_hotspot, 4),
            "per_frame": per_frame,
        },
        artifacts,
    )


def ela_signal(path: str | Path, media_type: str | None = None, artifacts_dir: str | Path | None = None) -> dict:
    media_type = media_type or media_type_from_path(path)
    if media_type == "video":
        return ela_video(path, artifacts_dir=artifacts_dir)
    if media_type == "image":
        return ela_image(path, artifacts_dir=artifacts_dir)
    return signal("ela", "unsupported", "Unsupported media type.")
