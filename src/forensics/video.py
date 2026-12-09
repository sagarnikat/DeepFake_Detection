"""Video container inspection and frame-duplication analysis.

Uses ``ffprobe`` (bundled with ffmpeg) for container/codec metadata and a
small dHash implementation for near-duplicate frame detection.  No ML.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from src.forensics.common import signal
from src.utils.logging import get_logger

logger = get_logger("dfdetect.forensics.video")


def ffprobe_json(path: str | Path, timeout: int = 30) -> dict:
    """Run ``ffprobe`` and return its JSON output (empty dict on failure)."""
    exe = shutil.which("ffprobe")
    if not exe:
        return {}
    cmd = [
        exe, "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        if proc.returncode != 0:
            logger.warning("ffprobe failed (%s): %s", proc.returncode, proc.stderr.strip()[:200])
            return {}
        return json.loads(proc.stdout or "{}")
    except Exception:
        logger.exception("ffprobe error")
        return {}


def probe_video(path: str | Path) -> dict:
    """Summarise a video container from ffprobe."""
    data = ffprobe_json(path)
    if not data:
        return {"available": False}
    fmt = data.get("format", {}) or {}
    streams = data.get("streams", []) or []
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    v = video_streams[0] if video_streams else {}
    a = audio_streams[0] if audio_streams else {}

    fps = None
    rate = v.get("avg_frame_rate") or v.get("r_frame_rate")
    if rate and "/" in str(rate):
        try:
            num, den = str(rate).split("/", 1)
            fps = float(num) / float(den) if float(den) else None
        except Exception:
            fps = None

    return {
        "available": True,
        "format": fmt.get("format_name"),
        "format_long": fmt.get("format_long_name"),
        "duration_seconds": _to_float(fmt.get("duration")),
        "size_bytes": _to_int(fmt.get("size")),
        "bitrate": _to_int(fmt.get("bit_rate")),
        "video": {
            "codec": v.get("codec_name"),
            "profile": v.get("profile"),
            "width": _to_int(v.get("width")),
            "height": _to_int(v.get("height")),
            "pix_fmt": v.get("pix_fmt"),
            "fps": fps,
            "frames": _to_int(v.get("nb_frames")),
            "bitrate": _to_int(v.get("bit_rate")),
        },
        "audio": {
            "codec": a.get("codec_name"),
            "sample_rate": _to_int(a.get("sample_rate")),
            "channels": _to_int(a.get("channels")),
            "bitrate": _to_int(a.get("bit_rate")),
        } if a else None,
        "has_audio": bool(a),
        "tags": {**fmt.get("tags", {}), **(v.get("tags", {}) or {})},
    }


def _to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def dhash(gray: np.ndarray, hash_size: int = 8) -> int:
    """Return a 64-bit difference hash for a grayscale image."""
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bit)
    return value


def hamming(a: int, b: int) -> int:
    return int(a ^ b).bit_count()


def analyse_frame_duplication(
    path: str | Path,
    max_frames: int = 64,
    threshold: int = 2,
) -> dict:
    """Return duplicate-frame runs based on consecutive dHash distance.

    Frames are read *consecutively* from the middle of the clip.  Sampling
    frames across the whole video would compare unrelated moments and produce
    false "duplicates" whenever the background is static.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"available": False}
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if total <= 0:
        cap.release()
        return {"available": False}
    count = min(max_frames, total)
    start = max(0, (total - count) // 2)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    hashes: list[int] = []
    idxs: list[int] = []
    for i in range(count):
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hashes.append(dhash(gray))
        idxs.append(start + i)
    cap.release()
    if len(hashes) < 3:
        return {"available": False}

    distances = [hamming(hashes[i], hashes[i - 1]) for i in range(1, len(hashes))]
    runs: list[dict] = []
    run_start = None
    for i, dist in enumerate(distances):
        duplicate = dist <= threshold
        if duplicate and run_start is None:
            run_start = i
        if not duplicate and run_start is not None:
            runs.append({"start_frame": idxs[run_start], "end_frame": idxs[i], "frames": i - run_start + 1})
            run_start = None
    if run_start is not None:
        runs.append({"start_frame": idxs[run_start], "end_frame": idxs[-1], "frames": len(distances) - run_start + 1})

    longest = max((r["frames"] for r in runs), default=1)
    dup_fraction = (sum(1 for d in distances if d <= threshold) / len(distances)) if distances else 0.0
    return {
        "available": True,
        "sampled_frames": len(hashes),
        "sampled_start_frame": int(idxs[0]),
        "sampled_end_frame": int(idxs[-1]),
        "fps": round(fps, 3) if fps else None,
        "longest_duplicate_run": int(longest),
        "duplicate_fraction": round(float(dup_fraction), 4),
        "duplicate_runs": runs[:20],
        "mean_hash_distance": round(float(np.mean(distances)), 2) if distances else None,
    }


def video_signal(path: str | Path, max_frames: int = 32) -> list[dict]:
    """Build the ``video_container`` and ``frame_duplication`` signals."""
    path = Path(path)
    probe = probe_video(path)
    if not probe.get("available"):
        return [
            signal("video_container", "unsupported", "ffprobe was not available or could not read the file."),
            signal("frame_duplication", "unsupported", "Video could not be decoded."),
        ]

    tags = probe.get("tags") or {}
    encoder = tags.get("encoder") or tags.get("ENCODER") or tags.get("handler_name")
    creation = tags.get("creation_time") or tags.get("DATE")
    v = probe.get("video") or {}
    details = {
        "format": probe.get("format"),
        "duration_seconds": probe.get("duration_seconds"),
        "bitrate": probe.get("bitrate"),
        "video_codec": v.get("codec"),
        "resolution": f"{v.get('width')}x{v.get('height')}",
        "fps": round(v["fps"], 3) if v.get("fps") else None,
        "frames": v.get("frames"),
        "has_audio": probe.get("has_audio"),
        "audio_codec": (probe.get("audio") or {}).get("codec"),
        "encoder": encoder,
        "creation_time": creation,
    }

    dup = analyse_frame_duplication(path, max_frames=max_frames)
    if not dup.get("available"):
        dup_signal = signal("frame_duplication", "unsupported", "Could not sample frames for duplication analysis.")
    else:
        longest = dup["longest_duplicate_run"]
        warn = longest >= max(4, dup["sampled_frames"] // 6) or dup["duplicate_fraction"] >= 0.35
        dup_signal = signal(
            "frame_duplication",
            "warn" if warn else "ok",
            (
                f"Longest near-duplicate run: {longest} sampled frames "
                f"({dup['duplicate_fraction']*100:.1f}% duplicate pairs)."
            ),
            dup,
        )

    return [
        signal("video_container", "ok", "Container and stream metadata read successfully.", details),
        dup_signal,
    ]
