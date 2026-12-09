"""Classical audio-visual sync proxy.

This is **not** a trained lip-sync detector.  It compares two one-dimensional
signals:

* the short-time energy envelope of the audio track, and
* frame-difference energy in the mouth region of the face.

The two envelopes are resampled to a common rate, normalised, and
cross-correlated.  A lag is only interpreted when the correlation peak is
clearly above the noise floor; otherwise the result is reported as
``unsupported`` instead of a desync warning.  A large lag (or low correlation)
is a *warning*, not a verdict.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np

from src.forensics.common import signal
from src.forensics.video import probe_video
from src.preprocessing.face_detector import FaceDetector
from src.preprocessing.frame_sampler import VideoReader
from src.utils.logging import get_logger

logger = get_logger("dfdetect.lipsync")

COMMON_RATE_HZ = 50.0
LAG_WARN_MS = 200.0
CORR_WARN = 0.2
# A lag estimate is only meaningful when the correlation peak stands clearly
# above the background.  Below this z-score the peak is indistinguishable from
# noise, so the proxy must not claim that audio and video are desynchronised.
MIN_PEAK_Z = 3.0


def has_audio(path: str | Path) -> bool:
    probe = probe_video(path)
    return bool(probe.get("available") and probe.get("has_audio"))


def extract_audio(
    video_path: str | Path,
    sample_rate: int = 16000,
    max_seconds: float | None = None,
) -> tuple[np.ndarray, int] | None:
    """Decode the audio track to mono float32 using ffmpeg.

    Returns ``(samples, sample_rate)`` or ``None`` when there is no audio.
    """
    exe = shutil.which("ffmpeg")
    if not exe:
        return None
    cmd = [exe, "-v", "error", "-i", str(video_path), "-vn", "-ac", "1", "-ar", str(sample_rate)]
    if max_seconds:
        cmd += ["-t", str(float(max_seconds))]
    cmd += ["-f", "wav", "pipe:1"]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=120, check=False)
    except Exception:
        logger.exception("ffmpeg audio extraction failed")
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    try:
        with wave.open(io.BytesIO(proc.stdout), "rb") as wav:
            sr = wav.getframerate()
            channels = wav.getnchannels()
            width = wav.getsampwidth()
            raw = wav.readframes(wav.getnframes())
        if width == 2:
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif width == 4:
            samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            samples = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
            samples = (samples - 128.0) / 128.0
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1)
        return samples, int(sr)
    except Exception:
        logger.exception("Could not parse extracted WAV")
        return None


def energy_envelope(
    samples: np.ndarray,
    sample_rate: int,
    win_ms: float = 25.0,
    hop_ms: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Short-time RMS energy envelope. Returns ``(times_seconds, rms)``."""
    samples = np.asarray(samples, dtype=np.float32).ravel()
    win = max(1, int(sample_rate * win_ms / 1000.0))
    hop = max(1, int(sample_rate * hop_ms / 1000.0))
    if samples.size < win:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    n = 1 + (samples.size - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    frames = samples[idx]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    times = (np.arange(n) * hop + win / 2.0) / sample_rate
    return times.astype(np.float32), rms.astype(np.float32)


def _normalise(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32).ravel()
    values = values - values.mean()
    std = values.std()
    return values / std if std > 1e-8 else np.zeros_like(values)


def estimate_lag(
    audio_values: np.ndarray,
    video_values: np.ndarray,
    common_rate_hz: float = COMMON_RATE_HZ,
    max_lag_ms: float = 1000.0,
) -> dict:
    """Cross-correlate two equally sampled envelopes.

    Positive ``lag_ms`` means the audio envelope trails the video envelope.
    """
    a = _normalise(audio_values)
    v = _normalise(video_values)
    n = min(a.size, v.size)
    if n < 5:
        return {"available": False, "reason": "too_few_samples"}
    a, v = a[:n], v[:n]
    corr = np.correlate(v, a, mode="full")
    lags = np.arange(-n + 1, n)
    max_lag = int(round(max_lag_ms / 1000.0 * common_rate_hz))
    mask = np.abs(lags) <= max_lag
    if not mask.any():
        return {"available": False, "reason": "max_lag_too_small"}
    corr_valid = corr[mask]
    lags_valid = lags[mask]
    denom = float(np.sqrt(np.sum(a * a) * np.sum(v * v)) + 1e-8)
    normalised = corr_valid / denom
    best_i = int(np.argmax(normalised))
    best_corr = float(normalised[best_i])
    lag_ms = float(lags_valid[best_i] / common_rate_hz * 1000.0)
    # How far the peak stands above the correlation background.  For unrelated
    # signals this z-score is small; a genuine common envelope makes it large.
    background_std = float(normalised.std())
    peak_z = float((best_corr - float(normalised.mean())) / (background_std + 1e-8))
    return {
        "available": True,
        "correlation": round(best_corr, 4),
        "lag_ms": round(lag_ms, 1),
        "peak_z": round(peak_z, 2),
        "samples": int(n),
        "common_rate_hz": common_rate_hz,
    }


def _resample(times: np.ndarray, values: np.ndarray, rate: float, start: float, duration: float) -> np.ndarray:
    if duration <= 0:
        return np.zeros((0,), dtype=np.float32)
    grid = np.arange(start, start + duration, 1.0 / rate, dtype=np.float32)
    return np.interp(grid, times, values).astype(np.float32)


def mouth_motion_envelope(
    video_path: str | Path,
    face_boxes: dict[int, tuple[int, int, int, int]] | None = None,
    max_frames: int = 120,
    detector: FaceDetector | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return ``(times_seconds, motion_energy, details)`` for the mouth ROI."""
    probe = probe_video(video_path)
    fps = None
    if probe.get("available"):
        fps = (probe.get("video") or {}).get("fps")
    fps = float(fps) if fps else 25.0

    reader = VideoReader(verbose=False)
    result = reader.read_frames(video_path, num_frames=max_frames)
    if result is None:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32), {"reason": "decode_failed"}
    frames, idxs = result
    if len(frames) < 3:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32), {"reason": "too_few_frames"}

    detector = detector or FaceDetector(device="cpu")
    boxes: dict[int, tuple[int, int, int, int]] = {}
    for frame, idx in zip(frames, idxs):
        if face_boxes and int(idx) in face_boxes:
            boxes[int(idx)] = face_boxes[int(idx)]
            continue
        try:
            detections = detector.detect(frame, resize_factor=0.35)
        except Exception:
            detections = []
        if detections:
            # largest face: detections are ``[(box_xywh, score), ...]``
            boxes[int(idx)] = max(detections, key=lambda d: d[0][2] * d[0][3])[0]
    if len(boxes) < 2:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32), {"reason": "no_faces"}

    values, times = [], []
    prev_gray = None
    prev_idx = None
    for frame, idx in zip(frames, idxs):
        idx = int(idx)
        box = boxes.get(idx)
        if box is None:
            # use the nearest available box
            if boxes:
                box = boxes[min(boxes, key=lambda k: abs(k - idx))]
            else:
                continue
        x, y, w, h = box
        # Lower third of the face box = mouth region.
        mx1 = max(0, int(x + 0.22 * w))
        mx2 = min(frame.shape[1], int(x + 0.78 * w))
        my1 = max(0, int(y + 0.62 * h))
        my2 = min(frame.shape[0], int(y + h))
        crop = frame[my1:my2, mx1:mx2]
        if crop.size == 0:
            continue
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, (64, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        if prev_gray is not None:
            # Only compare adjacent sampled frames, not arbitrary gaps.
            if prev_idx is not None and idx - prev_idx <= max(2, int(round(fps))):
                diff = np.abs(gray - prev_gray)
                values.append(float(diff.mean()))
                times.append((idx + prev_idx) / 2.0 / fps)
        prev_gray = gray
        prev_idx = idx

    if len(values) < 5:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32), {"reason": "too_few_pairs"}
    return np.asarray(times, dtype=np.float32), np.asarray(values, dtype=np.float32), {
        "fps": fps,
        "frames": len(frames),
        "faces_found": len(boxes),
        "motion_samples": len(values),
    }


def analyse_lipsync(
    video_path: str | Path,
    face_boxes: dict[int, tuple[int, int, int, int]] | None = None,
    max_frames: int = 120,
    max_seconds: float = 60.0,
    detector: FaceDetector | None = None,
) -> dict:
    """Return the ``lip_sync_proxy`` signal for a video."""
    probe = probe_video(video_path)
    if not probe.get("available"):
        return signal("lip_sync_proxy", "unsupported", "Video could not be probed.")
    if not probe.get("has_audio"):
        return signal(
            "lip_sync_proxy",
            "unsupported",
            "No audio stream; lip-sync proxy not applicable.",
        )

    audio = extract_audio(video_path, max_seconds=max_seconds)
    if audio is None:
        return signal("lip_sync_proxy", "unsupported", "Audio track could not be decoded.")
    samples, sr = audio
    a_times, a_values = energy_envelope(samples, sr)
    v_times, v_values, motion_info = mouth_motion_envelope(
        video_path, face_boxes=face_boxes, max_frames=max_frames, detector=detector
    )
    if a_values.size < 5:
        return signal("lip_sync_proxy", "unsupported", "Audio was too short for an energy envelope.")
    if v_values.size < 5:
        return signal(
            "lip_sync_proxy",
            "unsupported",
            "Not enough mouth-motion samples (no face or too few frames).",
            {"motion": motion_info},
        )

    start = max(float(a_times[0]), float(v_times[0]))
    end = min(float(a_times[-1]), float(v_times[-1]))
    duration = end - start
    if duration < 0.5:
        return signal(
            "lip_sync_proxy",
            "unsupported",
            "Audio and video overlap is too short for a reliable estimate.",
            {"overlap_seconds": round(max(0.0, duration), 2)},
        )

    a_grid = _resample(a_times, a_values, COMMON_RATE_HZ, start, duration)
    v_grid = _resample(v_times, v_values, COMMON_RATE_HZ, start, duration)
    lag = estimate_lag(a_grid, v_grid, common_rate_hz=COMMON_RATE_HZ, max_lag_ms=1000.0)
    if not lag.get("available"):
        return signal(
            "lip_sync_proxy",
            "unsupported",
            "Could not compute a correlation for the available samples.",
            lag,
        )

    details = {
        **lag,
        "overlap_seconds": round(duration, 2),
        "audio_seconds": round(len(samples) / sr, 2),
        "motion": motion_info,
        "thresholds": {
            "lag_warn_ms": LAG_WARN_MS,
            "correlation_warn": CORR_WARN,
            "min_peak_z": MIN_PEAK_Z,
        },
        "method": "classical audio-energy vs mouth-motion proxy; not a trained lip-sync detector",
    }

    # The mouth-motion / audio-energy correlation is often weak on real footage
    # (camera motion, music, off-screen speech).  When the cross-correlation
    # peak is not distinct from the noise floor, any reported lag is arbitrary
    # and must not be turned into a "desynchronised" warning.
    if lag.get("peak_z", 0.0) < MIN_PEAK_Z:
        return signal(
            "lip_sync_proxy",
            "unsupported",
            (
                "No reliable synchronisation peak between audio energy and mouth "
                f"motion (r={lag['correlation']:.2f}, peak z={lag['peak_z']:.1f}); "
                "lip-sync cannot be assessed for this clip."
            ),
            {**details, "reliable": False, "suspicious": False},
        )

    suspicious = abs(lag["lag_ms"]) > LAG_WARN_MS or lag["correlation"] < CORR_WARN
    if suspicious:
        status = "warn"
        summary = (
            f"Audio-video energy correlation is weak or offset "
            f"(lag {lag['lag_ms']:.0f} ms, r={lag['correlation']:.2f})."
        )
    else:
        status = "ok"
        summary = (
            f"Audio and mouth motion are broadly aligned "
            f"(lag {lag['lag_ms']:.0f} ms, r={lag['correlation']:.2f})."
        )

    details["reliable"] = True
    details["suspicious"] = bool(suspicious)
    return signal("lip_sync_proxy", status, summary, details)
