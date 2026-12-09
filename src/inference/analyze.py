"""End-to-end media analysis: three detectors + forensics + lip-sync proxy.

This module is the single entry point used by the Flask API.  It keeps the
model-agnostic parts of :mod:`src.inference.predict_video` (face extraction,
frame sampling, forgery heuristics) and adds:

* per-model scores and an explicit ensemble rule,
* Grad-CAM overlays for the top suspicious frames,
* four non-ML forensic signals,
* the classical audio-visual sync proxy,
* artifact paths that the PDF report can embed.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from src.audio.lipsync import analyse_lipsync
from src.forensics.common import media_type_from_path, sha256_file
from src.forensics.report import run_forensics
from src.forensics.video import probe_video
from src.inference.predict_video import (
    TOP_K_FRAMES,
    analyze_video_temporal_for_flow,
    classify_label,
    generate_forgery_reasons,
)
from src.models.pretrained_zoo import (
    DetectorAdapter,
    build_adapters,
    resolve_device,
)
from src.preprocessing.face_detector import FaceDetector
from src.preprocessing.frame_sampler import VideoReader, compute_frames_to_sample
from src.utils.io import encode_image_b64, ensure_dir, save_json
from src.utils.logging import get_logger

logger = get_logger("dfdetect.analyze")

DISCLAIMER = (
    "This is a research prototype. Model outputs and forensic signals are "
    "indicators, not proof of manipulation. Public checkpoints may fail on "
    "unseen manipulation methods."
)


@dataclass
class AnalysisConfig:
    top_k: int = TOP_K_FRAMES
    gradcam_k: int = int(os.environ.get("DFDETECT_GRADCAM_K", "2"))
    gradcam_models: tuple[str, ...] = tuple(
        m.strip().lower()
        for m in os.environ.get("DFDETECT_GRADCAM_MODELS", "b7,xception").split(",")
        if m.strip()
    )
    min_frames: int = int(os.environ.get("DFDETECT_MIN_FRAMES", "8"))
    max_frames: int = int(os.environ.get("DFDETECT_MAX_FRAMES", "24"))
    samples_per_second: float = float(os.environ.get("DFDETECT_SPS", "0.3"))
    batch_size: int = int(os.environ.get("DFDETECT_BATCH", "8"))
    threshold: float = 0.5
    include_lipsync: bool = True
    include_gradcam: bool = True
    include_forensics: bool = True
    max_lipsync_frames: int = int(os.environ.get("DFDETECT_LIPSYNC_FRAMES", "80"))


def _crop_with_margin(frame: np.ndarray, box: tuple[int, int, int, int], pad: float = 1 / 3) -> np.ndarray:
    h_frame, w_frame = frame.shape[:2]
    x, y, w, h = [int(v) for v in box]
    xmin, ymin = max(0, x), max(0, y)
    xmax, ymax = min(w_frame - 1, x + w), min(h_frame - 1, y + h)
    p_h, p_w = int((ymax - ymin) * pad), int((xmax - xmin) * pad)
    return frame[max(ymin - p_h, 0) : ymax + p_h, max(xmin - p_w, 0) : xmax + p_w]


def _detect_faces(
    frames: np.ndarray,
    idxs: Sequence[int],
    detector: FaceDetector,
    resize_factor: float = 0.5,
) -> tuple[list[np.ndarray], list[int], list[tuple[int, int, int, int]]]:
    faces, refs, boxes = [], [], []
    for frame, idx in zip(frames, idxs):
        try:
            detections = detector.detect(frame, resize_factor=resize_factor)
        except Exception:
            logger.exception("Face detection failed for frame %s", idx)
            continue
        for box, _score in detections:
            crop = _crop_with_margin(frame, box)
            if crop.size == 0:
                continue
            faces.append(crop)
            refs.append(int(idx))
            boxes.append(tuple(int(v) for v in box))
    return faces, refs, boxes


def _face_boxes_map(refs: Sequence[int], boxes: Sequence[tuple[int, int, int, int]]) -> dict[int, tuple[int, int, int, int]]:
    out: dict[int, tuple[int, int, int, int]] = {}
    for ref, box in zip(refs, boxes):
        current = out.get(ref)
        if current is None or box[2] * box[3] > current[2] * current[3]:
            out[ref] = box
    return out


def _save_evidence_frame(frame_rgb: np.ndarray, path: Path) -> str:
    cv2.imwrite(str(path), cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
    return str(path)


def _score_adapters(
    adapters: Sequence[DetectorAdapter],
    faces: Sequence[np.ndarray],
    refs: Sequence[int],
    config: AnalysisConfig,
) -> tuple[dict[str, np.ndarray], dict[str, dict[int, float]], np.ndarray]:
    """Return per-model face probs, per-model frame scores, ensemble face probs."""
    per_model: dict[str, np.ndarray] = {}
    per_model_frames: dict[str, dict[int, float]] = {}
    for adapter in adapters:
        crops = np.stack([adapter.preprocess(f) for f in faces], axis=0)
        probs = adapter.predict_proba(crops, batch_size=config.batch_size)
        per_model[adapter.name] = probs
        frame_scores: dict[int, float] = {}
        for ref, prob in zip(refs, probs):
            frame_scores[int(ref)] = max(frame_scores.get(int(ref), 0.0), float(prob))
        per_model_frames[adapter.name] = frame_scores
    if per_model:
        ensemble = np.mean(np.stack(list(per_model.values()), axis=0), axis=0)
    else:
        ensemble = np.zeros((0,), dtype=np.float32)
    return per_model, per_model_frames, ensemble


def _frame_ensemble_scores(
    per_model_frames: dict[str, dict[int, float]], refs: Sequence[int]
) -> dict[int, float]:
    all_frames = sorted({int(r) for r in refs})
    out = {}
    for frame in all_frames:
        values = [scores[frame] for scores in per_model_frames.values() if frame in scores]
        if values:
            out[frame] = float(np.mean(values))
    return out


class MediaAnalyzer:
    """Analyse an image or video with all available adapters."""

    def __init__(
        self,
        adapters: Sequence[DetectorAdapter],
        errors: Optional[list[dict]] = None,
        device: Optional[str] = None,
        config: Optional[AnalysisConfig] = None,
    ) -> None:
        if not adapters:
            raise RuntimeError(f"No detectors available: {errors}")
        self.adapters = list(adapters)
        self.errors = errors or []
        self.device = resolve_device(device)
        self.config = config or AnalysisConfig()
        self.reader = VideoReader(verbose=False)
        self.detector = FaceDetector(device=self.device)

    @classmethod
    def from_pretrained(
        cls,
        models: str | Sequence[str] | None = None,
        weights_dir: str | Path = "weights",
        device: Optional[str] = None,
        config: Optional[AnalysisConfig] = None,
    ) -> "MediaAnalyzer":
        adapters, errors = build_adapters(models=models, weights_dir=weights_dir, device=device)
        return cls(adapters, errors=errors, device=device, config=config)

    # ------------------------------------------------------------------
    def model_infos(self) -> list[dict]:
        return [a.info() for a in self.adapters]

    def unavailable_models(self) -> list[dict]:
        return [e for e in self.errors if e.get("error") != "unknown model"]

    # ------------------------------------------------------------------
    def analyze(
        self,
        path: str | Path,
        save_dir: Optional[str | Path] = None,
        media_type: Optional[str] = None,
        include_lipsync: Optional[bool] = None,
        include_gradcam: Optional[bool] = None,
        include_forensics: Optional[bool] = None,
    ) -> dict:
        started = time.time()
        path = Path(path)
        media_type = media_type or media_type_from_path(path)
        save_dir = ensure_dir(save_dir) if save_dir else None

        if media_type == "image":
            result = self._analyze_image(
                path,
                save_dir,
                include_gradcam if include_gradcam is not None else self.config.include_gradcam,
                include_forensics if include_forensics is not None else self.config.include_forensics,
            )
        elif media_type == "video":
            result = self._analyze_video(
                path,
                save_dir,
                include_lipsync if include_lipsync is not None else self.config.include_lipsync,
                include_gradcam if include_gradcam is not None else self.config.include_gradcam,
                include_forensics if include_forensics is not None else self.config.include_forensics,
            )
        else:
            result = self._empty_result(path, media_type)
            result["status"] = "unsupported_media"
            result["error"] = f"Unsupported media type for {path.suffix or 'file'}"

        result["runtime_seconds"] = round(time.time() - started, 2)
        return result

    # ------------------------------------------------------------------
    def _base_result(self, path: Path, media_type: str) -> dict:
        return {
            "analysis_version": "2.0",
            "status": "ok",
            "media_type": media_type,
            "media_name": path.name,
            "sha256": sha256_file(path) if path.exists() else None,
            "size_bytes": path.stat().st_size if path.exists() else None,
            "label": "UNKNOWN",
            "confidence": 0.0,
            "video_probability": 0.5,
            "ensemble": {},
            "models": [],
            "unavailable_models": self.unavailable_models(),
            "frames": [],
            "frame_scores": [],
            "gradcam": [],
            "forgery_reasons": {},
            "forensics": {"signals": [], "summary": {}, "artifacts": {}},
            "lipsync": {},
            "paths": {},
            "config": {
                "threshold": self.config.threshold,
                "top_k": self.config.top_k,
                "min_frames": self.config.min_frames,
                "max_frames": self.config.max_frames,
                "samples_per_second": self.config.samples_per_second,
                "device": self.device,
            },
            "disclaimer": DISCLAIMER,
        }

    def _empty_result(self, path: Path, media_type: str) -> dict:
        result = self._base_result(path, media_type)
        result["models"] = [
            {**a.info(), "available": True, "fake_probability": None, "label": None, "faces": 0}
            for a in self.adapters
        ]
        return result

    def _no_faces(self, path: Path, media_type: str, reason: str) -> dict:
        result = self._base_result(path, media_type)
        result["status"] = "no_faces"
        result["label"] = "NO_FACES"
        result["forgery_reasons"] = {
            "reasons": [{"type": "no_faces", "score": 0.0, "reason": reason}],
            "mean_model_score": None,
            "temporal_metrics": {},
        }
        result["models"] = [
            {**a.info(), "available": True, "fake_probability": None, "label": "NO_FACES", "faces": 0}
            for a in self.adapters
        ]
        return result

    # ------------------------------------------------------------------
    def _score_adapters(
        self,
        adapters: Sequence[DetectorAdapter],
        faces: Sequence[np.ndarray],
        refs: Sequence[int],
        config: AnalysisConfig,
    ) -> tuple[dict[str, np.ndarray], dict[str, dict[int, float]], np.ndarray]:
        """Method wrapper around the module-level helper."""
        return _score_adapters(adapters, faces, refs, config)

    def _score_result(
        self,
        result: dict,
        per_model: dict[str, np.ndarray],
        per_model_frames: dict[str, dict[int, float]],
        face_frames: Sequence[int],
    ) -> tuple[np.ndarray, dict[int, float]]:
        model_rows = []
        for adapter in self.adapters:
            probs = per_model.get(adapter.name, np.zeros((0,), dtype=np.float32))
            mean_prob = float(np.mean(probs)) if probs.size else 0.5
            label, confidence = classify_label(mean_prob, self.config.threshold)
            frame_scores = per_model_frames.get(adapter.name, {})
            model_rows.append(
                {
                    **adapter.info(),
                    "available": True,
                    "fake_probability": round(mean_prob, 4),
                    "label": label,
                    "confidence": round(confidence, 2),
                    "faces": int(probs.size),
                    "frame_scores": {str(k): round(v, 4) for k, v in sorted(frame_scores.items())},
                }
            )
        result["models"] = model_rows

        frame_scores = _frame_ensemble_scores(per_model_frames, face_frames)
        ensemble_prob = (
            float(np.mean([row["fake_probability"] for row in model_rows]))
            if model_rows
            else 0.5
        )
        label, confidence = classify_label(ensemble_prob, self.config.threshold)
        result["label"] = label
        result["confidence"] = confidence
        result["video_probability"] = round(ensemble_prob, 4)
        result["ensemble"] = {
            "fake_probability": round(ensemble_prob, 4),
            "label": label,
            "confidence": round(confidence, 2),
            "threshold": self.config.threshold,
            "rule": "arithmetic mean of per-model mean fake probabilities",
            "models_used": [row["name"] for row in model_rows],
        }
        return np.mean(np.stack(list(per_model.values()), axis=0), axis=0) if per_model else np.zeros((0,)), frame_scores

    def _forgery_reasons(
        self,
        processed_faces: Sequence[np.ndarray],
        face_refs: Sequence[int],
        face_boxes: Sequence[tuple[int, int, int, int]],
        face_probs: np.ndarray,
        top_frames: Sequence[tuple[int, float]],
        full_frames: Optional[np.ndarray] = None,
        frame_idxs: Optional[Sequence[int]] = None,
    ) -> dict:
        from src.inference.predict_video import _build_fallback_frame_analyses

        analyses = _build_fallback_frame_analyses(processed_faces, face_refs, face_boxes, face_probs)
        temporal = {"flow_variance": 0.0, "flow_mean": 0.0, "flow_samples": []}
        if full_frames is not None and frame_idxs is not None:
            boxes_map: dict[int, list] = {}
            for ref, box in zip(face_refs, face_boxes):
                boxes_map.setdefault(int(ref), []).append(box)
            temporal = analyze_video_temporal_for_flow(list(full_frames), boxes_map, list(frame_idxs))
        return generate_forgery_reasons(analyses, temporal, top_k_frames_map=top_frames)

    # ------------------------------------------------------------------
    def _make_gradcams(
        self,
        model_names: Sequence[str],
        frame_ids: Sequence[int],
        raw_faces: Sequence[np.ndarray],
        face_refs: Sequence[int],
        face_boxes: Sequence[tuple[int, int, int, int]],
        save_dir: Optional[Path],
    ) -> list[dict]:
        if not model_names or not frame_ids:
            return []
        by_name = {a.name: a for a in self.adapters}
        out = []
        gradcam_dir = ensure_dir(save_dir / "gradcam") if save_dir else None
        for name in model_names:
            adapter = by_name.get(name)
            if adapter is None:
                continue
            for frame_id in frame_ids:
                candidates = [i for i, r in enumerate(face_refs) if int(r) == int(frame_id)]
                if not candidates:
                    continue
                face_idx = max(candidates, key=lambda i: face_boxes[i][2] * face_boxes[i][3])
                try:
                    overlay = adapter.gradcam_overlay(raw_faces[face_idx])
                except Exception:
                    logger.exception("Grad-CAM failed for %s frame %s", name, frame_id)
                    continue
                path = None
                if gradcam_dir is not None:
                    path = gradcam_dir / f"{name}_frame_{int(frame_id):06d}.png"
                    cv2.imwrite(str(path), overlay)
                out.append(
                    {
                        "model": name,
                        "frame_idx": int(frame_id),
                        "image_b64": encode_image_b64(overlay, ext=".png"),
                        "path": str(path) if path else None,
                    }
                )
        return out

    # ------------------------------------------------------------------
    def _analyze_image(self, path: Path, save_dir: Optional[Path], gradcam: bool, forensics: bool) -> dict:
        result = self._base_result(path, "image")
        image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            result["status"] = "decode_failed"
            result["error"] = "Image could not be decoded."
            return result
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        try:
            detections = self.detector.detect(image_rgb, resize_factor=1.0)
        except Exception:
            logger.exception("Face detection failed on image")
            detections = []

        raw_faces, refs, boxes = [], [], []
        for box, _score in detections:
            crop = _crop_with_margin(image_rgb, box)
            if crop.size:
                raw_faces.append(crop)
                refs.append(0)
                boxes.append(tuple(int(v) for v in box))

        if not raw_faces:
            result = self._no_faces(path, "image", "No face detected in the image.")
        else:
            processed = [self.adapters[0].preprocess(f) for f in raw_faces]
            per_model, per_model_frames, _ = self._score_adapters(
                self.adapters, raw_faces, refs, self.config
            )
            _ensemble, frame_scores = self._score_result(result, per_model, per_model_frames, refs)
            result["faces_detected"] = len(raw_faces)

            # Evidence image + Grad-CAM
            evidence_dir = ensure_dir(save_dir / "evidence") if save_dir else None
            if evidence_dir is not None:
                evidence_path = _save_evidence_frame(image_rgb, evidence_dir / f"image_{path.stem}.jpg")
                result["paths"]["evidence_image"] = evidence_path
            result["frames"] = [encode_image_b64(image_bgr)]
            result["frame_scores"] = [round(float(max(frame_scores.values())) if frame_scores else 0.0, 4)]

            if gradcam:
                result["gradcam"] = self._make_gradcams(
                    self.config.gradcam_models[: max(2, self.config.gradcam_k)],
                    [0],
                    raw_faces,
                    refs,
                    boxes,
                    save_dir,
                )
            result["forgery_reasons"] = self._forgery_reasons(
                processed, refs, boxes, _ensemble, [(0, result["frame_scores"][0])]
            )

        if forensics:
            try:
                result["forensics"] = run_forensics(
                    path, "image", artifacts_dir=(save_dir / "forensics") if save_dir else None
                )
            except Exception:
                logger.exception("Forensics failed")
        result["lipsync"] = {
            "name": "lip_sync_proxy",
            "status": "unsupported",
            "summary": "Not applicable to still images.",
            "details": {},
            "artifacts": {},
        }
        if save_dir is not None:
            result["paths"]["forensics_dir"] = str(save_dir / "forensics")
        return result

    # ------------------------------------------------------------------
    def _analyze_video(
        self,
        path: Path,
        save_dir: Optional[Path],
        lipsync: bool,
        gradcam: bool,
        forensics: bool,
    ) -> dict:
        result = self._base_result(path, "video")
        num_frames = compute_frames_to_sample(
            path,
            min_frames=self.config.min_frames,
            max_frames=self.config.max_frames,
            frames_per_second=self.config.samples_per_second,
        )
        loaded = self.reader.read_frames(path, num_frames=num_frames)
        if loaded is None:
            result["status"] = "decode_failed"
            result["error"] = "Video could not be decoded."
            return result
        frames, idxs = loaded
        result["config"]["frames_sampled"] = int(len(frames))
        probe = probe_video(path)
        result["duration_seconds"] = probe.get("duration_seconds") if probe.get("available") else None

        raw_faces, refs, boxes = _detect_faces(frames, idxs, self.detector)
        if not raw_faces:
            result = self._no_faces(path, "video", "No faces detected in sampled frames.")
        else:
            processed = [self.adapters[0].preprocess(f) for f in raw_faces]
            per_model, per_model_frames, ensemble_probs = self._score_adapters(
                self.adapters, raw_faces, refs, self.config
            )
            _ensemble, frame_scores = self._score_result(result, per_model, per_model_frames, refs)

            top_frames = sorted(frame_scores.items(), key=lambda kv: kv[1], reverse=True)[
                : self.config.top_k
            ]
            idx_to_pos = {int(idx): pos for pos, idx in enumerate(idxs)}
            evidence_dir = ensure_dir(save_dir / "evidence") if save_dir else None
            paths = []
            for frame_id, score in top_frames:
                pos = idx_to_pos.get(int(frame_id))
                if pos is None:
                    continue
                result["frames"].append(encode_image_b64(cv2.cvtColor(frames[pos], cv2.COLOR_RGB2BGR)))
                result["frame_scores"].append(round(float(score), 4))
                if evidence_dir is not None:
                    paths.append(
                        _save_evidence_frame(
                            frames[pos], evidence_dir / f"frame_{int(frame_id):06d}.jpg"
                        )
                    )
            if paths:
                result["paths"]["evidence_frames"] = paths

            if gradcam:
                top_ids = [int(fid) for fid, _ in top_frames[: self.config.gradcam_k]]
                result["gradcam"] = self._make_gradcams(
                    self.config.gradcam_models[: max(2, self.config.gradcam_k)],
                    top_ids,
                    raw_faces,
                    refs,
                    boxes,
                    save_dir,
                )

            result["forgery_reasons"] = self._forgery_reasons(
                processed, refs, boxes, ensemble_probs, top_frames, full_frames=frames, frame_idxs=idxs
            )

        if forensics:
            try:
                result["forensics"] = run_forensics(
                    path, "video", artifacts_dir=(save_dir / "forensics") if save_dir else None
                )
            except Exception:
                logger.exception("Forensics failed")
        if lipsync:
            try:
                result["lipsync"] = analyse_lipsync(
                    path,
                    face_boxes=_face_boxes_map(refs, boxes) if raw_faces else None,
                    max_frames=self.config.max_lipsync_frames,
                    detector=self.detector,
                )
            except Exception as exc:
                logger.exception("Lip-sync proxy failed")
                result["lipsync"] = {
                    "name": "lip_sync_proxy",
                    "status": "unsupported",
                    "summary": f"Lip-sync proxy failed: {exc}",
                    "details": {},
                    "artifacts": {},
                }
        else:
            result["lipsync"] = {
                "name": "lip_sync_proxy",
                "status": "unsupported",
                "summary": "Lip-sync proxy disabled for this run.",
                "details": {},
                "artifacts": {},
            }
        if save_dir is not None:
            result["paths"]["forensics_dir"] = str(save_dir / "forensics")
        return result


def analyze_file(
    path: str | Path,
    save_dir: Optional[str | Path] = None,
    models: str | Sequence[str] | None = None,
    weights_dir: str | Path = "weights",
    device: Optional[str] = None,
    save_analysis: bool = True,
) -> dict:
    """Convenience wrapper that builds an analyzer, runs it and saves JSON."""
    analyzer = MediaAnalyzer.from_pretrained(models=models, weights_dir=weights_dir, device=device)
    result = analyzer.analyze(path, save_dir=save_dir)
    if save_analysis and save_dir is not None:
        save_json(result, Path(save_dir) / "analysis.json")
    return result
