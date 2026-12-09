"""Flask backend for the DeepFake Detection System.

Two API levels are exposed:

* ``/predict`` — the original, minimal verdict endpoint (kept for the React UI
  and older clients).
* ``/analyze`` — the full pipeline: per-model scores, Grad-CAM, four forensic
  signals, lip-sync proxy, and a downloadable PDF report.
* ``/report.pdf/<id>`` — the generated PDF report.

Run:
    python -m app.server          # http://127.0.0.1:5000
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from flask import Flask, abort, jsonify, request, send_file
from flask.json.provider import DefaultJSONProvider
from flask_cors import CORS

from src.inference.analyze import MediaAnalyzer
from src.models.pretrained_zoo import MODEL_SPECS, model_availability
from src.report.pdf import build_pdf
from src.utils.io import save_json
from src.utils.logging import get_logger

logger = get_logger("dfdetect.server")

# ---------------------------------------------------------------------------
# app + JSON provider that understands numpy scalars/arrays
# ---------------------------------------------------------------------------
app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("DFDETECT_MAX_UPLOAD_BYTES", 500 * 1024 * 1024))


class NumpyJSONProvider(DefaultJSONProvider):
    @staticmethod
    def default(o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return DefaultJSONProvider.default(o)


app.json = NumpyJSONProvider(app)

# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
UPLOADS_BASE_DIR = os.environ.get("DFDETECT_UPLOADS", "uploads")
WEIGHTS_DIR = os.environ.get("DFDETECT_WEIGHTS_DIR", "weights")
MAX_UPLOAD_AGE_SECONDS = int(os.environ.get("DFDETECT_MAX_UPLOAD_AGE", 60 * 60))
CLEANUP_INTERVAL_SECONDS = int(os.environ.get("DFDETECT_CLEANUP_INTERVAL", 10 * 60))
REPORT_ID_RE = re.compile(r"^[a-f0-9]{8,32}$")

_analyzer: MediaAnalyzer | None = None


def get_analyzer() -> MediaAnalyzer:
    """Lazily build the (heavy) analyzer singleton."""
    global _analyzer
    if _analyzer is None:
        logger.info("Loading detectors from %s ...", WEIGHTS_DIR)
        _analyzer = MediaAnalyzer.from_pretrained(weights_dir=WEIGHTS_DIR)
        logger.info(
            "Analyzer ready on device=%s with models=%s",
            _analyzer.device,
            [a.name for a in _analyzer.adapters],
        )
    return _analyzer


# ---------------------------------------------------------------------------
# upload cleanup
# ---------------------------------------------------------------------------
def cleanup_uploads(base_dir: str = UPLOADS_BASE_DIR, max_age_seconds: int = MAX_UPLOAD_AGE_SECONDS, dry_run: bool = False) -> int:
    removed = 0
    base = Path(base_dir)
    if not base.is_dir():
        return 0
    now = time.time()
    for entry in base.iterdir():
        if not entry.is_dir() or entry.name == "test" or not REPORT_ID_RE.match(entry.name):
            continue
        try:
            if now - entry.stat().st_mtime < max_age_seconds:
                continue
            logger.info("[Cleanup] Removing stale upload dir %s", entry)
            if not dry_run:
                shutil.rmtree(entry, ignore_errors=True)
            removed += 1
        except Exception:
            logger.exception("[Cleanup] Could not remove %s", entry)
    return removed


def _cleanup_worker(interval: int = CLEANUP_INTERVAL_SECONDS, max_age: int = MAX_UPLOAD_AGE_SECONDS) -> None:
    while True:
        try:
            cleanup_uploads(max_age_seconds=max_age)
        except Exception:
            logger.exception("[CleanupWorker] error")
        time.sleep(interval)


def start_cleanup_thread() -> threading.Thread:
    t = threading.Thread(target=_cleanup_worker, daemon=True)
    t.start()
    logger.info("[Cleanup] Background cleanup thread started")
    return t


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _safe_filename(name: str, uid: str) -> str:
    try:
        from werkzeug.utils import secure_filename

        cleaned = secure_filename(name)
    except Exception:
        cleaned = Path(name).name
    if not cleaned:
        cleaned = f"upload_{uid}.bin"
    return cleaned


def _new_upload_dir(filename: str) -> tuple[str, Path, Path]:
    uid = uuid.uuid4().hex[:12]
    save_dir = Path(UPLOADS_BASE_DIR) / uid
    input_dir = save_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    final_path = input_dir / _safe_filename(filename, uid)
    return uid, save_dir, final_path


def _lean_analysis(result: dict) -> dict:
    """Drop large base64 blobs before persisting (artifact paths remain)."""
    import copy

    lean = copy.deepcopy(result)
    lean["frames"] = []
    for item in lean.get("gradcam", []):
        item["image_b64"] = None
    return lean


def _load_analysis(report_id: str) -> dict:
    if not REPORT_ID_RE.match(report_id):
        abort(404)
    path = Path(UPLOADS_BASE_DIR) / report_id / "analysis.json"
    if not path.exists():
        abort(404)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _predictor_payload(result: dict) -> dict:
    """Map the rich analysis onto the original /predict response shape."""
    payload = {
        "label": result.get("label"),
        "confidence": result.get("confidence"),
        "frames": result.get("frames", []),
        "frame_scores": result.get("frame_scores", []),
        "forgery_reasons": result.get("forgery_reasons", {}),
        "paths": {"video_path": result.get("paths", {}).get("input"), **result.get("paths", {})},
        # New fields (safe additions for old clients):
        "media_type": result.get("media_type"),
        "models": result.get("models", []),
        "ensemble": result.get("ensemble", {}),
        "gradcam": result.get("gradcam", []),
        "forensics": result.get("forensics", {}),
        "lipsync": result.get("lipsync", {}),
        "report": result.get("report", {}),
        "status": result.get("status"),
    }
    return payload


# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------
@app.route("/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "models": model_availability(WEIGHTS_DIR),
            "model_specs": {
                name: {"title": s.title, "license": s.license, "input_size": s.input_size}
                for name, s in MODEL_SPECS.items()
            },
        }
    )


@app.route("/analyze", methods=["POST"])
def analyze_route():
    if "file" not in request.files:
        return jsonify({"error": "no file provided"}), 400

    file = request.files["file"]
    filename = file.filename or "upload.mp4"
    uid, save_dir, final_path = _new_upload_dir(filename)
    file.save(str(final_path))
    logger.info("[Route] Received upload -> %s (id=%s)", final_path, uid)

    try:
        analyzer = get_analyzer()
        result = analyzer.analyze(str(final_path), save_dir=save_dir)
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("Analysis failed")
        return jsonify({"error": "analysis_failed", "message": str(exc)}), 500

    result["report"] = {"id": uid, "pdf_url": f"/report.pdf/{uid}"}
    result.setdefault("paths", {})["input"] = str(final_path)
    result["paths"]["analysis_json"] = str(save_dir / "analysis.json")
    try:
        save_json(_lean_analysis(result), save_dir / "analysis.json")
    except Exception:
        logger.exception("Could not persist analysis.json")

    status_code = 200
    return jsonify(result), status_code


@app.route("/predict", methods=["POST"])
def predict_route():
    """Backward-compatible endpoint backed by the full analyzer."""
    if "file" not in request.files:
        return jsonify({"error": "no file provided"}), 400

    file = request.files["file"]
    filename = file.filename or "upload.mp4"
    uid, save_dir, final_path = _new_upload_dir(filename)
    file.save(str(final_path))
    logger.info("[Route] /predict upload -> %s (id=%s)", final_path, uid)

    try:
        analyzer = get_analyzer()
        result = analyzer.analyze(str(final_path), save_dir=save_dir)
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("Prediction failed")
        return jsonify({"error": "prediction_failed", "message": str(exc)}), 500

    result["report"] = {"id": uid, "pdf_url": f"/report.pdf/{uid}"}
    result.setdefault("paths", {})["input"] = str(final_path)
    result["paths"]["analysis_json"] = str(save_dir / "analysis.json")
    try:
        save_json(_lean_analysis(result), save_dir / "analysis.json")
    except Exception:
        logger.exception("Could not persist analysis.json")

    if result.get("label") == "NO_FACES":
        return jsonify(
            {
                "error": "no_faces",
                "message": "No people detected in the uploaded media. Please upload a clear face.",
                "forgery_reasons": result.get("forgery_reasons", {}),
                "forgery": result.get("forensics", {}),
                "paths": {"video_path": str(final_path), **result.get("paths", {})},
                "report": result["report"],
            }
        ), 200

    return jsonify(_predictor_payload(result))


@app.route("/report.pdf/<report_id>")
def report_route(report_id: str):
    analysis = _load_analysis(report_id)
    pdf_path = Path(UPLOADS_BASE_DIR) / report_id / "report.pdf"
    try:
        build_pdf(analysis, pdf_path)
    except Exception as exc:
        logger.exception("PDF generation failed")
        return jsonify({"error": "report_failed", "message": str(exc)}), 500
    return send_file(str(pdf_path), mimetype="application/pdf", as_attachment=True, download_name=f"dfdetect_report_{report_id}.pdf")


@app.route("/upload-test", methods=["POST"])
def upload_test():
    try:
        if "file" not in request.files:
            return jsonify({"ok": False, "error": "no file provided"}), 400
        f = request.files["file"]
        dst_dir = Path(UPLOADS_BASE_DIR) / "test"
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / _safe_filename(f.filename or f"upload_{uuid.uuid4().hex[:6]}.bin", "test")
        f.save(str(dst))
        return jsonify({"ok": True, "path": str(dst), "filename": dst.name}), 200
    except Exception as exc:
        logger.exception("upload-test error")
        return jsonify({"ok": False, "error": str(exc)}), 500


def main() -> None:  # pragma: no cover
    start_cleanup_thread()
    if os.environ.get("DFDETECT_EAGER_LOAD", "1") == "1":
        get_analyzer()
    app.run(debug=os.environ.get("FLASK_DEBUG", "0") == "1", use_reloader=False, host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))


if __name__ == "__main__":  # pragma: no cover
    main()
