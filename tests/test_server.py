"""Flask API tests with a stubbed analyzer (no model loading)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app.server as server  # noqa: E402
from tests.conftest import FakeAdapter  # noqa: E402


class FakeAnalyzer:
    def __init__(self, label: str = "FAKE"):
        self.device = "cpu"
        self.adapters = [FakeAdapter()]
        self._label = label

    def analyze(self, path, save_dir=None, **kwargs):
        return {
            "analysis_version": "2.0",
            "status": "ok" if self._label != "NO_FACES" else "no_faces",
            "media_type": "image",
            "media_name": Path(path).name,
            "sha256": "a" * 64,
            "size_bytes": Path(path).stat().st_size,
            "label": self._label,
            "confidence": 91.5,
            "video_probability": 0.915,
            "ensemble": {"fake_probability": 0.915, "rule": "arithmetic mean", "models_used": ["fake"]},
            "models": [{**FakeAdapter().info(), "available": True, "fake_probability": 0.9, "label": "FAKE", "faces": 1}],
            "unavailable_models": [],
            "frames": [],
            "frame_scores": [0.9],
            "gradcam": [],
            "forgery_reasons": {"reasons": []},
            "forensics": {"signals": [], "summary": {}, "artifacts": {}},
            "lipsync": {"status": "unsupported", "summary": "n/a", "details": {}},
            "paths": {},
            "config": {},
            "disclaimer": "Indicators, not proof.",
            "runtime_seconds": 1.0,
        }


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "UPLOADS_BASE_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(server, "get_analyzer", lambda: FakeAnalyzer())
    server.app.config.update(TESTING=True)
    return server.app.test_client()


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert set(data["models"]) == {"b7", "xception", "ucf"}


def test_analyze_upload_and_report(client, jpeg_clean):
    with open(jpeg_clean, "rb") as fh:
        response = client.post(
            "/analyze",
            data={"file": (fh, "face.jpg")},
            content_type="multipart/form-data",
        )
    assert response.status_code == 200
    data = response.get_json()
    assert data["label"] == "FAKE"
    report_id = data["report"]["id"]
    assert f"/report.pdf/{report_id}" == data["report"]["pdf_url"]

    analysis_json = Path(server.UPLOADS_BASE_DIR) / report_id / "analysis.json"
    assert analysis_json.exists()
    stored = json.loads(analysis_json.read_text())
    assert stored["label"] == "FAKE"
    assert stored["frames"] == []

    pdf = client.get(f"/report.pdf/{report_id}")
    assert pdf.status_code == 200
    assert pdf.data.startswith(b"%PDF")


def test_report_missing_id(client):
    assert client.get("/report.pdf/deadbeef").status_code == 404
    assert client.get("/report.pdf/not-an-id").status_code == 404


def test_predict_keeps_backward_compatible_shape(client, jpeg_clean):
    with open(jpeg_clean, "rb") as fh:
        response = client.post(
            "/predict",
            data={"file": (fh, "face.jpg")},
            content_type="multipart/form-data",
        )
    assert response.status_code == 200
    data = response.get_json()
    assert data["label"] == "FAKE"
    assert data["confidence"] == 91.5
    assert "forgery_reasons" in data
    assert "report" in data


def test_predict_no_faces_response(client, jpeg_clean, monkeypatch):
    monkeypatch.setattr(server, "get_analyzer", lambda: FakeAnalyzer("NO_FACES"))
    with open(jpeg_clean, "rb") as fh:
        response = client.post(
            "/predict",
            data={"file": (fh, "face.jpg")},
            content_type="multipart/form-data",
        )
    assert response.status_code == 200
    data = response.get_json()
    assert data["error"] == "no_faces"
    assert data["report"]["pdf_url"]


def test_upload_test(client, jpeg_clean):
    with open(jpeg_clean, "rb") as fh:
        response = client.post(
            "/upload-test",
            data={"file": (fh, "face.jpg")},
            content_type="multipart/form-data",
        )
    assert response.status_code == 200
    assert response.get_json()["ok"] is True
