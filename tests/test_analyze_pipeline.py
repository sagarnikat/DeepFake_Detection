"""Orchestration and PDF tests using a lightweight fake adapter."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.inference.analyze as analyze_module  # noqa: E402
from src.inference.analyze import AnalysisConfig, MediaAnalyzer  # noqa: E402
from src.report.pdf import build_pdf  # noqa: E402
from tests.conftest import FakeAdapter, FakeDetector  # noqa: E402


def _analyzer(fake_adapter, detector):
    def _factory(device=None):
        return detector

    # The analyzer builds its detector in __init__, so patch the class.
    original = analyze_module.FaceDetector
    analyze_module.FaceDetector = _factory
    try:
        config = AnalysisConfig(
            top_k=2,
            gradcam_k=1,
            gradcam_models=("fake",),
            min_frames=6,
            max_frames=6,
            samples_per_second=3.0,
            include_gradcam=True,
            include_forensics=True,
            include_lipsync=False,
        )
        return MediaAnalyzer([fake_adapter], config=config)
    finally:
        analyze_module.FaceDetector = original


def test_image_analysis_end_to_end(jpeg_clean, fake_adapter, tmp_path):
    analyzer = _analyzer(fake_adapter, FakeDetector())
    result = analyzer.analyze(jpeg_clean, save_dir=tmp_path)
    assert result["status"] == "ok"
    assert result["label"] == "FAKE"
    assert result["models"][0]["fake_probability"] == 0.8
    assert result["ensemble"]["models_used"] == ["fake"]
    assert result["forensics"]["signals"]
    assert result["gradcam"] and result["gradcam"][0]["path"]


def test_video_analysis_end_to_end(silent_mp4, fake_adapter, tmp_path):
    analyzer = _analyzer(fake_adapter, FakeDetector())
    result = analyzer.analyze(silent_mp4, save_dir=tmp_path)
    assert result["media_type"] == "video"
    assert result["status"] == "ok"
    assert result["frames"]
    assert result["lipsync"]["status"] == "unsupported"
    assert any(s["name"] == "frame_duplication" for s in result["forensics"]["signals"])


def test_no_face_result(jpeg_clean, fake_adapter, tmp_path):
    analyzer = _analyzer(fake_adapter, FakeDetector(boxes=[]))
    result = analyzer.analyze(jpeg_clean, save_dir=tmp_path)
    assert result["status"] == "no_faces"
    assert result["label"] == "NO_FACES"
    assert result["forensics"]["signals"]


def test_unsupported_media_type(tmp_path, fake_adapter):
    path = tmp_path / "notes.txt"
    path.write_text("hello")
    analyzer = _analyzer(fake_adapter, FakeDetector())
    result = analyzer.analyze(path)
    assert result["status"] == "unsupported_media"


def test_pdf_report_from_analysis(jpeg_clean, fake_adapter, tmp_path):
    analyzer = _analyzer(fake_adapter, FakeDetector())
    result = analyzer.analyze(jpeg_clean, save_dir=tmp_path)
    out = build_pdf(result, tmp_path / "report.pdf")
    assert out.exists()
    assert out.read_bytes().startswith(b"%PDF")
    assert out.stat().st_size > 1000


def test_ensemble_mean_rule(fake_adapter, fake_detector, jpeg_clean):
    analyzer = _analyzer(fake_adapter, fake_detector)
    result = analyzer.analyze(jpeg_clean)
    assert result["video_probability"] == 0.8
    assert result["ensemble"]["rule"].startswith("arithmetic mean")
    assert np.isclose(result["ensemble"]["fake_probability"], 0.8)
