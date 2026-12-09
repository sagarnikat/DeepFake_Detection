"""Shared test fixtures: tiny image/video files and a fake detector adapter."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image


def _have_ffmpeg() -> bool:
    return bool(shutil.which("ffmpeg"))


def _gradient(width: int = 640, height: int = 480) -> np.ndarray:
    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)
    r = np.tile(x, (height, 1))
    g = np.tile(y[:, None], (1, width))
    b = np.full((height, width), 120, dtype=np.uint8)
    return cv2.cvtColor(np.stack([b, g, r], axis=2), cv2.COLOR_BGR2RGB)


@pytest.fixture(scope="session")
def jpeg_clean(tmp_path_factory):
    path = tmp_path_factory.mktemp("media") / "clean.jpg"
    image = Image.fromarray(_gradient())
    exif = Image.Exif()
    exif[0x010F] = "TestCam"
    exif[0x0110] = "Model X"
    exif[0x0132] = "2024:01:01 12:00:00"
    image.save(path, quality=92, exif=exif)
    return path


@pytest.fixture(scope="session")
def jpeg_edited(tmp_path_factory):
    path = tmp_path_factory.mktemp("media") / "edited.jpg"
    image = Image.fromarray(_gradient())
    exif = Image.Exif()
    exif[0x010F] = "TestCam"
    exif[0x0110] = "Model X"
    exif[0x0131] = "GIMP 2.10"
    exif[0x0132] = "2024:01:01 12:00:00"
    image.save(path, quality=92, exif=exif)
    return path


@pytest.fixture(scope="session")
def png_image(tmp_path_factory):
    path = tmp_path_factory.mktemp("media") / "plain.png"
    Image.fromarray(_gradient()).save(path)
    return path


@pytest.fixture(scope="session")
def mp4_with_audio(tmp_path_factory):
    if not _have_ffmpeg():
        pytest.skip("ffmpeg not installed")
    out = tmp_path_factory.mktemp("media") / "av.mp4"
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=2",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", str(out),
    ]
    subprocess.run(cmd, check=True)
    return out


@pytest.fixture(scope="session")
def silent_mp4(tmp_path_factory):
    if not _have_ffmpeg():
        pytest.skip("ffmpeg not installed")
    out = tmp_path_factory.mktemp("media") / "silent.mp4"
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(out),
    ]
    subprocess.run(cmd, check=True)
    return out


@pytest.fixture(scope="session")
def static_mp4(tmp_path_factory):
    out = tmp_path_factory.mktemp("media") / "static.mp4"
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    frame = np.full((120, 160, 3), 80, dtype=np.uint8)
    cv2.circle(frame, (80, 60), 25, (200, 200, 200), -1)
    for _ in range(80):
        writer.write(frame)
    writer.release()
    return out


class FakeAdapter:
    """Minimal adapter used to test the orchestration without loading weights."""

    def __init__(self, name: str = "fake", probability: float = 0.8, input_size: int = 64):
        self.name = name
        self._probability = probability
        self.input_size = input_size

    def info(self):
        return {
            "name": self.name,
            "title": "Fake detector",
            "family": "fake",
            "input_size": self.input_size,
            "source": "test",
            "license": "test",
            "note": "",
        }

    def preprocess(self, face_rgb):
        return cv2.resize(face_rgb, (self.input_size, self.input_size))

    def predict_proba(self, faces, batch_size=8):
        return np.full((len(faces),), self._probability, dtype=np.float32)

    def gradcam(self, face_rgb, target_class=1):
        return np.zeros((self.input_size, self.input_size), dtype=np.float32)

    def gradcam_overlay(self, face_rgb, target_class=1):
        return np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)


class FakeDetector:
    def __init__(self, boxes=None):
        self.boxes = boxes if boxes is not None else [(180, 120, 240, 240)]

    def detect(self, image_rgb, resize_factor=1.0):
        return [(box, 0.99) for box in self.boxes]


@pytest.fixture
def fake_adapter():
    return FakeAdapter()


@pytest.fixture
def fake_detector():
    return FakeDetector()
