"""Container / extension / magic-byte checks.

Detects the real container from file signatures, compares it with the filename
extension, and flags double extensions or suspicious Unicode filenames.  This
needs no external tool: a built-in signature table is always available, and
``python-magic`` is used for MIME when installed.
"""

from __future__ import annotations

import mimetypes
import re
from pathlib import Path

from src.forensics.common import (
    IMAGE_FAMILIES,
    VIDEO_FAMILIES,
    media_type_from_path,
    signal,
)

try:  # optional
    import magic  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    magic = None


# file signature -> (family, media type)
def _sniff(head: bytes) -> tuple[str | None, str | None]:
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg", "image"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png", "image"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "gif", "image"
    if head.startswith(b"BM"):
        return "bmp", "image"
    if head.startswith(b"II*\x00") or head.startswith(b"MM\x00*"):
        return "tiff", "image"
    if head.startswith(b"RIFF") and len(head) >= 12:
        kind = head[8:12]
        if kind == b"WEBP":
            return "webp", "image"
        if kind == b"AVI ":
            return "avi", "video"
        if kind == b"WAVE":
            return "wav", "audio"
    if len(head) >= 12 and head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in {b"qt  ", b"moov"}:
            return "mov", "video"
        return "mp4", "video"
    if head.startswith(b"\x1aE\xdf\xa3"):
        # EBML: Matroska or WebM
        return ("webm" if b"webm" in head[:64] else "matroska"), "video"
    if head.startswith(b"OggS"):
        return "ogg", "video"
    if head.startswith(b"\x00\x00\x01\xba") or head.startswith(b"\x00\x00\x01\xb3"):
        return "mpeg", "video"
    if head.startswith(b"ID3") or head.startswith(b"\xff\xfb"):
        return "mp3", "audio"
    if head.startswith(b"%PDF"):
        return "pdf", "document"
    if head.startswith(b"PK\x03\x04"):
        return "zip", "archive"
    return None, None


def _mime_from_magic(path: Path) -> str | None:
    if magic is None:
        return None
    try:
        return magic.from_file(str(path), mime=True)
    except Exception:
        return None


def _family_for_extension(ext: str) -> str | None:
    ext = ext.lower().lstrip(".")
    return {
        "jpg": "jpeg",
        "jpeg": "jpeg",
        "jpe": "jpeg",
        "png": "png",
        "gif": "gif",
        "bmp": "bmp",
        "webp": "webp",
        "tif": "tiff",
        "tiff": "tiff",
        "mp4": "mp4",
        "m4v": "mp4",
        "mov": "mov",
        "avi": "avi",
        "mkv": "matroska",
        "webm": "webm",
        "mpg": "mpeg",
        "mpeg": "mpeg",
        "wmv": "wmv",
        "flv": "flv",
    }.get(ext)


def _status_for(detected: str | None, detected_type: str | None, ext_family: str | None, ext_type: str, double_ext: bool) -> tuple[str, str]:
    if detected is None:
        return "unsupported", "Unknown or unsupported file signature."
    if detected_type == "audio":
        return "unsupported", "Audio-only file; visual model does not apply."
    if detected_type not in {"image", "video"}:
        return "fail", f"File is actually a {detected_type or 'unknown'} container, not media."
    if ext_type == "unknown":
        return "warn", f"No recognised media extension, but content looks like {detected}."
    if ext_type != detected_type:
        return "fail", f"Extension claims {ext_type}, but content is {detected_type} ({detected})."
    if ext_family and ext_family != detected and not (ext_family == "mp4" and detected == "mov"):
        # e.g. .png containing JPEG, or .mkv containing MP4
        family_type = "image" if ext_family in IMAGE_FAMILIES else "video" if ext_family in VIDEO_FAMILIES else ext_type
        if family_type == detected_type:
            return "warn", f"Extension says {ext_family}, signature says {detected}."
        return "fail", f"Extension family {ext_family} does not match detected {detected}."
    if double_ext:
        return "warn", "Filename has a double extension; verify the intended format."
    return "ok", f"Extension and magic bytes agree ({detected})."


def inspect_container(path: str | Path) -> dict:
    """Return the ``container_type`` forensic signal."""
    path = Path(path)
    if not path.exists():
        return signal("container_type", "fail", "File does not exist.", {"path": str(path)})

    with open(path, "rb") as fh:
        head = fh.read(64)

    detected, detected_type = _sniff(head)
    ext = path.suffix.lower()
    ext_family = _family_for_extension(ext)
    ext_type = media_type_from_path(path)
    suffixes = [s.lower() for s in path.suffixes]
    double_ext = len(suffixes) > 1 and suffixes[-2] not in {".tar", ".gz"}

    status, summary = _status_for(detected, detected_type, ext_family, ext_type, double_ext)

    # Unicode tricks / null bytes in the name
    name = path.name
    suspicious_chars = bool(re.search(r"[\u202a-\u202e\u2066-\u2069\x00]", name))
    if suspicious_chars:
        status = "fail"
        summary = "Filename contains bidirectional or control characters."

    mime = _mime_from_magic(path)
    guessed_mime = mimetypes.guess_type(name)[0]

    return signal(
        "container_type",
        status,
        summary,
        {
            "extension": ext,
            "extension_family": ext_family,
            "detected": detected,
            "detected_media_type": detected_type,
            "declared_media_type": ext_type,
            "double_extension": double_ext,
            "suffixes": suffixes,
            "mime_magic": mime,
            "mime_guess": guessed_mime,
            "suspicious_filename": suspicious_chars,
            "size_bytes": path.stat().st_size,
        },
    )
