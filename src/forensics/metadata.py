"""EXIF / XMP metadata extraction and consistency flags.

Images are read with Pillow (and ``exifread`` if available as a fallback).
Videos are read with ffprobe.  Metadata is never treated as proof: the signal
only reports what is present and flags common editing/transcoding hints.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ExifTags

from src.forensics.common import media_type_from_path, signal
from src.forensics.video import probe_video

try:  # optional
    import exifread  # type: ignore
except Exception:  # pragma: no cover
    exifread = None

EDITING_SOFTWARE = re.compile(
    r"(photoshop|gimp|lightroom|affinity|paint\.net|pixlr|snapseed|faceapp|"
    r"deepfake|reface|facetune|afterlight|canva|figma|imagemagick|"
    r"ffmpeg|lavf|handbrake|virtualdub|premiere|after effects|davinci|"
    r"filmora|capcut|openshot|kdenlive|avconv)",
    re.IGNORECASE,
)

CAMERA_FIELDS = (
    "Make", "Model", "DateTime", "DateTimeOriginal", "DateTimeDigitized",
    "FNumber", "ExposureTime", "ISOSpeedRatings", "FocalLength", "LensModel",
)

SOFTWARE_FIELDS = ("Software", "ProcessingSoftware", "CreatorTool", "HistorySoftwareAgent")


def _exif_to_dict(img: Image.Image) -> dict:
    data: dict = {}
    try:
        exif = img.getexif()
    except Exception:
        return data
    for tag_id, value in exif.items():
        name = ExifTags.TAGS.get(tag_id, str(tag_id))
        data[name] = _stringify(value)
    # Exif sub-IFD (DateTimeOriginal, exposure fields, ...)
    try:
        exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
        for tag_id, value in exif_ifd.items():
            data[ExifTags.TAGS.get(tag_id, str(tag_id))] = _stringify(value)
    except Exception:
        pass
    return data


def _stringify(value):
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8", errors="replace").strip("\x00")
        except Exception:
            return repr(value[:64])
    if isinstance(value, (tuple, list)):
        return str(value)
    return str(value)


def _extract_xmp(img: Image.Image, raw: bytes) -> dict:
    xmp_text = ""
    try:
        info_xmp = img.info.get("xmp")
        if isinstance(info_xmp, bytes):
            xmp_text = info_xmp.decode("utf-8", errors="replace")
        elif isinstance(info_xmp, str):
            xmp_text = info_xmp
    except Exception:
        pass
    if not xmp_text:
        match = re.search(rb"<x:xmpmeta[\s\S]*?</x:xmpmeta>", raw[: 4 << 20])
        if match:
            xmp_text = match.group(0).decode("utf-8", errors="replace")

    out: dict = {"present": bool(xmp_text)}
    if not xmp_text:
        return out
    for key, pattern in {
        "creator_tool": r"xmp:CreatorTool=\"([^\"]+)\"|xmp:CreatorTool>([^<]+)<",
        "creator": r"dc:creator=\"([^\"]+)\"",
        "history_software": r"stEvt:softwareAgent=\"([^\"]+)\"",
    }.items():
        match = re.search(pattern, xmp_text)
        if match:
            value = next((g for g in match.groups() if g), None)
            if value:
                out[key] = value
    out["length"] = len(xmp_text)
    return out


def _thumbnail_info(img: Image.Image) -> dict:
    try:
        exif = img.getexif()
        ifd1 = exif.get_ifd(ExifTags.IFD.IFD1)
    except Exception:
        return {"present": False}
    if not ifd1:
        return {"present": False}
    tw = ifd1.get(0x0100)
    th = ifd1.get(0x0101)
    info = {"present": True, "width": tw, "height": th}
    if tw and th:
        thumb_ratio = float(tw) / float(th)
        main_ratio = float(img.width) / float(img.height)
        info["aspect_mismatch"] = abs(thumb_ratio - main_ratio) / max(main_ratio, 1e-6) > 0.25
    return info


def _parse_date(value: str | None) -> datetime | None:
    if not value:
        return None
    text = value.strip().replace("\x00", "")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M:%S%z"):
        try:
            return datetime.strptime(text[:19], fmt[:len(fmt)] if fmt.endswith("%z") else fmt)
        except ValueError:
            continue
    return None


def metadata_image(path: str | Path) -> dict:
    """Return the ``metadata`` forensic signal for an image."""
    path = Path(path)
    try:
        image = Image.open(path)
        image.load()
    except Exception as exc:
        return signal("metadata", "unsupported", f"Could not read image metadata: {exc}")

    exif = _exif_to_dict(image)
    if not exif and exifread is not None:
        try:
            with open(path, "rb") as fh:
                tags = exifread.process_file(fh, details=False)
            exif = {
                str(k).split(":")[-1]: str(v)
                for k, v in tags.items()
                if "Thumbnail" not in str(k)
            }
        except Exception:
            exif = {}
    raw = b""
    try:
        with open(path, "rb") as fh:
            raw = fh.read(4 << 20)
    except Exception:
        pass
    xmp = _extract_xmp(image, raw)
    thumb = _thumbnail_info(image)

    software = {
        k: v for k, v in exif.items() if k in SOFTWARE_FIELDS and v
    }
    if xmp.get("creator_tool"):
        software["XMP:CreatorTool"] = xmp["creator_tool"]
    if xmp.get("history_software"):
        software["XMP:HistorySoftwareAgent"] = xmp["history_software"]

    edit_hits = {k: v for k, v in software.items() if EDITING_SOFTWARE.search(str(v))}
    camera = {k: exif[k] for k in CAMERA_FIELDS if exif.get(k)}
    dates = {k: exif[k] for k in ("DateTimeOriginal", "DateTimeDigitized", "DateTime") if exif.get(k)}

    date_issues = []
    for key, value in dates.items():
        parsed = _parse_date(value)
        if parsed is None:
            date_issues.append(f"{key} is not a valid date: {value!r}")
        elif parsed.replace(tzinfo=timezone.utc).timestamp() > datetime.now(timezone.utc).timestamp() + 86400:
            date_issues.append(f"{key} is in the future: {value!r}")

    flags = []
    if edit_hits:
        flags.append("editing_software")
    if not camera and exif:
        flags.append("missing_camera_fields")
    if thumb.get("aspect_mismatch"):
        flags.append("thumbnail_aspect_mismatch")
    if date_issues:
        flags.append("timestamp_inconsistency")
    if not exif and not xmp.get("present"):
        flags.append("no_metadata")

    if "unknown" in {str(v).lower() for v in software.values()}:
        flags.append("unknown_software")

    if not exif and not xmp.get("present"):
        status = "unsupported"
        summary = "No EXIF or XMP metadata found (common after social-media upload)."
    elif "thumbnail_aspect_mismatch" in flags or date_issues:
        status = "warn"
        summary = "Metadata contains inconsistencies that warrant inspection."
    elif edit_hits:
        status = "warn"
        summary = "Metadata mentions image-editing software."
    elif "missing_camera_fields" in flags:
        status = "warn"
        summary = "Some EXIF exists, but common camera fields are missing."
    else:
        status = "ok"
        summary = "EXIF/XMP metadata is consistent with a camera capture."

    return signal(
        "metadata",
        status,
        summary,
        {
            "exif_present": bool(exif),
            "exif": exif,
            "xmp": xmp,
            "software": software,
            "editing_hits": edit_hits,
            "camera": camera,
            "dates": dates,
            "date_issues": date_issues,
            "thumbnail": thumb,
            "flags": flags,
        },
    )


def metadata_video(path: str | Path) -> dict:
    """Return the ``metadata`` forensic signal for a video."""
    probe = probe_video(path)
    if not probe.get("available"):
        return signal("metadata", "unsupported", "ffprobe could not read video metadata.")
    tags = probe.get("tags") or {}
    encoder = str(tags.get("encoder") or tags.get("ENCODER") or "")
    handler = str(tags.get("handler_name") or "")
    creation = tags.get("creation_time") or tags.get("DATE")

    flags = []
    if encoder and EDITING_SOFTWARE.search(encoder):
        flags.append("transcode_or_editing_encoder")
    if handler and EDITING_SOFTWARE.search(handler):
        flags.append("editing_handler")
    parsed = _parse_date(creation)
    if creation and parsed is None:
        flags.append("unparseable_creation_time")
    if parsed and parsed.replace(tzinfo=timezone.utc).timestamp() > datetime.now(timezone.utc).timestamp() + 86400:
        flags.append("creation_time_in_future")
    if not tags:
        flags.append("no_tags")

    if not tags:
        status, summary = "unsupported", "No container tags were reported."
    elif flags:
        status, summary = "warn", "Container tags suggest re-encoding or editing."
    else:
        status, summary = "ok", "Container tags were read without obvious editing hints."

    return signal(
        "metadata",
        status,
        summary,
        {
            "tags": tags,
            "encoder": encoder or None,
            "handler": handler or None,
            "creation_time": creation,
            "flags": flags,
        },
    )


def metadata_signal(path: str | Path, media_type: str | None = None) -> dict:
    media_type = media_type or media_type_from_path(path)
    if media_type == "video":
        return metadata_video(path)
    if media_type == "image":
        return metadata_image(path)
    return signal("metadata", "unsupported", "Unsupported media type.")
