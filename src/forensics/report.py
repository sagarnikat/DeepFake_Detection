"""Fuse the non-ML forensic checks into one JSON structure."""

from __future__ import annotations

from pathlib import Path

from src.forensics.common import media_type_from_path, summarise_signals
from src.forensics.container import inspect_container
from src.forensics.ela import ela_signal
from src.forensics.metadata import metadata_signal
from src.forensics.video import video_signal
from src.utils.logging import get_logger

logger = get_logger("dfdetect.forensics.report")


def run_forensics(
    path: str | Path,
    media_type: str | None = None,
    artifacts_dir: str | Path | None = None,
) -> dict:
    """Run every applicable forensic check and return a serialisable dict.

    Each check is isolated: a failure in one signal becomes an ``unsupported``
    entry instead of aborting the analysis.
    """
    path = Path(path)
    media_type = media_type or media_type_from_path(path)
    signals: list[dict] = []

    def _guard(fn, name: str):
        try:
            result = fn()
            if isinstance(result, list):
                signals.extend(result)
            else:
                signals.append(result)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Forensic check %s failed", name)
            from src.forensics.common import signal

            signals.append(signal(name, "unsupported", f"Check failed: {exc}"))

    _guard(lambda: inspect_container(path), "container_type")
    _guard(lambda: metadata_signal(path, media_type), "metadata")
    _guard(lambda: ela_signal(path, media_type, artifacts_dir), "ela")
    if media_type == "video":
        _guard(lambda: video_signal(path), "video")
    elif media_type == "image":
        from src.forensics.common import signal

        signals.append(
            signal(
                "video_container",
                "unsupported",
                "Not applicable to still images.",
            )
        )

    summary = summarise_signals(signals)
    artifacts: dict[str, str] = {}
    for s in signals:
        for key, value in (s.get("artifacts") or {}).items():
            artifacts[f"{s['name']}_{key}"] = value

    return {
        "media_type": media_type,
        "signals": signals,
        "summary": summary,
        "artifacts": artifacts,
    }
