"""Server-side PDF forensic report (ReportLab).

The report is built from the JSON structure returned by
:class:`src.inference.analyze.MediaAnalyzer`.  Images are embedded from saved
artifact paths; base64 images are accepted as a fallback.
"""

from __future__ import annotations

import base64
import io
from datetime import datetime
from pathlib import Path
from typing import Optional
from xml.sax.saxutils import escape

from src.utils.logging import get_logger

logger = get_logger("dfdetect.report.pdf")


def _reportlab():
    try:
        from reportlab.lib import colors  # noqa: F401
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.platypus import (
            Image,
            PageBreak,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "PDF reports require the 'reportlab' package. Install it with "
            "`uv pip install reportlab` or `pip install reportlab`."
        ) from exc
    return {
        "colors": colors,
        "A4": A4,
        "getSampleStyleSheet": getSampleStyleSheet,
        "ParagraphStyle": ParagraphStyle,
        "mm": mm,
        "Image": Image,
        "PageBreak": PageBreak,
        "Paragraph": Paragraph,
        "SimpleDocTemplate": SimpleDocTemplate,
        "Spacer": Spacer,
        "Table": Table,
        "TableStyle": TableStyle,
    }


def _image_from_path_or_b64(path: Optional[str], b64: Optional[str], max_width: float):
    """Return a ReportLab Image flowable or None."""
    from reportlab.platypus import Image

    stream = None
    if path and Path(path).exists():
        try:
            with open(path, "rb") as fh:
                stream = io.BytesIO(fh.read())
        except Exception:
            stream = None
    if stream is None and b64:
        try:
            stream = io.BytesIO(base64.b64decode(b64))
        except Exception:
            stream = None
    if stream is None:
        return None
    try:
        img = Image(stream)
        if img.drawWidth > max_width:
            ratio = max_width / img.drawWidth
            img.drawWidth *= ratio
            img.drawHeight *= ratio
        return img
    except Exception:
        return None


def _status_colour(colors, status: str):
    return {
        "ok": colors.HexColor("#1b7f4b"),
        "warn": colors.HexColor("#a66a00"),
        "fail": colors.HexColor("#a61b1b"),
        "unsupported": colors.HexColor("#666666"),
    }.get(status, colors.grey)


def _add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColorRGB(0.4, 0.4, 0.4)
    canvas.drawString(18 * 72 / 25.4, 12 * 72 / 25.4, "DFdetect forensic report")
    canvas.drawRightString(192 * 72 / 25.4, 12 * 72 / 25.4, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(
    analysis: dict,
    out_path: str | Path,
    title: str = "DeepFake Detection — Forensic Report",
) -> Path:
    """Render ``analysis`` to a PDF at ``out_path`` and return the path."""
    rl = _reportlab()
    colors = rl["colors"]
    mm = rl["mm"]
    Paragraph = rl["Paragraph"]
    Spacer = rl["Spacer"]
    Table = rl["Table"]
    TableStyle = rl["TableStyle"]
    PageBreak = rl["PageBreak"]
    SimpleDocTemplate = rl["SimpleDocTemplate"]

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    styles = rl["getSampleStyleSheet"]()
    styles.add(
        rl["ParagraphStyle"](
            "Small", parent=styles["BodyText"], fontSize=8, leading=10, textColor=colors.HexColor("#333333")
        )
    )
    styles.add(
        rl["ParagraphStyle"](
            "Mono", parent=styles["Code"], fontSize=7.5, leading=9.5
        )
    )
    styles.add(
        rl["ParagraphStyle"](
            "Verdict", parent=styles["Title"], fontSize=28, leading=32, spaceAfter=8
        )
    )

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=rl["A4"],
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=20 * mm,
        title=title,
        author="DFdetect",
    )
    story: list = []
    content_width = 174 * mm

    # ---------------- cover ----------------
    story.append(Paragraph(escape(title), styles["Title"]))
    story.append(Paragraph("Explainable multi-model detection with non-ML forensics", styles["Small"]))
    story.append(Spacer(1, 8 * mm))

    verdict = analysis.get("label", "UNKNOWN")
    confidence = analysis.get("confidence", 0)
    verdict_colour = "#a61b1b" if verdict == "FAKE" else "#1b7f4b" if verdict == "REAL" else "#666666"
    story.append(
        Paragraph(
            f'<font color="{verdict_colour}"><b>{escape(str(verdict))}</b></font>',
            styles["Verdict"],
        )
    )
    story.append(
        Paragraph(
            f"Confidence: <b>{confidence}%</b> &nbsp;&nbsp; "
            f"Fake probability: <b>{analysis.get('video_probability', '—')}</b>",
            styles["BodyText"],
        )
    )
    story.append(Spacer(1, 5 * mm))

    meta_rows = [
        ["File", analysis.get("media_name") or "—"],
        ["Media type", analysis.get("media_type") or "—"],
        ["SHA-256", (analysis.get("sha256") or "—")[:64]],
        ["Size", f"{analysis.get('size_bytes') or 0:,} bytes"],
        ["Generated", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        ["Runtime", f"{analysis.get('runtime_seconds', '—')} s"],
    ]
    meta = Table(meta_rows, colWidths=[35 * mm, content_width - 35 * mm])
    meta.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#dddddd")),
            ]
        )
    )
    story.append(meta)

    # ---------------- per-model scores ----------------
    story.append(Spacer(1, 7 * mm))
    story.append(Paragraph("Per-model scores", styles["Heading2"]))
    models = analysis.get("models") or []
    rows = [["Model", "Fake probability", "Verdict", "Faces", "Input"]]
    for model in models:
        rows.append(
            [
                model.get("title", model.get("name", "—")),
                f"{model.get('fake_probability')}",
                model.get("label", "—"),
                str(model.get("faces", "—")),
                f"{model.get('input_size', '—')}px",
            ]
        )
    if len(rows) == 1:
        rows.append(["No models available", "—", "—", "—", "—"])
    table = Table(rows, colWidths=[62 * mm, 30 * mm, 25 * mm, 18 * mm, 25 * mm], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f182c")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cccccc")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f8fb")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(table)
    if analysis.get("ensemble"):
        story.append(Spacer(1, 3 * mm))
        story.append(
            Paragraph(
                f"Ensemble rule: {escape(str(analysis['ensemble'].get('rule', '')))}.",
                styles["Small"],
            )
        )
    unavailable = analysis.get("unavailable_models") or []
    if unavailable:
        names = ", ".join(f"{u.get('name')} ({u.get('error')})" for u in unavailable)
        story.append(Paragraph(f"Unavailable models: {escape(names)}", styles["Small"]))

    # ---------------- Grad-CAM ----------------
    gradcams = analysis.get("gradcam") or []
    if gradcams:
        story.append(PageBreak())
        story.append(Paragraph("Grad-CAM evidence", styles["Heading2"]))
        story.append(
            Paragraph(
                "Heatmaps highlight regions that pushed a model towards the FAKE class. "
                "They explain model behaviour; they do not prove manipulation.",
                styles["Small"],
            )
        )
        story.append(Spacer(1, 3 * mm))
        for item in gradcams[:8]:
            img = _image_from_path_or_b64(item.get("path"), item.get("image_b64"), 70 * mm)
            if img is None:
                continue
            story.append(Paragraph(f"{escape(str(item.get('model')))} — frame {item.get('frame_idx')}", styles["Small"]))
            story.append(img)
            story.append(Spacer(1, 3 * mm))

    # ---------------- Forensics ----------------
    story.append(PageBreak())
    story.append(Paragraph("Non-ML forensic signals", styles["Heading2"]))
    forensics = analysis.get("forensics") or {}
    signals = forensics.get("signals") or []
    summary = forensics.get("summary") or {}
    story.append(
        Paragraph(
            f"Overall: <b>{escape(str(summary.get('overall', 'unsupported')))}</b> — "
            f"{escape(str(summary.get('note', '')))}",
            styles["Small"],
        )
    )
    story.append(Spacer(1, 3 * mm))
    rows = [["Signal", "Status", "Finding"]]
    for sig in signals:
        rows.append(
            [
                Paragraph(escape(sig.get("name", "")), styles["Small"]),
                Paragraph(escape(sig.get("status", "")), styles["Small"]),
                Paragraph(escape(sig.get("summary", "")), styles["Small"]),
            ]
        )
    if len(rows) == 1:
        rows.append(["—", "—", "No forensic checks ran."])
    t = Table(rows, colWidths=[35 * mm, 22 * mm, content_width - 57 * mm], repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f182c")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cccccc")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(t)

    # ELA images
    artifacts = forensics.get("artifacts") or {}
    ela_paths = [v for k, v in artifacts.items() if "ela" in k.lower() and v.lower().endswith(".png")]
    if ela_paths:
        story.append(Spacer(1, 4 * mm))
        story.append(Paragraph("ELA heatmaps", styles["Heading3"]))
        for path in ela_paths[:4]:
            img = _image_from_path_or_b64(path, None, 65 * mm)
            if img is not None:
                story.append(img)
                story.append(Spacer(1, 2 * mm))

    # ---------------- Lip-sync ----------------
    lipsync = analysis.get("lipsync") or {}
    story.append(Spacer(1, 5 * mm))
    story.append(Paragraph("Lip-sync proxy", styles["Heading2"]))
    story.append(
        Paragraph(
            f"Status: <b>{escape(str(lipsync.get('status', 'unsupported')))}</b> — "
            f"{escape(str(lipsync.get('summary', 'Not available.')))}",
            styles["Small"],
        )
    )
    details = lipsync.get("details") or {}
    if details:
        keys = ["lag_ms", "correlation", "overlap_seconds", "method"]
        text = "; ".join(f"{k}: {details.get(k)}" for k in keys if details.get(k) is not None)
        if text:
            story.append(Paragraph(escape(text), styles["Small"]))
    story.append(
        Paragraph(
            "The lip-sync proxy is a classical audio-energy vs mouth-motion correlation, "
            "not a trained lip-sync detector.",
            styles["Small"],
        )
    )

    # ---------------- Disclaimer ----------------
    story.append(Spacer(1, 6 * mm))
    story.append(Paragraph("Limitations and reproducibility", styles["Heading2"]))
    story.append(Paragraph(escape(analysis.get("disclaimer", "")), styles["Small"]))
    model_sources = "; ".join(
        f"{m.get('title', m.get('name'))} ({m.get('license', 'unknown licence')})"
        for m in models
    )
    story.append(
        Paragraph(
            escape(
                "Models: " + (model_sources or "none") + ". "
                "Accuracy figures in the project report are published numbers from the "
                "original authors, not measurements on this demo media. "
                "Sampling and threshold settings are recorded in analysis.json."
            ),
            styles["Small"],
        )
    )

    doc.build(story, onFirstPage=_add_page_number, onLaterPages=_add_page_number)
    return out_path


def generate_report(analysis: dict, out_path: str | Path) -> Path:
    return build_pdf(analysis, out_path)
