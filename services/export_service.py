"""Dataset export and reporting (Module H).

Side-effecting IO lives here, mirroring :mod:`services.thumbnail_service`:

* :func:`copy_images` writes a filtered copy of a dataset to a user-chosen
  destination. Originals are only ever read — a copy never overwrites a source
  file (same-file copies are skipped; name collisions get a numeric suffix).
* :func:`build_pdf_report` renders a one-page analysis report (needs the
  optional ``reportlab`` backend; :func:`reportlab_available` gates it).

CSV export is left to the UI, which already has the rows and pandas.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path

from app.ui_utils import class_display, human_bytes
from core.logging_config import get_logger

log = get_logger(__name__)

ProgressCb = Callable[[int, int], None]


@dataclass
class ExportSummary:
    """Outcome of a :func:`copy_images` run."""

    copied: int
    skipped: int
    bytes_copied: int
    dest: str


def _unique_target(target: Path) -> Path:
    """Return *target*, or ``name_1.ext``, ``name_2.ext``… if it already exists."""
    if not target.exists():
        return target
    stem, suffix, parent = target.stem, target.suffix, target.parent
    n = 1
    while True:
        candidate = parent / f"{stem}_{n}{suffix}"
        if not candidate.exists():
            return candidate
        n += 1


def _within(base: Path, target: Path) -> bool:
    """True if *target* resolves to a location inside the already-resolved *base*."""
    try:
        target.resolve().relative_to(base)
        return True
    except ValueError:
        return False


def safe_export_dir(base_root: str | Path, subfolder: str) -> Path:
    """Resolve *subfolder* to a directory safely contained within *base_root*.

    *base_root* is a trusted, app-controlled location (not user input).
    *subfolder* is operator-supplied and treated as a relative path: its drive/
    anchor and any ``.``/``..`` segments are stripped, so it can only ever name a
    location inside *base_root*. The result is guaranteed to resolve under
    *base_root* (raising :class:`ValueError` otherwise), which keeps exports off
    the rest of the filesystem and gives the copy a non-tainted root.
    """
    base = Path(base_root).expanduser().resolve()
    parts = [p for p in Path(subfolder).parts if p not in ("", ".", "..") and not p.endswith(":")]
    # Drop a leading POSIX anchor ("/") if present.
    parts = [p for p in parts if p not in ("/", "\\")]
    target = (base / Path(*parts)).resolve() if parts else base
    if target != base and not _within(base, target):
        raise ValueError("destination escapes the export root")
    return target


def copy_images(
    rows: Sequence,
    dest_dir: str | Path,
    *,
    preserve_classes: bool = True,
    progress_cb: ProgressCb | None = None,
) -> ExportSummary:
    """Copy each image row's file into *dest_dir*.

    With *preserve_classes* the class label becomes a sub-folder (flat datasets
    land directly in *dest_dir*). Missing sources and copies that would land on
    the source file itself are skipped; a collision with a *different* existing
    file is renamed rather than overwritten, so no original is ever clobbered.

    Path components derived from the catalog (class label, file name) are reduced
    to their final path segment and every write is confirmed to resolve inside
    *dest_dir*, so a crafted label or name cannot escape the destination
    (directory traversal). The destination itself is operator-supplied.
    """
    dest = Path(dest_dir).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    copied = skipped = 0
    bytes_copied = 0
    total = len(rows)

    for i, row in enumerate(rows, 1):
        src = Path(row["abs_path"])
        if not src.exists():
            skipped += 1
        else:
            # Strip any directory parts from catalog-derived names: a single
            # safe segment each, so "../x" or absolute values cannot traverse.
            label = (row["class_label"] or "") if preserve_classes else ""
            sub = Path(label).name
            target_dir = dest / sub if sub else dest
            base = target_dir / Path(src.name).name
            if base.resolve() == src.resolve() or not _within(dest, base):
                skipped += 1  # would copy onto the original, or escapes dest
            else:
                target = _unique_target(base)
                target_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, target)
                copied += 1
                bytes_copied += src.stat().st_size
        if progress_cb is not None:
            progress_cb(i, total)

    log.info("export: copied %d, skipped %d -> %s", copied, skipped, dest)
    return ExportSummary(copied=copied, skipped=skipped, bytes_copied=bytes_copied, dest=str(dest))


# -- PDF report (optional reportlab backend) ---------------------------------
def reportlab_available() -> bool:
    """True if the PDF report backend (reportlab) is importable."""
    return find_spec("reportlab") is not None


def build_pdf_report(repo) -> bytes:
    """Render a one-page dataset analysis report as PDF bytes.

    Raises :class:`RuntimeError` if reportlab is not installed.
    """
    if not reportlab_available():
        raise RuntimeError(
            "PDF reports need reportlab. Install it with: pip install -r requirements-optional.txt"
        )
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    styles = getSampleStyleSheet()
    story = [Paragraph("Vision Dataset Explorer — Analysis Report", styles["Title"])]

    total = repo.count_images()
    valid = repo.count_images(include_corrupt=False)
    classes = repo.list_classes()
    n_classes = sum(1 for c, _ in classes if c)
    summary = [
        ["Images", f"{total:,}"],
        ["Valid (non-corrupt)", f"{valid:,}"],
        ["Classes", str(n_classes or "—")],
        ["Total size", human_bytes(repo.total_size_bytes())],
    ]

    dims = repo.dimension_stats()
    if dims:
        summary += [
            [
                "Width (min/mean/max)",
                f"{dims['width_min']} / {dims['width_mean']} / {dims['width_max']}",
            ],
            [
                "Height (min/mean/max)",
                f"{dims['height_min']} / {dims['height_mean']} / {dims['height_max']}",
            ],
        ]

    story += [Spacer(1, 6 * mm), Paragraph("Summary", styles["Heading2"])]
    story.append(_table(summary, colors))

    # Per-class counts.
    if classes:
        story += [Spacer(1, 6 * mm), Paragraph("Images per class", styles["Heading2"])]
        rows = [["Class", "Count"]] + [[class_display(c), str(n)] for c, n in classes]
        story.append(_table(rows, colors, header=True))

    # Quality flags, if metrics have been computed.
    if repo.count_with_metrics() > 0:
        counts = repo.metric_flag_counts()
        labels = {
            "is_black": "Black",
            "is_white": "White",
            "is_dark": "Too dark",
            "is_bright": "Too bright",
            "is_blurry": "Blurry",
            "is_small": "Too small",
        }
        rows = [["Quality flag", "Images"]] + [[labels[f], str(counts[f])] for f in labels]
        story += [Spacer(1, 6 * mm), Paragraph("Quality flags", styles["Heading2"])]
        story.append(_table(rows, colors, header=True))

    buf = BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, title="Vision Dataset Explorer Report").build(story)
    return buf.getvalue()


def _table(data, colors, *, header: bool = False):
    from reportlab.platypus import Table, TableStyle

    t = Table(data, hAlign="LEFT")
    style = [
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]
    if header:
        style += [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2a3f5f")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ]
    t.setStyle(TableStyle(style))
    return t
