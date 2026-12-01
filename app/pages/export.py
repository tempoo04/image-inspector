"""Export and Cleaning page (Module H).

Three tools over the indexed catalog:

* **Filtered copy** — write a cleaned subset (by class, format, and excluded
  quality flags) to a destination folder. Originals are never modified.
* **CSV export** — download image metadata and, if computed, quality metrics.
* **PDF report** — a one-page analysis summary (optional reportlab backend).
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.ui_utils import class_display, human_bytes
from core.config import AppConfig
from database.repository import Repository
from services.export_service import (
    build_pdf_report,
    copy_images,
    reportlab_available,
    safe_export_dir,
)

_FLAG_LABELS = {
    "is_black": "Black",
    "is_white": "White",
    "is_dark": "Too dark",
    "is_bright": "Too bright",
    "is_blurry": "Blurry",
    "is_small": "Too small",
}
_ALL_CLASSES = "(all classes)"
_NO_CLASS = "(no class)"


def _build_filters(repo: Repository) -> tuple[dict, list[str], bool]:
    classes = [c for c, _ in repo.list_classes()]
    options = [_ALL_CLASSES] + [class_display(c) for c in classes]
    chosen_class = st.selectbox("Class", options)
    exts = st.multiselect("Formats", repo.distinct_exts(), default=repo.distinct_exts())

    exclude_flags: list[str] = []
    if repo.count_with_metrics() > 0:
        exclude_flags = st.multiselect(
            "Exclude images flagged as",
            list(_FLAG_LABELS),
            format_func=lambda f: _FLAG_LABELS[f],
            help="Drop low-quality images from the copy. Requires computed metrics.",
        )
    else:
        st.caption("Compute metrics on the Image Quality page to enable quality-based cleaning.")

    filters: dict = {"include_corrupt": False}
    if exts:
        filters["exts"] = exts
    if chosen_class == _NO_CLASS:
        filters["class_label"] = "__flat__"
    elif chosen_class != _ALL_CLASSES:
        filters["class_label"] = chosen_class

    preserve = st.radio("Folder structure", ["Preserve class folders", "Flat"], horizontal=True)
    return filters, exclude_flags, preserve == "Preserve class folders"


def _filtered_copy(repo: Repository, cfg: AppConfig) -> None:
    st.subheader("Filtered copy / cleaning")
    filters, exclude_flags, preserve = _build_filters(repo)

    rows = repo.select_for_export(filters, exclude_flags)
    total_bytes = sum(r["size_bytes"] for r in rows)
    st.caption(f"Matches: **{len(rows):,}** images · {human_bytes(total_bytes)}")

    export_root = cfg.data_dir / "exports"
    subfolder = st.text_input("Destination subfolder", value="clean")
    # The write root is app-controlled; the operator only names a subfolder under
    # it, sanitized so it cannot escape (no absolute paths or '..' traversal).
    dest = safe_export_dir(export_root, subfolder.strip() or "clean")
    st.caption(f"Copies go to `{dest}`")
    confirm = st.checkbox("Write copies to the destination (originals are left untouched)")

    if st.button(
        f"Copy {len(rows)} image(s)",
        type="primary",
        disabled=not rows or not confirm,
        width="stretch",
    ):
        progress = st.progress(0.0, text="Copying…")

        def cb(done: int, total: int) -> None:
            if total:
                progress.progress(min(done / total, 1.0), text=f"Copying… {done}/{total}")

        try:
            summary = copy_images(rows, dest, preserve_classes=preserve, progress_cb=cb)
        except OSError as exc:
            progress.empty()
            st.error(f"Copy failed: {exc}")
            return
        progress.empty()
        st.success(
            f"Copied {summary.copied} image(s) ({human_bytes(summary.bytes_copied)}) to "
            f"`{summary.dest}`" + (f" · skipped {summary.skipped}" if summary.skipped else "")
        )


def _csv_export(repo: Repository) -> None:
    st.subheader("CSV export")
    cols = [
        "rel_path",
        "class_label",
        "ext",
        "width",
        "height",
        "aspect_ratio",
        "size_bytes",
        "corrupt",
    ]
    meta = pd.DataFrame([dict(r) for r in repo.iter_images()])
    c1, c2 = st.columns(2)
    c1.download_button(
        "Image metadata (CSV)",
        meta[[c for c in cols if c in meta]].to_csv(index=False).encode("utf-8")
        if not meta.empty
        else b"",
        file_name="image_metadata.csv",
        mime="text/csv",
        disabled=meta.empty,
        width="stretch",
    )
    has_metrics = repo.count_with_metrics() > 0
    metrics_csv = (
        pd.DataFrame([dict(r) for r in repo.metrics_joined()]).to_csv(index=False).encode("utf-8")
        if has_metrics
        else b""
    )
    c2.download_button(
        "Quality metrics (CSV)",
        metrics_csv,
        file_name="quality_metrics.csv",
        mime="text/csv",
        disabled=not has_metrics,
        help=None if has_metrics else "Compute metrics on the Image Quality page first.",
        width="stretch",
    )


def _pdf_report(repo: Repository) -> None:
    st.subheader("PDF report")
    if not reportlab_available():
        st.info(
            "PDF reports need the optional reportlab backend. Install it with "
            "`pip install -r requirements-optional.txt`."
        )
        return
    if st.button("Generate PDF report", width="stretch"):
        with st.spinner("Rendering report…"):
            pdf = build_pdf_report(repo)
        st.download_button(
            "Download report (PDF)",
            pdf,
            file_name="dataset_report.pdf",
            mime="application/pdf",
            width="stretch",
        )


def render(repo: Repository, cfg: AppConfig) -> None:
    st.header("Export and Cleaning")

    if repo.count_images() == 0:
        st.info("No dataset indexed yet. Scan a directory from the sidebar first.")
        return

    _filtered_copy(repo, cfg)
    st.divider()
    _csv_export(repo)
    st.divider()
    _pdf_report(repo)
