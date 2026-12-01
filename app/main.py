"""Vision Dataset Explorer — Streamlit entry point.

Run with::

    streamlit run app/main.py

Provides the sidebar navigation, dataset scan controls, and dispatches to each
page module. Only Overview and Dataset Browser are implemented (Milestone 2);
the remaining pages show a tracked "planned" notice.
"""

from __future__ import annotations

import sys
from pathlib import Path

# `streamlit run app/main.py` puts this file's own directory (app/) on sys.path,
# not the project root, so the `app`/`core`/`database` packages are not
# importable by default. Add the repository root (parent of app/) up front.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st

from app.context import get_config, open_repo
from app.pages import (
    browser,
    comparison,
    duplicates,
    embeddings,
    export,
    image_quality,
    overview,
    statistics,
)
from app.ui_utils import human_bytes
from core.scanner import scan_dataset

# Navigation label -> page render function. Order drives the sidebar radio.
_PAGES = {
    "Overview": overview.render,
    "Dataset Browser": browser.render,
    "Statistics": statistics.render,
    "Image Quality": image_quality.render,
    "Image Comparison": comparison.render,
    "Duplicate Detection": duplicates.render,
    "Embedding Visualization": embeddings.render,
    "Export and Cleaning": export.render,
}
PAGE_ORDER = list(_PAGES)


def _sidebar(cfg) -> None:
    st.sidebar.title("🔍 Vision Dataset Explorer")

    if "page" not in st.session_state:
        st.session_state.page = "Overview"
    st.sidebar.radio("Navigate", PAGE_ORDER, key="page")

    st.sidebar.divider()
    st.sidebar.subheader("Dataset")
    st.sidebar.text_input("Directory", key="dataset_root", value="data/sample")
    prune = st.sidebar.checkbox("Prune deleted files", value=False)

    if st.sidebar.button("Scan / rescan", type="primary", width="stretch"):
        _run_scan(cfg, st.session_state.dataset_root, prune)

    # Self-contained demo: generate a small synthetic dataset and scan it.
    # Handy for the hosted demo, where no local dataset is present.
    if st.sidebar.button("Generate demo dataset", width="stretch"):
        _generate_demo(cfg, st.session_state.dataset_root)

    # Catalog status line.
    with open_repo(cfg) as repo:
        n = repo.count_images()
        size = repo.total_size_bytes()
    st.sidebar.caption(f"Indexed: **{n:,}** images · {human_bytes(size)}")
    st.sidebar.caption(f"Catalog: `{cfg.db_path}`")


def _run_scan(cfg, root: str, prune: bool) -> None:
    progress = st.sidebar.progress(0.0, text="Scanning…")

    def cb(done: int, total: int) -> None:
        if total:
            progress.progress(min(done / total, 1.0), text=f"Scanning… {done}/{total}")

    try:
        with open_repo(cfg) as repo:
            res = scan_dataset(
                root, repo, batch_size=cfg.scan_batch_size, prune_missing=prune, progress_cb=cb
            )
    except NotADirectoryError as exc:
        progress.empty()
        st.sidebar.error(str(exc))
        return
    progress.empty()
    st.sidebar.success(
        f"{res.layout} · indexed {res.written} · skipped {res.skipped_unchanged} "
        f"· corrupt {res.corrupt}" + (f" · deleted {res.deleted}" if prune else "")
    )
    # New data: drop stale pagination/selection state and refresh.
    for k in ("browser_page", "browser_sig", "selected_ids", "detail_id"):
        st.session_state.pop(k, None)
    st.rerun()


def _generate_demo(cfg, root: str) -> None:
    """Generate a small synthetic dataset at *root*, then scan it."""
    from examples.make_synthetic import generate

    try:
        generate(root, per_class=12)
    except OSError as exc:
        st.sidebar.error(f"Could not generate demo data: {exc}")
        return
    _run_scan(cfg, root, prune=False)


def _dispatch(page: str, repo, cfg) -> None:
    _PAGES.get(page, overview.render)(repo, cfg)


def main() -> None:
    st.set_page_config(page_title="Vision Dataset Explorer", page_icon="🔍", layout="wide")
    cfg = get_config()
    _sidebar(cfg)
    with open_repo(cfg) as repo:
        _dispatch(st.session_state.page, repo, cfg)


main()
