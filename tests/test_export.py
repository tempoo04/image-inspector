"""Tests for export/cleaning: filtered selection, copying, and PDF report."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.image_metrics import compute_metrics_for_dataset
from core.scanner import scan_dataset
from database.repository import Repository
from services.export_service import (
    build_pdf_report,
    copy_images,
    reportlab_available,
    safe_export_dir,
)


def _count_files(root: Path) -> int:
    return sum(1 for p in root.rglob("*") if p.is_file())


def test_select_for_export_respects_filters(class_dataset: Path, tmp_path: Path):
    with Repository(tmp_path / "e.db") as repo:
        scan_dataset(class_dataset, repo)
        non_corrupt = repo.count_images(include_corrupt=False)
        rows = repo.select_for_export()
        assert len(rows) == non_corrupt  # corrupt excluded by default
        assert all(r["corrupt"] == 0 for r in rows)


def test_select_for_export_excludes_flagged(class_dataset: Path, tmp_path: Path):
    from core.config import QualityThresholds

    with Repository(tmp_path / "e.db") as repo:
        scan_dataset(class_dataset, repo)
        compute_metrics_for_dataset(repo, QualityThresholds())
        kept = repo.select_for_export(exclude_flags=["is_blurry"])
        # No kept image carries the excluded flag.
        for r in kept:
            m = repo.get_metrics(r["id"])
            assert m is None or not m["is_blurry"]
        # Excluding never yields more than the unfiltered set.
        assert len(kept) <= len(repo.select_for_export())


def test_select_for_export_unknown_flag_raises(class_dataset: Path, tmp_path: Path):
    with Repository(tmp_path / "e.db") as repo:
        scan_dataset(class_dataset, repo)
        with pytest.raises(ValueError):
            repo.select_for_export(exclude_flags=["is_purple"])


def test_copy_preserves_classes_and_leaves_originals(class_dataset: Path, tmp_path: Path):
    before = _count_files(class_dataset)
    with Repository(tmp_path / "e.db") as repo:
        scan_dataset(class_dataset, repo)
        rows = repo.select_for_export()
        dest = tmp_path / "out"
        summary = copy_images(rows, dest, preserve_classes=True)

    assert summary.copied == len(rows)
    assert _count_files(dest) == len(rows)
    # Class sub-folders were created.
    assert any(p.is_dir() for p in dest.iterdir())
    # Originals untouched.
    assert _count_files(class_dataset) == before


def test_copy_flat_suffixes_collisions(class_dataset: Path, tmp_path: Path):
    with Repository(tmp_path / "e.db") as repo:
        scan_dataset(class_dataset, repo)
        rows = repo.select_for_export()
        dest = tmp_path / "flat"
        summary = copy_images(rows, dest, preserve_classes=False)

    # Flat layout: every image lands as its own file despite basename clashes.
    assert summary.copied == len(rows)
    assert _count_files(dest) == len(rows)
    assert not any(p.is_dir() for p in dest.iterdir())


def test_copy_onto_source_is_skipped(class_dataset: Path, tmp_path: Path):
    """Copying with the dataset root as destination must not duplicate or clobber."""
    before = _count_files(class_dataset)
    with Repository(tmp_path / "e.db") as repo:
        scan_dataset(class_dataset, repo)
        rows = repo.select_for_export()
        summary = copy_images(rows, class_dataset, preserve_classes=True)

    assert summary.copied == 0
    assert summary.skipped == len(rows)
    assert _count_files(class_dataset) == before


def test_safe_export_dir_contains_subfolder(tmp_path: Path):
    base = tmp_path / "exports"
    assert safe_export_dir(base, "clean") == (base / "clean").resolve()
    # Nested subfolders are allowed, still under base.
    nested = safe_export_dir(base, "a/b")
    assert nested == (base / "a" / "b").resolve()


def test_safe_export_dir_blocks_traversal(tmp_path: Path):
    base = (tmp_path / "exports").resolve()
    # '..' / anchors are stripped, so every result stays inside base.
    for value in ("../../etc", "../../../root", "/etc/passwd", "..\\..\\win"):
        result = safe_export_dir(base, value)
        assert result == base or base in result.parents
    assert safe_export_dir(base, "") == base


def test_copy_sanitizes_traversal_label(tmp_path: Path):
    """A crafted class label with '..' must not write outside the destination."""
    import cv2
    import numpy as np

    src = tmp_path / "src.png"
    cv2.imwrite(str(src), np.zeros((8, 8, 3), dtype=np.uint8))
    outside = tmp_path / "outside"
    outside.mkdir()
    dest = tmp_path / "dest"

    row = {"abs_path": str(src), "class_label": "../outside", "filename": "src.png"}
    summary = copy_images([row], dest, preserve_classes=True)

    assert summary.copied == 1
    # Nothing escaped into the sibling directory; the copy stayed under dest.
    assert _count_files(outside) == 0
    assert _count_files(dest) == 1


@pytest.mark.skipif(not reportlab_available(), reason="reportlab not installed")
def test_pdf_report_bytes(class_dataset: Path, tmp_path: Path):
    from core.config import QualityThresholds

    with Repository(tmp_path / "e.db") as repo:
        scan_dataset(class_dataset, repo)
        compute_metrics_for_dataset(repo, QualityThresholds())
        pdf = build_pdf_report(repo)
    assert pdf[:5] == b"%PDF-"
    assert len(pdf) > 500
