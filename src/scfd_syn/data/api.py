"""High-level API for the data normalization pipeline."""

from __future__ import annotations

import logging
from pathlib import Path

from scfd_syn.data.exporter import (
    build_release_manifest,
    export_manifest,
    export_normalized_release,
    _compute_release_stats,
)
from scfd_syn.data.normalizer import normalize_release
from scfd_syn.data.release_loader import (
    discover_releases,
    load_file_level_release,
    load_line_level_release,
)
from scfd_syn.data.schemas import (
    NormalizedFileRecord,
    ReleaseDatasetManifest,
    ReleaseStats,
)

logger = logging.getLogger("scfd_syn.data")


def normalize_and_export_release(
    data_root: Path,
    release: str,
    output_dir: Path,
) -> tuple[list[NormalizedFileRecord], dict[str, Path]]:
    """Full pipeline for one release: load -> normalize -> export."""
    file_records = load_file_level_release(data_root, release)
    defect_records = load_line_level_release(data_root, release)
    normalized = normalize_release(file_records, defect_records)
    paths = export_normalized_release(normalized, output_dir, release)
    return normalized, paths


def normalize_all_releases(
    data_root: Path,
    output_dir: Path,
    releases: list[str] | None = None,
) -> ReleaseDatasetManifest:
    """Normalize and export all (or selected) releases, then write manifest."""
    if releases is None:
        releases = discover_releases(data_root)

    all_stats: list[ReleaseStats] = []
    for release in releases:
        logger.info("Processing release: %s", release)
        file_records = load_file_level_release(data_root, release)
        defect_records = load_line_level_release(data_root, release)
        normalized = normalize_release(file_records, defect_records)
        export_normalized_release(normalized, output_dir, release)
        stats = _compute_release_stats(normalized, release)
        all_stats.append(stats)

    manifest = build_release_manifest(all_stats, str(data_root))
    export_manifest(manifest, output_dir)
    logger.info(
        "All done: %d releases, %d files, %d defect lines",
        manifest.total_releases, manifest.total_files, manifest.total_defect_lines,
    )
    return manifest
