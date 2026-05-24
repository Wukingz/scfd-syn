"""Export normalized data to JSONL, stats, and manifests."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from scfd_syn.data.release_loader import release_to_project
from scfd_syn.data.schemas import (
    NormalizedFileRecord,
    ReleaseDatasetManifest,
    ReleaseStats,
)

logger = logging.getLogger("scfd_syn.data")


def export_normalized_release(
    records: list[NormalizedFileRecord],
    output_dir: Path,
    release: str,
) -> dict[str, Path]:
    """Write normalized data for one release. Returns paths of created files."""
    release_dir = output_dir / release
    release_dir.mkdir(parents=True, exist_ok=True)

    files_path = release_dir / "files.jsonl"
    mapping_path = release_dir / "line_mapping.jsonl"
    stats_path = release_dir / "stats.json"

    with open(files_path, "w", encoding="utf-8") as f_files, \
         open(mapping_path, "w", encoding="utf-8") as f_map:
        for rec in records:
            file_entry = {
                "file_path": rec.file_path,
                "release": rec.release,
                "file_label": rec.file_label,
                "is_test_file": rec.is_test_file,
                "total_lines": rec.total_lines,
                "code_lines": rec.code_lines,
                "defect_line_count": rec.defect_line_count,
                "lines": [
                    {
                        "original_line_number": ln.original_line_number,
                        "filtered_line_number": ln.filtered_line_number,
                        "source_text": ln.source_text,
                        "is_comment": ln.is_comment,
                        "is_blank": ln.is_blank,
                        "line_label": ln.line_label,
                    }
                    for ln in rec.lines
                ],
            }
            f_files.write(json.dumps(file_entry, ensure_ascii=False) + "\n")

            for m in rec.line_number_map:
                map_entry = {
                    "file_path": rec.file_path,
                    "original_line_number": m.original_line_number,
                    "filtered_line_number": m.filtered_line_number,
                    "is_comment": m.is_comment,
                    "is_blank": m.is_blank,
                }
                f_map.write(json.dumps(map_entry, ensure_ascii=False) + "\n")

    stats = _compute_release_stats(records, release)
    with open(stats_path, "w", encoding="utf-8") as f_stats:
        json.dump(stats.model_dump(), f_stats, indent=2, ensure_ascii=False)

    logger.info("Exported release %s -> %s", release, release_dir)
    return {"files": files_path, "mapping": mapping_path, "stats": stats_path}


def _compute_release_stats(records: list[NormalizedFileRecord], release: str) -> ReleaseStats:
    return ReleaseStats(
        release=release,
        project=release_to_project(release),
        total_files=len(records),
        java_files=len(records),
        buggy_files=sum(1 for r in records if r.file_label),
        clean_files=sum(1 for r in records if not r.file_label),
        test_files=sum(1 for r in records if r.is_test_file),
        total_lines=sum(r.total_lines for r in records),
        code_lines=sum(r.code_lines for r in records),
        defect_lines=sum(r.defect_line_count for r in records),
    )


def build_release_manifest(
    all_stats: list[ReleaseStats],
    data_root: str,
) -> ReleaseDatasetManifest:
    """Build a top-level manifest from per-release stats."""
    return ReleaseDatasetManifest(
        data_root=data_root,
        releases=all_stats,
        total_releases=len(all_stats),
        total_files=sum(s.java_files for s in all_stats),
        total_defect_lines=sum(s.defect_lines for s in all_stats),
    )


def export_manifest(manifest: ReleaseDatasetManifest, output_dir: Path) -> Path:
    """Write the dataset manifest JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "manifest.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest.model_dump(), f, indent=2, ensure_ascii=False)
    logger.info("Wrote manifest -> %s", path)
    return path
