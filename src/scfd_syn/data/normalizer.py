"""Normalize raw file-level + line-level data into annotated per-line records.

Key responsibilities:
- Split source into lines, detect comments and blanks
- Assign original_line_number (1-based in raw source)
- Back-patch defect labels from line-level data
- Compute filtered_line_number (1-based among non-comment non-blank lines)
- Build the original->filtered line number mapping
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from scfd_syn.data.schemas import (
    LineNumberMapping,
    NormalizedFileRecord,
    NormalizedLineRecord,
    RawDefectLineRecord,
    RawFileRecord,
)

logger = logging.getLogger("scfd_syn.data")


def _extract_block_comment_lines(source: str) -> set[str]:
    """Extract all lines that belong to /* ... */ block comments.

    Returns a set of stripped line strings so individual lines can be
    matched against it.  This mirrors the approach used in both reference
    scripts.
    """
    blocks = re.findall(r"/\*[\s\S]*?\*/", source, re.DOTALL)
    comment_lines: set[str] = set()
    for block in blocks:
        for line in block.split("\n"):
            stripped = line.strip()
            if stripped:
                comment_lines.add(stripped)
    return comment_lines


def _is_comment_line(stripped: str, block_comment_lines: set[str]) -> bool:
    if not stripped:
        return False
    if stripped.startswith("//"):
        return True
    if stripped in block_comment_lines:
        return True
    return False


def _is_blank_line(stripped: str) -> bool:
    return len(stripped) == 0


def _is_test_file(file_path: str) -> bool:
    return "test" in file_path.lower()


def normalize_file(
    raw_file: RawFileRecord,
    defect_lines_for_file: set[int],
) -> NormalizedFileRecord:
    """Normalize a single file: annotate every line, build line-number mapping."""
    source = raw_file.src
    raw_lines = source.splitlines()

    block_comment_lines = _extract_block_comment_lines(source)

    normalized_lines: list[NormalizedLineRecord] = []
    line_map: list[LineNumberMapping] = []
    filtered_counter = 0
    defect_count = 0

    for idx, raw_line in enumerate(raw_lines):
        original_ln = idx + 1
        stripped = raw_line.strip()

        is_comment = _is_comment_line(stripped, block_comment_lines)
        is_blank = _is_blank_line(stripped)

        filtered_ln: int | None = None
        if not is_comment and not is_blank:
            filtered_counter += 1
            filtered_ln = filtered_counter

        is_defective = original_ln in defect_lines_for_file
        if is_defective:
            defect_count += 1

        normalized_lines.append(
            NormalizedLineRecord(
                original_line_number=original_ln,
                filtered_line_number=filtered_ln,
                source_text=stripped,
                is_comment=is_comment,
                is_blank=is_blank,
                line_label=is_defective,
            )
        )
        line_map.append(
            LineNumberMapping(
                original_line_number=original_ln,
                filtered_line_number=filtered_ln,
                is_comment=is_comment,
                is_blank=is_blank,
            )
        )

    return NormalizedFileRecord(
        file_path=raw_file.file_path,
        release=raw_file.release,
        file_label=raw_file.bug,
        is_test_file=_is_test_file(raw_file.file_path),
        total_lines=len(raw_lines),
        code_lines=filtered_counter,
        defect_line_count=defect_count,
        lines=normalized_lines,
        line_number_map=line_map,
    )


def normalize_release(
    file_records: list[RawFileRecord],
    defect_records: list[RawDefectLineRecord],
) -> list[NormalizedFileRecord]:
    """Normalize all files in a release.

    Aligns file-level source with line-level defect labels.
    """
    defect_index: dict[str, set[int]] = {}
    for dr in defect_records:
        defect_index.setdefault(dr.file_path, set()).add(dr.line_number)

    results: list[NormalizedFileRecord] = []
    for fr in file_records:
        defect_set = defect_index.get(fr.file_path, set())
        nf = normalize_file(fr, defect_set)
        results.append(nf)

    logger.info(
        "Normalized release %s: %d files, %d code lines, %d defect lines",
        file_records[0].release if file_records else "?",
        len(results),
        sum(r.code_lines for r in results),
        sum(r.defect_line_count for r in results),
    )
    return results
