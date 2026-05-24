"""Discover releases and load raw data for a given dataset root."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from scfd_syn.data.raw_reader import read_file_level_csv, read_line_level_csv
from scfd_syn.data.schemas import RawDefectLineRecord, RawFileRecord

logger = logging.getLogger("scfd_syn.data")

FILE_LEVEL_SUFFIX = "_ground-truth-files_dataset.csv"
LINE_LEVEL_SUFFIX = "_defective_lines_dataset.csv"


def discover_releases(data_root: Path) -> list[str]:
    """Scan File-level directory and return sorted release names."""
    file_level_dir = data_root / "File-level"
    if not file_level_dir.exists():
        raise FileNotFoundError(f"File-level directory not found: {file_level_dir}")

    releases: list[str] = []
    for csv_path in sorted(file_level_dir.glob(f"*{FILE_LEVEL_SUFFIX}")):
        release_name = csv_path.name.replace(FILE_LEVEL_SUFFIX, "")
        releases.append(release_name)

    logger.info("Discovered %d releases in %s", len(releases), data_root)
    return releases


def release_to_project(release: str) -> str:
    """Extract project name from release string (e.g. 'activemq-5.0.0' -> 'activemq')."""
    match = re.match(r"^([a-zA-Z]+)", release)
    return match.group(1) if match else release


def load_file_level_release(data_root: Path, release: str) -> list[RawFileRecord]:
    """Load file-level data for a single release."""
    path = data_root / "File-level" / f"{release}{FILE_LEVEL_SUFFIX}"
    if not path.exists():
        raise FileNotFoundError(f"File-level CSV not found: {path}")
    return read_file_level_csv(path, release)


def load_line_level_release(data_root: Path, release: str) -> list[RawDefectLineRecord]:
    """Load line-level defective lines for a single release."""
    path = data_root / "Line-level" / f"{release}{LINE_LEVEL_SUFFIX}"
    if not path.exists():
        raise FileNotFoundError(f"Line-level CSV not found: {path}")
    return read_line_level_csv(path, release)
