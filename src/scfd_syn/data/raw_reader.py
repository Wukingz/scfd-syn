"""Low-level readers for the original file-level and line-level CSVs."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from scfd_syn.data.schemas import RawDefectLineRecord, RawFileRecord

logger = logging.getLogger("scfd_syn.data")


def read_file_level_csv(path: Path, release: str) -> list[RawFileRecord]:
    """Read a file-level ground-truth CSV and return typed records.

    Columns expected: File, Bug, SRC.
    """
    logger.info("Reading file-level CSV: %s", path)
    df = pd.read_csv(path, encoding="latin")
    df = df.fillna("")

    records: list[RawFileRecord] = []
    for _, row in df.iterrows():
        filename = str(row["File"])
        if ".java" not in filename:
            continue
        records.append(
            RawFileRecord(
                file_path=filename,
                bug=bool(row["Bug"]),
                src=str(row["SRC"]),
                release=release,
            )
        )
    logger.info("  -> %d Java files (of %d total rows)", len(records), len(df))
    return records


def read_line_level_csv(path: Path, release: str) -> list[RawDefectLineRecord]:
    """Read a line-level defective-lines CSV and return typed records.

    Columns expected: File, Line_number, SRC.
    """
    logger.info("Reading line-level CSV: %s", path)
    df = pd.read_csv(path, encoding="latin")
    df = df.fillna("")

    records: list[RawDefectLineRecord] = []
    for _, row in df.iterrows():
        records.append(
            RawDefectLineRecord(
                file_path=str(row["File"]),
                line_number=int(row["Line_number"]),
                src=str(row["SRC"]),
                release=release,
            )
        )
    logger.info("  -> %d defective line records across %d files",
                len(records), df["File"].nunique())
    return records
