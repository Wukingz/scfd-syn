"""Unified logging setup with separate loggers for main, generation, and validation."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_INITIALIZED: set[str] = set()

MAIN_LOGGER = "scfd_syn"
GENERATION_LOGGER = "scfd_syn.generation"
VALIDATION_LOGGER = "scfd_syn.validation"

_DEFAULT_FORMAT = "%(asctime)s [%(name)s] %(levelname)s  %(message)s"
_DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logger(
    name: str = MAIN_LOGGER,
    *,
    level: int = logging.INFO,
    log_file: Path | None = None,
    fmt: str = _DEFAULT_FORMAT,
) -> logging.Logger:
    """Initialise and return a named logger (idempotent per name)."""
    if name in _INITIALIZED:
        return logging.getLogger(name)

    logger = logging.getLogger(name)
    # Remove any pre-existing handlers to avoid duplicates on re-import
    logger.handlers.clear()
    logger.setLevel(level)
    logger.propagate = name.startswith(f"{MAIN_LOGGER}.") and MAIN_LOGGER in _INITIALIZED

    formatter = logging.Formatter(fmt, datefmt=_DEFAULT_DATE_FORMAT)

    if not logger.propagate:
        console = logging.StreamHandler(sys.stderr)
        console.setFormatter(formatter)
        logger.addHandler(console)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    _INITIALIZED.add(name)

    # Also silence the root logger to prevent any stray handlers from
    # duplicating output.  Only do this once.
    if "root" not in _INITIALIZED:
        root = logging.getLogger()
        root.handlers.clear()
        root.setLevel(logging.WARNING)
        _INITIALIZED.add("root")

    return logger


def get_main_logger(**kwargs) -> logging.Logger:
    return setup_logger(MAIN_LOGGER, **kwargs)


def get_generation_logger(**kwargs) -> logging.Logger:
    return setup_logger(GENERATION_LOGGER, **kwargs)


def get_validation_logger(**kwargs) -> logging.Logger:
    return setup_logger(VALIDATION_LOGGER, **kwargs)
