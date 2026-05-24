"""Test logger initialisation and log file output."""

import logging
from pathlib import Path

import pytest

from scfd_syn.utils.logging import (
    GENERATION_LOGGER,
    MAIN_LOGGER,
    VALIDATION_LOGGER,
    _INITIALIZED,
    get_generation_logger,
    get_main_logger,
    get_validation_logger,
    setup_logger,
)


@pytest.fixture(autouse=True)
def _reset_loggers():
    """Clear logger registry between tests to allow re-init."""
    _INITIALIZED.clear()
    for name in (MAIN_LOGGER, GENERATION_LOGGER, VALIDATION_LOGGER):
        logger = logging.getLogger(name)
        logger.handlers.clear()
    yield
    _INITIALIZED.clear()


class TestSetupLogger:
    def test_returns_logger(self):
        logger = setup_logger("test.basic")
        assert isinstance(logger, logging.Logger)
        assert logger.name == "test.basic"

    def test_idempotent(self):
        l1 = setup_logger("test.idem")
        l2 = setup_logger("test.idem")
        assert l1 is l2

    def test_file_handler(self, tmp_path: Path):
        log_file = tmp_path / "test.log"
        logger = setup_logger("test.file", log_file=log_file)
        logger.info("hello from test")
        assert log_file.exists()
        content = log_file.read_text()
        assert "hello from test" in content


class TestNamedLoggers:
    def test_main_logger(self):
        logger = get_main_logger()
        assert logger.name == MAIN_LOGGER

    def test_generation_logger(self):
        logger = get_generation_logger()
        assert logger.name == GENERATION_LOGGER

    def test_validation_logger(self):
        logger = get_validation_logger()
        assert logger.name == VALIDATION_LOGGER

    def test_generation_propagates_to_main(self):
        get_main_logger()
        gen = get_generation_logger()
        assert gen.propagate is True
