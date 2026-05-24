"""Pytest compatibility helpers for the local Windows sandbox.

Pytest creates tmp_path directories with mode=0o700.  In this Codex
Windows sandbox that mode can produce ACLs the current process cannot
read back, causing PermissionError before the actual tests run.
"""

from __future__ import annotations

import os
from pathlib import Path


_ORIGINAL_MKDIR = Path.mkdir


def pytest_configure(config) -> None:
    if os.name != "nt":
        return

    temp_root = Path(__file__).resolve().parents[1] / ".pytest-temproot"
    temp_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PYTEST_DEBUG_TEMPROOT", str(temp_root))
    os.environ.setdefault("TEMP", str(temp_root))
    os.environ.setdefault("TMP", str(temp_root))

    def mkdir_with_windows_acl_safe_mode(
        self: Path,
        mode: int = 0o777,
        parents: bool = False,
        exist_ok: bool = False,
    ):
        if mode == 0o700:
            mode = 0o777
        return _ORIGINAL_MKDIR(self, mode=mode, parents=parents, exist_ok=exist_ok)

    Path.mkdir = mkdir_with_windows_acl_safe_mode

    try:
        import _pytest.tmpdir as pytest_tmpdir

        pytest_tmpdir.get_user_id = lambda: None
    except Exception:
        pass

    config.add_cleanup(lambda: setattr(Path, "mkdir", _ORIGINAL_MKDIR))


def pytest_sessionfinish(session, exitstatus) -> None:
    artifacts = Path(__file__).resolve().parents[1] / "artifacts"
    if not artifacts.exists():
        return
    for child in artifacts.iterdir():
        if not child.is_dir() or not child.name.startswith("test_"):
            continue
        _remove_tree(child)


def _remove_tree(path: Path) -> None:
    for child in path.iterdir():
        if child.is_dir():
            _remove_tree(child)
        else:
            child.unlink(missing_ok=True)
    path.rmdir()
