"""AST cache: store/restore FileASTSummary keyed by source hash."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from scfd_syn.ast.schemas import FileASTSummary
from scfd_syn.utils.hash import hash_string

logger = logging.getLogger("scfd_syn.ast")


class ASTCache:
    """Disk-backed cache of FileASTSummary objects.

    Layout::

        cache_dir/
          {source_hash[:2]}/
            {source_hash}.json
    """

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir

    def _path_for(self, source_hash: str) -> Path:
        return self.cache_dir / source_hash[:2] / f"{source_hash}.json"

    def has(self, source_hash: str) -> bool:
        return self._path_for(source_hash).exists()

    def get(self, source_hash: str) -> FileASTSummary | None:
        p = self._path_for(source_hash)
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return FileASTSummary.model_validate(data)
        except Exception as e:
            logger.warning("Cache read error for %s: %s", source_hash, e)
            return None

    def put(self, summary: FileASTSummary) -> Path:
        p = self._path_for(summary.source_hash)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            summary.model_dump_json(indent=None),
            encoding="utf-8",
        )
        return p

    def source_hash(self, source: str) -> str:
        return hash_string(source)
