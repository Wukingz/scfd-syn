"""Test AST cache read/write."""

from pathlib import Path

import pytest

from scfd_syn.ast.cache import ASTCache
from scfd_syn.ast.api import build_file_ast_summary
from scfd_syn.ast.schemas import FileASTSummary


SAMPLE_SOURCE = """\
public class CacheTest {
    void hello() {
        System.out.println("hi");
    }
}
"""


@pytest.fixture
def cache(tmp_path: Path) -> ASTCache:
    return ASTCache(tmp_path / "ast_cache")


class TestASTCache:
    def test_has_returns_false_initially(self, cache: ASTCache):
        assert cache.has("deadbeef") is False

    def test_put_and_get(self, cache: ASTCache):
        summary = build_file_ast_summary(SAMPLE_SOURCE, "CacheTest.java", "r1")
        cache.put(summary)
        assert cache.has(summary.source_hash)

        loaded = cache.get(summary.source_hash)
        assert loaded is not None
        assert loaded.file_path == "CacheTest.java"
        assert loaded.parse_success is True
        assert len(loaded.functions) == 1
        assert loaded.functions[0].function_name == "hello"

    def test_get_missing_returns_none(self, cache: ASTCache):
        assert cache.get("nonexistent") is None

    def test_source_hash_deterministic(self, cache: ASTCache):
        h1 = cache.source_hash(SAMPLE_SOURCE)
        h2 = cache.source_hash(SAMPLE_SOURCE)
        assert h1 == h2

    def test_different_source_different_hash(self, cache: ASTCache):
        h1 = cache.source_hash(SAMPLE_SOURCE)
        h2 = cache.source_hash(SAMPLE_SOURCE + " ")
        assert h1 != h2

    def test_symbol_tables_cached(self, cache: ASTCache):
        summary = build_file_ast_summary(SAMPLE_SOURCE, "CacheTest.java", "r1")
        cache.put(summary)
        loaded = cache.get(summary.source_hash)
        assert len(loaded.symbol_tables) == 1
        assert loaded.symbol_tables[0].return_type == "void"

    def test_line_structures_with_meta(self, cache: ASTCache):
        lines_meta = [
            {"original_line_number": 1, "filtered_line_number": None, "source_text": "public class CacheTest {",
             "is_comment": False, "is_blank": False, "line_label": False, "file_label": False},
            {"original_line_number": 2, "filtered_line_number": 1, "source_text": "void hello() {",
             "is_comment": False, "is_blank": False, "line_label": False, "file_label": False},
            {"original_line_number": 3, "filtered_line_number": 2, "source_text": 'System.out.println("hi");',
             "is_comment": False, "is_blank": False, "line_label": True, "file_label": True},
            {"original_line_number": 4, "filtered_line_number": 3, "source_text": "}",
             "is_comment": False, "is_blank": False, "line_label": False, "file_label": False},
            {"original_line_number": 5, "filtered_line_number": 4, "source_text": "}",
             "is_comment": False, "is_blank": False, "line_label": False, "file_label": False},
        ]
        summary = build_file_ast_summary(SAMPLE_SOURCE, "CT.java", "r1", lines_meta)
        cache.put(summary)
        loaded = cache.get(summary.source_hash)
        assert len(loaded.line_structures) > 0
        defect_lines = [ls for ls in loaded.line_structures if ls.line_label]
        assert len(defect_lines) == 1
        assert defect_lines[0].original_line_number == 3
