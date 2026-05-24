"""Test original -> filtered line number mapping."""

import pytest

from scfd_syn.data.normalizer import normalize_file
from scfd_syn.data.schemas import RawFileRecord


def _make_raw(src: str) -> RawFileRecord:
    return RawFileRecord(file_path="M.java", bug=False, src=src, release="test")


class TestLineNumberMapping:
    def test_all_code_lines(self):
        src = "int a;\nint b;\nint c;\n"
        result = normalize_file(_make_raw(src), set())
        for ln in result.lines:
            assert ln.filtered_line_number == ln.original_line_number

    def test_comment_skipped_in_filtered(self):
        src = "// comment\nint a;\nint b;\n"
        result = normalize_file(_make_raw(src), set())
        assert result.lines[0].filtered_line_number is None
        assert result.lines[1].filtered_line_number == 1
        assert result.lines[2].filtered_line_number == 2

    def test_blank_skipped_in_filtered(self):
        src = "int a;\n\nint b;\n"
        result = normalize_file(_make_raw(src), set())
        assert result.lines[0].filtered_line_number == 1
        assert result.lines[1].filtered_line_number is None
        assert result.lines[2].filtered_line_number == 2

    def test_mixed_comments_blanks_code(self):
        src = "// header\n\nint x;\n/* block */\nint y;\n\n"
        result = normalize_file(_make_raw(src), set())
        filtered = [(ln.original_line_number, ln.filtered_line_number) for ln in result.lines]
        assert filtered == [
            (1, None),   # comment
            (2, None),   # blank
            (3, 1),      # code
            (4, None),   # block comment
            (5, 2),      # code
            (6, None),   # blank
        ]

    def test_mapping_list_matches_lines(self):
        src = "// c\ncode;\n\n"
        result = normalize_file(_make_raw(src), set())
        assert len(result.line_number_map) == len(result.lines)
        for line_rec, map_rec in zip(result.lines, result.line_number_map):
            assert line_rec.original_line_number == map_rec.original_line_number
            assert line_rec.filtered_line_number == map_rec.filtered_line_number
            assert line_rec.is_comment == map_rec.is_comment
            assert line_rec.is_blank == map_rec.is_blank

    def test_filtered_count_equals_code_lines(self):
        src = "// a\nb;\nc;\n// d\ne;\n\n"
        result = normalize_file(_make_raw(src), set())
        max_filtered = max(
            (ln.filtered_line_number for ln in result.lines if ln.filtered_line_number is not None),
            default=0,
        )
        assert max_filtered == result.code_lines
