"""Test that line-level defect labels are correctly back-patched onto file source."""

import pytest

from scfd_syn.data.normalizer import normalize_file
from scfd_syn.data.schemas import RawFileRecord


def _make_raw(src: str, bug: bool = True) -> RawFileRecord:
    return RawFileRecord(file_path="Foo.java", bug=bug, src=src, release="test")


class TestDefectLabelAlignment:
    def test_single_defect_line(self):
        src = "line1\nline2\nline3\n"
        rec = _make_raw(src)
        result = normalize_file(rec, defect_lines_for_file={2})
        labels = [(ln.original_line_number, ln.line_label) for ln in result.lines]
        assert labels == [(1, False), (2, True), (3, False)]
        assert result.defect_line_count == 1

    def test_multiple_defect_lines(self):
        src = "a\nb\nc\nd\ne\n"
        result = normalize_file(_make_raw(src), {1, 3, 5})
        defect_lns = [ln.original_line_number for ln in result.lines if ln.line_label]
        assert defect_lns == [1, 3, 5]
        assert result.defect_line_count == 3

    def test_no_defect_lines(self):
        src = "clean\ncode\n"
        result = normalize_file(_make_raw(src, bug=False), set())
        assert result.defect_line_count == 0
        assert all(not ln.line_label for ln in result.lines)

    def test_defect_on_comment_line(self):
        """Defect labels come from the original line numbers,
        so they can land on comment lines."""
        src = "// comment\ncode\n"
        result = normalize_file(_make_raw(src), {1})
        assert result.lines[0].line_label is True
        assert result.lines[0].is_comment is True

    def test_file_label_preserved(self):
        result_buggy = normalize_file(_make_raw("x\n", bug=True), set())
        result_clean = normalize_file(_make_raw("x\n", bug=False), set())
        assert result_buggy.file_label is True
        assert result_clean.file_label is False
