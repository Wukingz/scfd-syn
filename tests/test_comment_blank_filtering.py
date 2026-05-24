"""Test comment and blank line detection."""

import pytest

from scfd_syn.data.normalizer import normalize_file
from scfd_syn.data.schemas import RawFileRecord


def _make_raw(src: str) -> RawFileRecord:
    return RawFileRecord(file_path="X.java", bug=False, src=src, release="test")


class TestSingleLineComments:
    def test_double_slash(self):
        src = "// this is a comment\nint x = 1;\n"
        result = normalize_file(_make_raw(src), set())
        assert result.lines[0].is_comment is True
        assert result.lines[1].is_comment is False

    def test_double_slash_with_leading_spaces(self):
        src = "   // indented comment\ncode;\n"
        result = normalize_file(_make_raw(src), set())
        assert result.lines[0].is_comment is True


class TestBlockComments:
    def test_multiline_block_comment(self):
        src = "/* start\n * middle\n */\nint x;\n"
        result = normalize_file(_make_raw(src), set())
        assert result.lines[0].is_comment is True
        assert result.lines[1].is_comment is True
        assert result.lines[2].is_comment is True
        assert result.lines[3].is_comment is False

    def test_single_line_block_comment(self):
        src = "/* single line block */\ncode;\n"
        result = normalize_file(_make_raw(src), set())
        assert result.lines[0].is_comment is True
        assert result.lines[1].is_comment is False

    def test_javadoc(self):
        src = "/**\n * Javadoc\n * @param x\n */\nvoid foo() {}\n"
        result = normalize_file(_make_raw(src), set())
        assert all(result.lines[i].is_comment for i in range(4))
        assert result.lines[4].is_comment is False


class TestBlankLines:
    def test_empty_line(self):
        src = "code;\n\nmore;\n"
        result = normalize_file(_make_raw(src), set())
        assert result.lines[1].is_blank is True
        assert result.lines[0].is_blank is False

    def test_whitespace_only(self):
        src = "code;\n   \t  \nmore;\n"
        result = normalize_file(_make_raw(src), set())
        assert result.lines[1].is_blank is True


class TestCodeLineCount:
    def test_code_lines_excludes_comments_and_blanks(self):
        src = "// comment\n\nint x;\n/* block */\nint y;\n"
        result = normalize_file(_make_raw(src), set())
        assert result.total_lines == 5
        assert result.code_lines == 2


class TestTestFileDetection:
    def test_test_in_path(self):
        rec = RawFileRecord(file_path="src/test/FooTest.java", bug=False, src="x;\n", release="t")
        result = normalize_file(rec, set())
        assert result.is_test_file is True

    def test_no_test_in_path(self):
        rec = RawFileRecord(file_path="src/main/Foo.java", bug=False, src="x;\n", release="t")
        result = normalize_file(rec, set())
        assert result.is_test_file is False
