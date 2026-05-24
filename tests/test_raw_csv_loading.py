"""Test raw CSV reading for file-level and line-level data."""

from pathlib import Path

import pytest

from scfd_syn.data.raw_reader import read_file_level_csv, read_line_level_csv


@pytest.fixture
def sample_file_level_csv(tmp_path: Path) -> Path:
    csv = tmp_path / "test_file_level.csv"
    csv.write_text(
        'File,Bug,SRC\n'
        'org/example/Foo.java,true,"public class Foo {\n  int x = 1;\n}\n"\n'
        'org/example/Bar.java,false,"public class Bar {\n  int y = 2;\n}\n"\n'
        'README.md,false,"not java"\n',
        encoding="latin-1",
    )
    return csv


@pytest.fixture
def sample_line_level_csv(tmp_path: Path) -> Path:
    csv = tmp_path / "test_line_level.csv"
    csv.write_text(
        "File,Line_number,SRC\n"
        "org/example/Foo.java,2,  int x = 1;\n",
        encoding="latin-1",
    )
    return csv


class TestReadFileLevelCsv:
    def test_reads_java_only(self, sample_file_level_csv: Path):
        records = read_file_level_csv(sample_file_level_csv, "test-1.0")
        assert len(records) == 2
        assert all(r.release == "test-1.0" for r in records)

    def test_filters_non_java(self, sample_file_level_csv: Path):
        records = read_file_level_csv(sample_file_level_csv, "test-1.0")
        paths = [r.file_path for r in records]
        assert "README.md" not in paths

    def test_bug_label(self, sample_file_level_csv: Path):
        records = read_file_level_csv(sample_file_level_csv, "test-1.0")
        foo = [r for r in records if "Foo" in r.file_path][0]
        bar = [r for r in records if "Bar" in r.file_path][0]
        assert foo.bug is True
        assert bar.bug is False


class TestReadLineLevelCsv:
    def test_reads_defect_lines(self, sample_line_level_csv: Path):
        records = read_line_level_csv(sample_line_level_csv, "test-1.0")
        assert len(records) == 1
        assert records[0].line_number == 2
        assert records[0].file_path == "org/example/Foo.java"
