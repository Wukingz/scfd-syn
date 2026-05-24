"""Test I/O utility functions."""

from pathlib import Path

import pytest

from scfd_syn.utils.io import (
    read_json, write_json,
    read_jsonl, write_jsonl,
    read_yaml, write_yaml,
    read_text, write_text,
)


@pytest.fixture
def work_dir(tmp_path: Path) -> Path:
    return tmp_path


class TestJson:
    def test_roundtrip(self, work_dir: Path):
        data = {"key": "value", "nums": [1, 2, 3]}
        path = write_json(work_dir / "test.json", data)
        loaded = read_json(path)
        assert loaded == data

    def test_unicode(self, work_dir: Path):
        data = {"msg": "中文测试"}
        path = write_json(work_dir / "cn.json", data)
        loaded = read_json(path)
        assert loaded["msg"] == "中文测试"


class TestJsonl:
    def test_roundtrip(self, work_dir: Path):
        records = [{"id": 1, "v": "a"}, {"id": 2, "v": "b"}]
        path = write_jsonl(work_dir / "test.jsonl", records)
        loaded = read_jsonl(path)
        assert loaded == records

    def test_empty(self, work_dir: Path):
        path = write_jsonl(work_dir / "empty.jsonl", [])
        assert read_jsonl(path) == []


class TestYaml:
    def test_roundtrip(self, work_dir: Path):
        data = {"section": {"key": "val", "nested": [1, 2]}}
        path = write_yaml(work_dir / "test.yaml", data)
        loaded = read_yaml(path)
        assert loaded == data


class TestText:
    def test_roundtrip(self, work_dir: Path):
        text = "line1\nline2\n"
        path = write_text(work_dir / "test.txt", text)
        assert read_text(path) == text

    def test_creates_parent(self, work_dir: Path):
        path = write_text(work_dir / "sub" / "deep" / "file.txt", "ok")
        assert path.exists()
        assert read_text(path) == "ok"
