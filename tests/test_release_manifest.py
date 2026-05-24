"""Test release discovery, stats computation, and manifest building."""

from pathlib import Path

import pytest

from scfd_syn.data.exporter import _compute_release_stats, build_release_manifest, export_manifest
from scfd_syn.data.normalizer import normalize_file
from scfd_syn.data.release_loader import discover_releases, release_to_project
from scfd_syn.data.schemas import NormalizedFileRecord, RawFileRecord, ReleaseStats


@pytest.fixture
def fake_dataset(tmp_path: Path) -> Path:
    """Create a minimal fake dataset structure."""
    root = tmp_path / "Dataset"
    fl = root / "File-level"
    ll = root / "Line-level"
    fl.mkdir(parents=True)
    ll.mkdir(parents=True)

    fl_csv = (
        'File,Bug,SRC\n'
        'src/Foo.java,true,"int a = 1;\nint b = 2;\n"\n'
        'src/Bar.java,false,"int c = 3;\n"\n'
    )
    (fl / "testproj-1.0_ground-truth-files_dataset.csv").write_text(fl_csv, encoding="latin-1")
    (fl / "testproj-2.0_ground-truth-files_dataset.csv").write_text(fl_csv, encoding="latin-1")

    ll_csv = (
        "File,Line_number,SRC\n"
        "src/Foo.java,2,int b = 2;\n"
    )
    (ll / "testproj-1.0_defective_lines_dataset.csv").write_text(ll_csv, encoding="latin-1")
    (ll / "testproj-2.0_defective_lines_dataset.csv").write_text(ll_csv, encoding="latin-1")

    return root


class TestDiscoverReleases:
    def test_finds_releases(self, fake_dataset: Path):
        releases = discover_releases(fake_dataset)
        assert releases == ["testproj-1.0", "testproj-2.0"]

    def test_missing_dir_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            discover_releases(tmp_path / "nonexistent")


class TestReleaseToProject:
    def test_simple(self):
        assert release_to_project("activemq-5.0.0") == "activemq"

    def test_groovy(self):
        assert release_to_project("groovy-1_5_7") == "groovy"

    def test_hbase(self):
        assert release_to_project("hbase-0.94.0") == "hbase"


class TestComputeReleaseStats:
    def test_stats(self):
        src = "// comment\nint x;\nint y;\n"
        rec = RawFileRecord(file_path="Foo.java", bug=True, src=src, release="r1")
        nf = normalize_file(rec, {2})
        stats = _compute_release_stats([nf], "r1")
        assert stats.java_files == 1
        assert stats.buggy_files == 1
        assert stats.code_lines == 2
        assert stats.defect_lines == 1


class TestBuildManifest:
    def test_aggregation(self):
        s1 = ReleaseStats(release="r1", project="p", java_files=10, defect_lines=5)
        s2 = ReleaseStats(release="r2", project="p", java_files=20, defect_lines=15)
        manifest = build_release_manifest([s1, s2], "/data")
        assert manifest.total_releases == 2
        assert manifest.total_files == 30
        assert manifest.total_defect_lines == 20


class TestExportManifest:
    def test_writes_json(self, tmp_path: Path):
        s = ReleaseStats(release="r1", project="p", java_files=5, defect_lines=2)
        manifest = build_release_manifest([s], "/data")
        path = export_manifest(manifest, tmp_path)
        assert path.exists()
        import json
        data = json.loads(path.read_text())
        assert data["total_releases"] == 1
