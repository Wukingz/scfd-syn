"""Test ArtifactManager directory layout and helpers."""

from pathlib import Path

import pytest

from scfd_syn.artifacts.manager import ArtifactManager
from scfd_syn.schemas.base import StageName


@pytest.fixture
def manager(tmp_path: Path) -> ArtifactManager:
    return ArtifactManager(artifacts_root=tmp_path / "artifacts", run_id="run-001")


class TestArtifactManager:
    def test_run_dir(self, manager: ArtifactManager):
        assert manager.run_dir.name == "run-001"

    def test_round_dir(self, manager: ArtifactManager):
        rd = manager.round_dir(2)
        assert rd.name == "round_2"
        assert rd.parent == manager.run_dir

    def test_stage_dir(self, manager: ArtifactManager):
        sd = manager.stage_dir(0, StageName.GENERATION)
        assert sd.name == "generation"
        assert sd.parent.name == "round_0"

    def test_ensure_dirs_creates_layout(self, manager: ArtifactManager):
        manager.ensure_dirs(0)
        assert manager.log_dir().exists()
        assert manager.report_dir().exists()
        assert manager.stage_dir(0, StageName.GENERATION).exists()
        assert manager.stage_dir(0, StageName.VALIDATION).exists()

    def test_latest_stage_artifact_empty(self, manager: ArtifactManager):
        manager.ensure_dirs(0)
        assert manager.latest_stage_artifact(0, StageName.GENERATION) is None

    def test_latest_stage_artifact_finds_file(self, manager: ArtifactManager):
        manager.ensure_dirs(0)
        sd = manager.stage_dir(0, StageName.GENERATION)
        (sd / "samples.jsonl").write_text("{}\n")
        result = manager.latest_stage_artifact(0, StageName.GENERATION)
        assert result is not None
        assert result.name == "samples.jsonl"
