"""Tests for experiment resume planning."""

from pathlib import Path

from scfd_syn.orchestration.experiment_runner import resume_plan
from scfd_syn.orchestration.round_runner import RoundRunnerConfig, stage_complete


def test_resume_plan_reports_stage_artifacts():
    artifacts = Path("artifacts/test_stage10_resume")
    candidate_path = artifacts / "candidates" / "round_911" / "candidates.jsonl"
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_path.write_text("{}\n", encoding="utf-8")

    cfg = RoundRunnerConfig(round_index=911, artifacts_root=artifacts)

    assert stage_complete(cfg, "candidate_select") is True
    assert stage_complete(cfg, "generation") is False
    plan = resume_plan(round_config=cfg, stages=["candidate_select", "generation"])
    assert plan == {"candidate_select": True, "generation": False}
