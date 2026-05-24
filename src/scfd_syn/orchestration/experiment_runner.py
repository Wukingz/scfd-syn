"""Multi-round experiment runner with resume support."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from scfd_syn.orchestration.round_runner import RoundRunnerConfig, run_round, stage_complete
from scfd_syn.schemas.orchestration import RoundSummary
from scfd_syn.utils.io import write_json


class ExperimentRunnerConfig(BaseModel):
    max_rounds: int = Field(default=1, ge=1)
    start_round: int = Field(default=0, ge=0)
    early_stop_no_failures: bool = False
    min_accepted_samples: int = 0
    round_config: RoundRunnerConfig = Field(default_factory=RoundRunnerConfig)
    report_dir: Path = Path("artifacts/experiments")


def run_experiment(config: ExperimentRunnerConfig) -> dict[str, Any]:
    started = datetime.now(timezone.utc)
    summaries: list[RoundSummary] = []
    for round_index in range(config.start_round, config.max_rounds):
        round_cfg = config.round_config.model_copy(update={"round_index": round_index})
        summary = run_round(round_cfg)
        summaries.append(summary)
        if _should_stop(summary, config):
            break

    report = {
        "started_at": started.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "rounds_requested": config.max_rounds,
        "rounds_completed": len(summaries),
        "round_summaries": [summary.model_dump(mode="json") for summary in summaries],
    }
    write_json(config.report_dir / "experiment_summary.json", report)
    return report


def resume_plan(
    *,
    round_config: RoundRunnerConfig,
    stages: list[str] | None = None,
) -> dict[str, bool]:
    """Return which stages already have their cache artifact for a round."""
    stage_names = stages or [
        "candidate_select",
        "template_build",
        "generation",
        "validation",
        "training_build",
        "feedback",
    ]
    return {stage: stage_complete(round_config, stage) for stage in stage_names}


def _should_stop(summary: RoundSummary, config: ExperimentRunnerConfig) -> bool:
    if config.min_accepted_samples and summary.samples_accepted < config.min_accepted_samples:
        return True
    if config.early_stop_no_failures:
        feedback_stage = next((res for res in summary.stage_results if res.stage.value == "feedback"), None)
        return bool(feedback_stage and feedback_stage.record_count == 0)
    return False
