"""Round-based orchestration for one SCFD-Syn feedback loop."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from scfd_syn.candidate.api import export_candidates, select_and_sample
from scfd_syn.candidate.sampler import BudgetConfig
from scfd_syn.candidate.scorer import ScoringConfig
from scfd_syn.candidate.weights import WeightTable, default_weights, load_weights
from scfd_syn.catalog.loader import load_catalog
from scfd_syn.feedback.controller import FeedbackControllerConfig, run_feedback_controller
from scfd_syn.feedback.arm_reward_builder import build_arm_rewards_from_artifacts
from scfd_syn.generation.client import DryRunLLMClient, LLMClient, LLMClientConfig, OpenAIChatClient
from scfd_syn.generation.example_pool import ExamplePool
from scfd_syn.generation.runner import GenerationRunConfig, run_generation_from_artifacts
from scfd_syn.policy.runtime import DEFAULT_DEFECT_PROFILE_PATH, build_runtime_policy
from scfd_syn.schemas.base import StageName, StageResult
from scfd_syn.schemas.feedback import FeedbackDirective
from scfd_syn.schemas.orchestration import RoundSummary
from scfd_syn.template.api import build_and_export_templates
from scfd_syn.training.runner import TrainingRunConfig, run_training
from scfd_syn.orchestration.v2_audit import write_v2_chain_audit
from scfd_syn.utils.io import read_json, read_jsonl, read_yaml, write_json, write_jsonl
from scfd_syn.validation.finalize import finalize_samples
from scfd_syn.project_context.runner import load_build_results, run_project_context_build
from scfd_syn.schemas.project_context import BuildStatus
from scfd_syn.validation.label_alignment import build_mapping_index
from scfd_syn.validation.orchestrator import validate_from_artifacts


class RoundRunnerConfig(BaseModel):
    round_index: int = 0
    project: str = "activemq"
    release: str = "activemq-5.0.0"
    artifacts_root: Path = Path("artifacts")
    config_dir: Path = Path("configs")
    normalized_dir: Path = Path("artifacts/normalized")
    ast_cache_dir: Path = Path("artifacts/ast_cache")
    allow_on_demand_ast: bool = True
    selection_mode: str = "topk_ast"
    shallow_top_k: int | None = None
    catalog_file: Path = Path("configs/target_types/catalog.yaml")
    reference_root: Path | None = Path("/root/BAFLineDP-main")
    dry_run_generation: bool = True
    invoke_predictor: bool = True
    limit: int | None = None
    resume: bool = True
    resume_from_stage: str | None = None
    examples_file: Path | None = None
    predictions_path: Path | None = None
    weights_file: Path | None = None
    baseline_metrics_path: Path | None = None
    full_metrics_path: Path | None = None
    enable_v2_policy: bool = True
    defect_profile_path: Path | None = DEFAULT_DEFECT_PROFILE_PATH
    pattern_policy_file: Path | None = None
    project_profile_path: Path | None = None
    final_target_count: int | None = None
    final_max_risk: str | None = None
    final_min_realism_score: int = 0
    project_build_profile: Path | None = None
    project_build_results_path: Path | None = None
    require_project_context_build: bool = True
    allow_uncompiled: bool = False
    run_project_tests: bool = False
    build_workers: int = 1
    build_qualified_pool_path: Path | None = None
    excluded_files_path: Path | None = None
    stop_after_project_context_build: bool = False
    retry_temperature_step: float = 0.05
    output_dir: Path = Path("artifacts/rounds")


STAGE_ORDER = [
    "catalog",
    "candidate_select",
    "template_build",
    "generation",
    "validation",
    "project_context_build",
    "finalize",
    "training_build",
    "feedback",
]


def run_round(config: RoundRunnerConfig, *, client: LLMClient | None = None) -> RoundSummary:
    """Execute or resume one pipeline round."""
    started = datetime.now(timezone.utc)
    stage_results: list[StageResult] = []
    round_dir = config.output_dir / f"round_{config.round_index}"
    round_dir.mkdir(parents=True, exist_ok=True)

    catalog = load_catalog(config.catalog_file)
    weight_table = _load_round_weights(config, catalog)
    arm_overrides = _load_arm_weight_overrides(config)
    pattern_policy, operator_router = build_runtime_policy(
        enabled=config.enable_v2_policy,
        defect_profile_path=config.defect_profile_path,
        pattern_policy_file=config.pattern_policy_file,
        project_profile_path=config.project_profile_path,
        arm_weight_overrides=arm_overrides,
    )
    stage_results.append(_stage_result(StageName.CATALOG_LOAD, True, round_dir, len(catalog.families)))

    candidates_dir = config.artifacts_root / "candidates" / f"round_{config.round_index}"
    if _should_run(config, "candidate_select", candidates_dir / "candidates.jsonl"):
        sampled, report = select_and_sample(
            normalized_dir=config.normalized_dir,
            cache_dir=config.ast_cache_dir,
            catalog=catalog,
            releases=[config.release],
            weight_table=weight_table,
            scoring_config=ScoringConfig.from_dict(_candidate_cfg(config).get("scoring", {})),
            budget_config=BudgetConfig.from_dict(_candidate_cfg(config).get("budget", {})),
            pattern_policy=pattern_policy,
            operator_router=operator_router,
            context_before=int(_candidate_cfg(config).get("context_lines_before", 5)),
            context_after=int(_candidate_cfg(config).get("context_lines_after", 5)),
            limit=config.limit,
            allow_on_demand_ast=config.allow_on_demand_ast,
            selection_mode=config.selection_mode,
            shallow_top_k=config.shallow_top_k,
        )
        export_candidates(sampled, report, candidates_dir)
    if config.excluded_files_path is not None:
        _filter_build_loop_candidates(candidates_dir / "candidates.jsonl", config.excluded_files_path)
    candidate_count = _jsonl_count(candidates_dir / "candidates.jsonl")
    stage_results.append(_stage_result(StageName.CANDIDATE_SELECT, True, candidates_dir, candidate_count))

    templates_dir = config.artifacts_root / "templates" / f"round_{config.round_index}"
    if _should_run(config, "template_build", templates_dir / "templates.jsonl"):
        build_and_export_templates(candidates_dir / "candidates.jsonl", templates_dir, limit=None)
    template_count = _jsonl_count(templates_dir / "templates.jsonl")
    stage_results.append(_stage_result(StageName.TEMPLATE_BUILD, True, templates_dir, template_count))

    generation_dir = config.artifacts_root / "generation" / f"round_{config.round_index}"
    if _should_run(config, "generation", generation_dir / "generated_samples.jsonl"):
        run_generation_from_artifacts(
            templates_dir / "templates.jsonl",
            generation_dir,
            client or _generation_client(config),
            example_pool=ExamplePool.from_jsonl(config.examples_file) if config.examples_file else ExamplePool(),
            weight_table=weight_table,
            config=GenerationRunConfig(
                round_index=config.round_index,
                limit=config.limit,
                project_profile_path=config.project_profile_path,
                retry_temperature_step=config.retry_temperature_step,
            ),
        )
    generated_count = _jsonl_count(generation_dir / "generated_samples.jsonl")
    stage_results.append(_stage_result(StageName.GENERATION, True, generation_dir, generated_count))

    validation_dir = config.artifacts_root / "validation" / f"round_{config.round_index}"
    if _should_run(config, "validation", validation_dir / "validation_reports.jsonl"):
        mapping = build_mapping_index(config.normalized_dir / config.release)
        validate_from_artifacts(
            generation_dir / "generated_samples.jsonl",
            templates_dir / "templates.jsonl",
            validation_dir,
            mapping,
            pattern_policy=pattern_policy,
        )
    accepted_count = _jsonl_count(validation_dir / "accepted_samples.jsonl")
    rejected_count = _jsonl_count(validation_dir / "rejected_samples.jsonl")
    stage_results.append(_stage_result(StageName.VALIDATION, True, validation_dir, accepted_count + rejected_count))

    build_results_path = config.project_build_results_path
    build_dir = config.artifacts_root / "project_context_build" / f"round_{config.round_index}"
    build_required = config.require_project_context_build and not config.allow_uncompiled
    if config.final_target_count is not None and build_required and build_results_path is None and config.project_build_profile is None:
        raise ValueError(
            "final_target_count requires a project build profile or canonical build results; "
            "use allow_uncompiled only for a non-formal legacy run"
        )
    if config.project_build_profile is not None:
        quality_path = validation_dir / "quality_passed_samples.jsonl"
        if not quality_path.exists():
            quality_path = validation_dir / "accepted_samples.jsonl"
        if _should_run(config, "project_context_build", build_dir / "build_results.jsonl"):
            run_project_context_build(
                quality_path,
                config.project_build_profile,
                build_dir,
                resume=config.resume,
                run_tests=config.run_project_tests,
                workers=config.build_workers,
            )
        build_results_path = build_dir / "build_results.jsonl"
    if build_results_path is not None:
        build_summary = _read_json_if_exists(build_results_path.parent / "build_summary.json")
        stage_results.append(_stage_result(
            StageName.PROJECT_CONTEXT_BUILD,
            True,
            build_results_path.parent,
            int(build_summary.get("total", _jsonl_count(build_results_path))),
            metrics={
                "status_counts": build_summary.get("status_counts", {}),
                "build_pass_rate": build_summary.get("build_pass_rate", 0.0),
                "test_evidence_count": build_summary.get("test_evidence_count", 0),
            },
        ))
    if config.stop_after_project_context_build:
        summary = RoundSummary(
            round_index=config.round_index,
            started_at=started,
            finished_at=datetime.now(timezone.utc),
            stage_results=stage_results,
            candidates_selected=candidate_count,
            samples_generated=generated_count,
            samples_accepted=accepted_count,
            samples_rejected=rejected_count,
            notes="round stopped after project-context build for build-qualified backfill",
        )
        write_json(round_dir / "round_summary.json", summary.model_dump(mode="json"))
        return summary

    final_target_count = config.final_target_count
    if final_target_count is None and build_results_path is not None:
        final_target_count = sum(
            result.status == BuildStatus.BUILD_PASS
            for result in load_build_results(build_results_path).values()
        )
        if final_target_count <= 0:
            raise ValueError("project-context build produced no BUILD_PASS candidates")
    if final_target_count is not None:
        if _should_run(config, "finalize", validation_dir / "final_sampling_summary.json"):
            finalize_samples(
                validation_dir / "quality_passed_samples.jsonl",
                validation_dir,
                pattern_policy=pattern_policy,
                target_count=final_target_count,
                max_risk=config.final_max_risk,
                min_realism_score=config.final_min_realism_score,
                project_context_build_results=build_results_path,
                allow_uncompiled=config.allow_uncompiled,
            )
        accepted_count = _jsonl_count(validation_dir / "accepted_samples.jsonl")
        stage_results.append(_stage_result(StageName.FINALIZE, True, validation_dir, accepted_count))

    training_dir = config.artifacts_root / "training" / f"round_{config.round_index}"
    if _should_run(config, "training_build", training_dir / "training_summary.json"):
        run_training(
            TrainingRunConfig(
                release=config.release,
                project=config.project,
                normalized_release_dir=config.normalized_dir / config.release,
                accepted_samples_path=validation_dir / "accepted_samples.jsonl",
                output_dir=training_dir,
                reference_root=config.reference_root,
                invoke_predictor=config.invoke_predictor,
                allow_uncompiled=config.allow_uncompiled,
            )
        )
    training_summary = _read_json_if_exists(training_dir / "training_summary.json")
    stage_results.append(_stage_result(StageName.TRAINING_BUILD, True, training_dir, int(training_summary.get("training_windows", 0))))

    feedback_dir = config.artifacts_root / "feedback" / f"round_{config.round_index}"
    if _should_run(config, "feedback", feedback_dir / "feedback_summary.json"):
        prediction_records = _load_prediction_records(config, training_dir)
        arm_rewards_path = feedback_dir / "arm_rewards.jsonl"
        arm_records, quick_eval_status = build_arm_rewards_from_artifacts(
            accepted_samples_path=validation_dir / "accepted_samples.jsonl",
            validation_reports_path=validation_dir / "validation_reports.jsonl",
            baseline_metrics_path=_baseline_metrics_path(config, training_dir),
            full_metrics_path=_full_metrics_path(config, training_dir),
            output_path=arm_rewards_path,
        )
        feedback = run_feedback_controller(
            round_index=config.round_index,
            catalog=catalog,
            prediction_records=prediction_records,
            current_family_weights=weight_table.to_dict()["family_weights"],
            current_subtype_weights=weight_table.to_dict()["subtype_weights"],
            current_arm_weights=arm_overrides or {},
            arm_reward_records=arm_records,
            quick_eval_status=quick_eval_status,
            config=_feedback_cfg(config),
        )
        from scfd_syn.feedback.controller import export_feedback

        export_feedback(feedback, feedback_dir)
    feedback_summary = _read_json_if_exists(feedback_dir / "feedback_summary.json")
    directive_data = feedback_summary.get("directive_bundle")
    feedback_directive = FeedbackDirective(**directive_data) if isinstance(directive_data, dict) else None
    stage_results.append(_stage_result(StageName.FEEDBACK, True, feedback_dir, len(feedback_summary.get("failures", []))))
    write_v2_chain_audit(
        artifacts_root=config.artifacts_root,
        round_index=config.round_index,
        output_dir=config.output_dir,
    )

    summary = RoundSummary(
        round_index=config.round_index,
        started_at=started,
        finished_at=datetime.now(timezone.utc),
        stage_results=stage_results,
        candidates_selected=candidate_count,
        samples_generated=generated_count,
        samples_accepted=accepted_count,
        samples_rejected=rejected_count,
        feedback_directive=feedback_directive,
        notes="round completed with resumable stage artifacts",
    )
    write_json(round_dir / "round_summary.json", summary.model_dump(mode="json"))
    return summary


def stage_complete(config: RoundRunnerConfig, stage: str) -> bool:
    return _stage_artifact(config, stage).exists()


def _should_run(config: RoundRunnerConfig, stage: str, artifact: Path) -> bool:
    if config.resume_from_stage and STAGE_ORDER.index(stage) < STAGE_ORDER.index(config.resume_from_stage):
        return False
    return not (config.resume and artifact.exists())


def _stage_artifact(config: RoundRunnerConfig, stage: str) -> Path:
    mapping = {
        "candidate_select": config.artifacts_root / "candidates" / f"round_{config.round_index}" / "candidates.jsonl",
        "template_build": config.artifacts_root / "templates" / f"round_{config.round_index}" / "templates.jsonl",
        "generation": config.artifacts_root / "generation" / f"round_{config.round_index}" / "generated_samples.jsonl",
        "validation": config.artifacts_root / "validation" / f"round_{config.round_index}" / "validation_reports.jsonl",
        "project_context_build": config.artifacts_root / "project_context_build" / f"round_{config.round_index}" / "build_results.jsonl",
        "finalize": config.artifacts_root / "validation" / f"round_{config.round_index}" / "final_sampling_summary.json",
        "training_build": config.artifacts_root / "training" / f"round_{config.round_index}" / "training_summary.json",
        "feedback": config.artifacts_root / "feedback" / f"round_{config.round_index}" / "feedback_summary.json",
    }
    return mapping[stage]


def _filter_build_loop_candidates(candidates_path: Path, excluded_files_path: Path) -> None:
    """Apply conservative backfill eligibility and previously-used-file exclusions."""
    excluded = {
        str(record.get("file_path") or record.get("original_file") or "").replace("\\", "/")
        for record in read_jsonl(excluded_files_path)
    } if excluded_files_path.exists() else set()
    records = read_jsonl(candidates_path)
    filtered = []
    seen_files: set[str] = set()
    for record in records:
        filename = str(record.get("file_path") or "").replace("\\", "/")
        lower = "/" + filename.lower().lstrip("/")
        filtered_line = record.get("filtered_line_number")
        if not filename or filename in excluded or filename in seen_files:
            continue
        if bool(record.get("line_label", False)):
            continue
        if "/src/test/" in lower or "/test/" in lower:
            continue
        if filtered_line is not None and int(filtered_line) > 1200:
            continue
        seen_files.add(filename)
        filtered.append(record)
    write_jsonl(candidates_path, filtered)


def _load_round_weights(config: RoundRunnerConfig, catalog) -> WeightTable:
    if config.weights_file and config.weights_file.exists():
        return load_weights(config.weights_file, catalog)
    previous = config.artifacts_root / "feedback" / f"round_{config.round_index - 1}" / "next_round_weights.yaml"
    if config.round_index > 0 and previous.exists():
        return load_weights(previous, catalog)
    return default_weights(catalog)


def _load_arm_weight_overrides(config: RoundRunnerConfig) -> dict[str, float] | None:
    """Load arm weight overrides from the previous round's feedback directive."""
    if config.round_index <= 0:
        return None
    directive_path = (
        config.artifacts_root / "feedback"
        / f"round_{config.round_index - 1}"
        / "feedback_directive.json"
    )
    if not directive_path.exists():
        return None
    data = read_json(directive_path)
    overrides = data.get("arm_weight_overrides")
    return overrides if overrides else None


def _candidate_cfg(config: RoundRunnerConfig) -> dict[str, Any]:
    path = config.config_dir / "candidate" / "selection.yaml"
    raw = read_yaml(path) if path.exists() else {}
    return raw.get("candidate", {})


def _feedback_cfg(config: RoundRunnerConfig) -> FeedbackControllerConfig:
    path = config.config_dir / "feedback" / "controller.yaml"
    raw = read_yaml(path) if path.exists() else {}
    fb = raw.get("feedback", {})
    return FeedbackControllerConfig(
        alpha=float(fb.get("smoothing_alpha", fb.get("alpha", 0.2))),
        smoothing=float(fb.get("gap_smoothing", 0.25)),
    )


def _generation_client(config: RoundRunnerConfig) -> LLMClient:
    if config.dry_run_generation:
        return DryRunLLMClient()
    raw = read_yaml(config.config_dir / "generation" / "llm.yaml").get("generation", {})
    return OpenAIChatClient(
        LLMClientConfig(
            model=raw.get("model_name", "gpt-4o-mini"),
            temperature=float(raw.get("temperature", 0.8)),
            max_tokens=int(raw.get("max_tokens", 512)),
            retries=int(raw.get("retries", 2)),
            api_base=raw.get("api_base", ""),
            api_key_env=raw.get("api_key_env", "OPENAI_API_KEY"),
        )
    )


def _load_prediction_records(config: RoundRunnerConfig, training_dir: Path) -> list[dict[str, Any]]:
    if config.predictions_path and config.predictions_path.exists():
        return read_jsonl(config.predictions_path)
    default_path = training_dir / "predictor" / "validation_predictions.jsonl"
    return read_jsonl(default_path) if default_path.exists() else []


def _baseline_metrics_path(config: RoundRunnerConfig, training_dir: Path) -> Path | None:
    if config.baseline_metrics_path:
        return config.baseline_metrics_path
    for candidate in [
        training_dir / "predictor" / "baseline_metrics.json",
        training_dir / "baseline_metrics.json",
    ]:
        if candidate.exists():
            return candidate
    return None


def _full_metrics_path(config: RoundRunnerConfig, training_dir: Path) -> Path | None:
    if config.full_metrics_path:
        return config.full_metrics_path
    for candidate in [
        training_dir / "predictor" / "full_metrics.json",
        training_dir / "predictor" / "metrics.json",
        training_dir / "full_metrics.json",
    ]:
        if candidate.exists():
            return candidate
    return None


def _jsonl_count(path: Path) -> int:
    return len(read_jsonl(path)) if path.exists() else 0


def _read_json_if_exists(path: Path) -> dict[str, Any]:
    return read_json(path) if path.exists() else {}


def _stage_result(
    stage: StageName,
    success: bool,
    artifact_dir: Path,
    record_count: int,
    *,
    metrics: dict[str, Any] | None = None,
) -> StageResult:
    now = datetime.now(timezone.utc)
    return StageResult(
        stage=stage,
        success=success,
        started_at=now,
        finished_at=now,
        artifact_dir=artifact_dir,
        record_count=record_count,
        metrics=metrics or {},
    )
