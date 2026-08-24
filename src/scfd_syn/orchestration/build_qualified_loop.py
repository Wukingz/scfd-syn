"""Closed-loop rejection and replacement for build-qualified samples."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from scfd_syn.orchestration.round_runner import RoundRunnerConfig, run_round
from scfd_syn.policy.runtime import build_runtime_policy
from scfd_syn.project_context.runner import load_build_results
from scfd_syn.schemas.project_context import BuildStatus
from scfd_syn.schemas.validation import AcceptedSample
from scfd_syn.utils.io import read_json, read_jsonl, write_json, write_jsonl
from scfd_syn.validation.finalize import finalize_samples


class BuildQualifiedLoopConfig(BaseModel):
    project: str
    release: str
    target_count: int = Field(gt=0)
    build_profile: Path
    artifacts_root: Path = Path("artifacts")
    output_dir: Path = Path("artifacts/build_qualified")
    config_dir: Path = Path("configs")
    normalized_dir: Path = Path("artifacts/normalized")
    ast_cache_dir: Path = Path("artifacts/ast_cache")
    catalog_file: Path = Path("configs/target_types/catalog.yaml")
    start_round: int = 0
    max_new_llm_calls: int = Field(default=500, ge=1)
    max_no_progress_rounds: int = Field(default=3, ge=1)
    resume: bool = True
    dry_run_generation: bool = False
    project_profile_path: Path | None = None
    pattern_policy_file: Path | None = None
    defect_profile_path: Path | None = None
    initial_pool_path: Path | None = None
    run_project_tests: bool = False


def run_build_qualified_loop(config: BuildQualifiedLoopConfig) -> dict[str, Any]:
    """Generate on unused files until an exact BUILD_PASS quota is available."""
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    pool_path = output_dir / "build_qualified_pool.jsonl"
    combined_results_path = output_dir / "combined_build_results.jsonl"
    used_files_path = output_dir / "used_files.jsonl"
    manifest_path = output_dir / "generation_and_build_manifest.json"

    pool: dict[str, AcceptedSample] = {}
    combined_results: dict[str, dict[str, Any]] = {}
    used_files: set[str] = set()
    if config.resume and pool_path.exists():
        pool = {record["sample_id"]: AcceptedSample(**record) for record in read_jsonl(pool_path)}
    elif config.initial_pool_path and config.initial_pool_path.exists():
        pool = {record["sample_id"]: AcceptedSample(**record) for record in read_jsonl(config.initial_pool_path)}
    if config.resume and combined_results_path.exists():
        combined_results = {record["sample_id"]: record for record in read_jsonl(combined_results_path)}
    if config.resume and used_files_path.exists():
        used_files = {str(record["file_path"]).replace("\\", "/") for record in read_jsonl(used_files_path)}
    used_files.update(sample.original_file.replace("\\", "/") for sample in pool.values())

    new_calls = 0
    no_progress = 0
    existing_manifest = {}
    if config.resume and manifest_path.exists():
        existing_manifest = read_json(manifest_path)
    prior_rounds = existing_manifest.get("rounds", []) if isinstance(existing_manifest, dict) else []
    round_index = max(
        config.start_round,
        max((int(item["round_index"]) for item in prior_rounds), default=config.start_round - 1) + 1,
    )
    rounds: list[dict[str, Any]] = list(prior_rounds)
    while len(_unique_file_pool(pool)) < config.target_count and new_calls < config.max_new_llm_calls:
        deficit = config.target_count - len(_unique_file_pool(pool))
        batch = min(200, max(20, 3 * deficit), config.max_new_llm_calls - new_calls)
        write_jsonl(used_files_path, [{"file_path": filename} for filename in sorted(used_files)])
        before = len(_unique_file_pool(pool))
        summary = run_round(RoundRunnerConfig(
            round_index=round_index,
            project=config.project,
            release=config.release,
            artifacts_root=config.artifacts_root,
            output_dir=config.artifacts_root / "rounds",
            config_dir=config.config_dir,
            normalized_dir=config.normalized_dir,
            ast_cache_dir=config.ast_cache_dir,
            catalog_file=config.catalog_file,
            dry_run_generation=config.dry_run_generation,
            invoke_predictor=False,
            limit=batch,
            resume=config.resume,
            project_profile_path=config.project_profile_path,
            pattern_policy_file=config.pattern_policy_file,
            defect_profile_path=config.defect_profile_path,
            project_build_profile=config.build_profile,
            require_project_context_build=True,
            allow_uncompiled=False,
            run_project_tests=config.run_project_tests,
            excluded_files_path=used_files_path,
            stop_after_project_context_build=True,
            retry_temperature_step=0.0,
        ))
        new_calls += summary.samples_generated
        validation_path = config.artifacts_root / "validation" / f"round_{round_index}" / "quality_passed_samples.jsonl"
        build_path = config.artifacts_root / "project_context_build" / f"round_{round_index}" / "build_results.jsonl"
        quality = {
            record["sample_id"]: AcceptedSample(**record)
            for record in read_jsonl(validation_path)
        } if validation_path.exists() else {}
        usage = _aggregate_generation_usage(
            config.artifacts_root / "generation" / f"round_{round_index}" / "generated_samples.jsonl"
        )
        results = load_build_results(build_path) if build_path.exists() else {}
        for sample_id, result in results.items():
            combined_results[sample_id] = result.model_dump(mode="json")
            sample = quality.get(sample_id)
            if sample is None:
                continue
            used_files.add(sample.original_file.replace("\\", "/"))
            if result.status == BuildStatus.BUILD_PASS:
                pool[sample_id] = sample.model_copy(update={"build_evidence": result.evidence(result_path=str(build_path))})
        pool = _unique_file_pool(pool)
        gained = len(pool) - before
        no_progress = no_progress + 1 if gained == 0 else 0
        rounds.append({
            "round_index": round_index,
            "requested_batch": batch,
            "generated": summary.samples_generated,
            "quality_passed": len(quality),
            "new_build_pass": gained,
            "selected_pool": len(pool),
            "deficit": max(0, config.target_count - len(pool)),
            "api_usage": usage,
        })
        write_jsonl(pool_path, [sample.model_dump(mode="json") for sample in pool.values()])
        write_jsonl(combined_results_path, list(combined_results.values()))
        write_json(manifest_path, {
            "project": config.project,
            "release": config.release,
            "target": config.target_count,
            "new_llm_calls": new_calls,
            "rounds": rounds,
            "api_usage": _sum_round_usage(rounds),
            "retry_temperature_step": 0.0,
            "tests_are_acceptance_gate": False,
        })
        if no_progress >= config.max_no_progress_rounds:
            break
        round_index += 1

    pool = _unique_file_pool(pool)
    write_jsonl(combined_results_path, list(combined_results.values()))
    status = "complete" if len(pool) >= config.target_count else "incomplete"
    deficit_report = {
        "status": status,
        "target": config.target_count,
        "selected_build_pass_pool": len(pool),
        "deficit": max(0, config.target_count - len(pool)),
        "new_llm_calls": new_calls,
        "no_progress_rounds": no_progress,
    }
    write_json(output_dir / "build_deficit.json", deficit_report)
    if status != "complete":
        write_json(output_dir / "build_qualified_summary.json", deficit_report)
        return deficit_report

    quality_pool_path = output_dir / "quality_pool.jsonl"
    write_jsonl(quality_pool_path, [sample.model_dump(mode="json") for sample in pool.values()])
    pattern_policy, _router = build_runtime_policy(
        enabled=True,
        defect_profile_path=config.defect_profile_path,
        pattern_policy_file=config.pattern_policy_file,
        project_profile_path=config.project_profile_path,
    )
    selected, summary, paths = finalize_samples(
        quality_pool_path,
        output_dir / "finalized",
        pattern_policy=pattern_policy,
        target_count=config.target_count,
        project_context_build_results=combined_results_path,
        allow_uncompiled=False,
    )
    final_path = output_dir / "build_qualified_accepted_samples.jsonl"
    shutil.copy2(paths["accepted"], final_path)
    final_summary = {
        **summary,
        "status": "complete",
        "target": config.target_count,
        "selected": len(selected),
        "duplicate_files": [],
        "all_build_pass": True,
        "new_llm_calls": new_calls,
    }
    write_json(output_dir / "build_qualified_summary.json", final_summary)
    return final_summary


def _unique_file_pool(pool: dict[str, AcceptedSample]) -> dict[str, AcceptedSample]:
    selected: dict[str, AcceptedSample] = {}
    seen: set[str] = set()
    for sample_id, sample in sorted(pool.items()):
        filename = sample.original_file.replace("\\", "/")
        if filename in seen:
            continue
        if sample.build_evidence is None or sample.build_evidence.status != BuildStatus.BUILD_PASS:
            continue
        seen.add(filename)
        selected[sample_id] = sample
    return selected


def _aggregate_generation_usage(path: Path) -> dict[str, int]:
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if not path.exists():
        return totals
    for record in read_jsonl(path):
        metadata = record.get("metadata") or {}
        usage = metadata.get("api_usage") or {}
        for key in totals:
            value = usage.get(key, 0)
            if isinstance(value, (int, float)):
                totals[key] += int(value)
    return totals


def _sum_round_usage(rounds: list[dict[str, Any]]) -> dict[str, int]:
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for item in rounds:
        usage = item.get("api_usage") or {}
        for key in totals:
            totals[key] += int(usage.get(key, 0) or 0)
    return totals
