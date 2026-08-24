"""CLI entry point with command stubs for every pipeline stage."""

from __future__ import annotations

from pathlib import Path

import click

from scfd_syn.config.loader import load_config, load_experiment_config
from scfd_syn.utils.logging import get_main_logger


def _resolve_project_profile_path(
    config_dir: Path,
    project_profile: str | Path | None,
) -> Path | None:
    if not project_profile:
        return None
    raw = Path(project_profile)
    candidates = [raw]
    if raw.suffix != ".json":
        candidates.append(config_dir / "project_profiles" / f"{raw}.json")
    else:
        candidates.append(config_dir / "project_profiles" / raw.name)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise click.ClickException(
        f"Project profile not found: {project_profile} "
        f"(tried {', '.join(str(p) for p in candidates)})"
    )


@click.group()
@click.option("--config-dir", type=click.Path(exists=True, path_type=Path), default="configs", help="Root config directory")
@click.option("--verbose", "-v", is_flag=True, default=False)
@click.pass_context
def cli(ctx: click.Context, config_dir: Path, verbose: bool) -> None:
    """SCFD-Syn: Structure-Constrained Fault-Defect Synthesis."""
    ctx.ensure_object(dict)
    ctx.obj["config_dir"] = config_dir
    ctx.obj["verbose"] = verbose
    logger = get_main_logger()
    if verbose:
        import logging
        logger.setLevel(logging.DEBUG)
    logger.info("SCFD-Syn CLI started (config_dir=%s)", config_dir)


@cli.command()
@click.option("--release", multiple=True, help="Releases to normalize (all if omitted)")
@click.option("--data-root", type=click.Path(exists=True, path_type=Path), required=True, help="Path to Dataset directory")
@click.option("--output-dir", type=click.Path(path_type=Path), default="artifacts/normalized", help="Output directory")
@click.pass_context
def normalize_data(ctx: click.Context, release: tuple[str, ...], data_root: Path, output_dir: Path) -> None:
    """Normalize raw CSV data into standardized format."""
    from scfd_syn.data.api import normalize_all_releases
    logger = get_main_logger()
    releases = list(release) if release else None
    logger.info("[normalize-data] data_root=%s releases=%s output=%s", data_root, releases or "all", output_dir)
    manifest = normalize_all_releases(data_root, output_dir, releases)
    click.echo(f"Normalized {manifest.total_releases} releases, {manifest.total_files} files, {manifest.total_defect_lines} defect lines")
    click.echo(f"Output: {output_dir}")


@cli.command()
@click.option("--release", multiple=True, help="Releases to process (all if omitted)")
@click.option("--normalized-dir", type=click.Path(exists=True, path_type=Path), default="artifacts/normalized", help="Normalized data directory")
@click.option("--cache-dir", type=click.Path(path_type=Path), default="artifacts/ast_cache", help="AST cache output directory")
@click.option("--limit", type=int, default=None, help="Max files per release (for testing)")
@click.pass_context
def build_ast_cache(ctx: click.Context, release: tuple[str, ...], normalized_dir: Path, cache_dir: Path, limit: int | None) -> None:
    """Parse Java sources and cache AST structures."""
    from scfd_syn.ast.api import build_ast_cache_for_release
    from scfd_syn.data.release_loader import discover_releases
    logger = get_main_logger()
    releases = list(release) if release else [
        d.name for d in sorted(normalized_dir.iterdir()) if d.is_dir()
    ]
    logger.info("[build-ast-cache] releases=%s cache_dir=%s", releases, cache_dir)
    total_stats = {"total": 0, "cached": 0, "parsed": 0, "errors": 0}
    for rel in releases:
        stats = build_ast_cache_for_release(normalized_dir, rel, cache_dir, limit)
        for k in total_stats:
            total_stats[k] += stats[k]
    click.echo(f"AST cache: {total_stats['total']} files, {total_stats['parsed']} parsed, {total_stats['cached']} from cache, {total_stats['errors']} errors")


@cli.command()
@click.option("--catalog-file", type=click.Path(path_type=Path), default=None)
@click.pass_context
def load_catalog(ctx: click.Context, catalog_file: Path | None) -> None:
    """Load target type hierarchy from YAML."""
    from scfd_syn.catalog.loader import load_catalog as _load_catalog
    logger = get_main_logger()
    catalog_file = catalog_file or ctx.obj["config_dir"] / "target_types" / "catalog.yaml"
    logger.info("[load-catalog] loading %s", catalog_file)
    catalog = _load_catalog(catalog_file)
    click.echo(f"Loaded {len(catalog.families)} families, {catalog.subtype_count()} subtypes ({catalog.enabled_subtype_count()} enabled)")
    for fam in catalog.families:
        click.echo(f"  {fam.family_id} {fam.name}: {len(fam.subtypes)} subtypes")


@cli.command()
@click.option("--catalog-file", type=click.Path(path_type=Path), default=None)
@click.option("--release", multiple=True, help="Releases to match (all if omitted)")
@click.option("--normalized-dir", type=click.Path(exists=True, path_type=Path), default="artifacts/normalized")
@click.option("--cache-dir", type=click.Path(exists=True, path_type=Path), default="artifacts/ast_cache")
@click.option("--output-dir", type=click.Path(path_type=Path), default="artifacts/catalog_reports")
@click.option("--limit", type=int, default=None, help="Max files per release")
@click.pass_context
def match_catalog(
    ctx: click.Context,
    catalog_file: Path | None,
    release: tuple[str, ...],
    normalized_dir: Path,
    cache_dir: Path,
    output_dir: Path,
    limit: int | None,
) -> None:
    """Match AST-cached lines against the target type catalog and report coverage."""
    from scfd_syn.catalog.loader import load_catalog as _load_catalog
    from scfd_syn.catalog.matcher import match_line
    from scfd_syn.catalog.report import CoverageReport
    from scfd_syn.ast.schemas import FileASTSummary
    from scfd_syn.utils.io import read_jsonl

    logger = get_main_logger()
    catalog_file = catalog_file or ctx.obj["config_dir"] / "target_types" / "catalog.yaml"
    catalog = _load_catalog(catalog_file)

    releases = list(release) if release else [
        d.name for d in sorted(normalized_dir.iterdir()) if d.is_dir()
    ]

    report = CoverageReport(catalog)

    from scfd_syn.utils.io import read_json
    from scfd_syn.utils.hash import hash_string
    from scfd_syn.ast.schemas import LineStructureRecord
    import json

    for rel in releases:
        rel_dir = normalized_dir / rel
        files_path = rel_dir / "files.jsonl"
        if not files_path.exists():
            logger.warning("No files.jsonl for release %s, skipping", rel)
            continue

        file_records = read_jsonl(files_path)
        count = 0
        for fr in file_records:
            if limit and count >= limit:
                break

            source_lines = fr.get("lines", [])
            total_lines = fr.get("total_lines", 0)
            full_source_lines = [""] * total_lines
            for ln in source_lines:
                idx = ln["original_line_number"] - 1
                if idx < len(full_source_lines):
                    full_source_lines[idx] = ln["source_text"]
            full_source = "\n".join(full_source_lines)
            source_hash = hash_string(full_source)

            cache_path = cache_dir / source_hash[:2] / f"{source_hash}.json"
            if not cache_path.exists():
                count += 1
                continue

            summary_raw = read_json(cache_path)
            for ls_raw in summary_raw.get("line_structures", []):
                rec = LineStructureRecord(**ls_raw)
                if rec.is_comment or rec.is_blank:
                    continue
                result = match_line(rec, catalog)
                report.add_result(result)
            count += 1

    output = Path(output_dir)
    report.export(output)
    click.echo(report.summary_text())


@cli.command()
@click.option("--round-index", type=int, default=0)
@click.option("--release", multiple=True, help="Releases to select from (all if omitted)")
@click.option("--normalized-dir", type=click.Path(exists=True, path_type=Path), default="artifacts/normalized")
@click.option("--cache-dir", type=click.Path(exists=True, path_type=Path), default="artifacts/ast_cache")
@click.option("--catalog-file", type=click.Path(path_type=Path), default=None)
@click.option("--weights-file", type=click.Path(path_type=Path), default=None)
@click.option("--output-dir", type=click.Path(path_type=Path), default="artifacts/candidates")
@click.option("--limit", type=int, default=None, help="Max files per release")
@click.option("--enable-v2-policy/--disable-v2-policy", default=True)
@click.option("--defect-profile-path", type=click.Path(path_type=Path), default="/root/SCFD-Syn/tools/defect_profile_output/defect_profile.json")
@click.option("--pattern-policy-file", type=click.Path(path_type=Path), default=None)
@click.option("--project-profile", type=str, default=None, help="Project profile name or JSON path, e.g. activemq")
@click.option("--allow-on-demand-ast/--require-ast-cache", default=True)
@click.option("--selection-mode", type=click.Choice(["topk_ast", "file_on_demand", "cache_only"]), default="topk_ast")
@click.option("--shallow-top-k", type=int, default=None)
@click.option("--enable-safe-call-supply/--disable-safe-call-supply", default=True, help="Boost safe argument-level method/function call candidates")
@click.option("--safe-call-boost", type=str, default=None, help="Pattern boost map, e.g. method_call=1.15,function_call=1.10")
@click.option("--safe-call-min", type=str, default=None, help="Shallow top-k minimums, e.g. method_call=120,function_call=60")
@click.option("--shortage-summary", type=click.Path(path_type=Path), default=None, help="Previous final_sampling_summary.json for shortage-aware safe-call boost")
@click.pass_context
def select_candidates(
    ctx: click.Context,
    round_index: int,
    release: tuple[str, ...],
    normalized_dir: Path,
    cache_dir: Path,
    catalog_file: Path | None,
    weights_file: Path | None,
    output_dir: Path,
    limit: int | None,
    enable_v2_policy: bool,
    defect_profile_path: Path,
    pattern_policy_file: Path | None,
    project_profile: str | None,
    allow_on_demand_ast: bool,
    selection_mode: str,
    shallow_top_k: int | None,
    enable_safe_call_supply: bool,
    safe_call_boost: str | None,
    safe_call_min: str | None,
    shortage_summary: Path | None,
) -> None:
    """Select candidate locations for defect-like editing."""
    from scfd_syn.candidate.api import export_candidates, select_and_sample
    from scfd_syn.candidate.sampler import BudgetConfig
    from scfd_syn.candidate.scorer import ScoringConfig
    from scfd_syn.candidate.weights import default_weights, load_weights
    from scfd_syn.catalog.loader import load_catalog as _load_catalog
    from scfd_syn.policy.runtime import build_runtime_policy
    from scfd_syn.safe_call import (
        DEFAULT_SAFE_CALL_BOOSTS,
        DEFAULT_SAFE_CALL_MIN_COUNTS,
        parse_pattern_float_map,
        parse_pattern_int_map,
    )
    from scfd_syn.utils.io import read_yaml

    logger = get_main_logger()
    config_dir = ctx.obj["config_dir"]

    catalog_file = catalog_file or config_dir / "target_types" / "catalog.yaml"
    catalog = _load_catalog(catalog_file)

    if weights_file and weights_file.exists():
        weight_table = load_weights(weights_file, catalog)
    else:
        weight_table = default_weights(catalog)

    sel_config_path = config_dir / "candidate" / "selection.yaml"
    sel_raw = read_yaml(sel_config_path) if sel_config_path.exists() else {}
    cand_cfg = sel_raw.get("candidate", {})

    scoring_config = ScoringConfig.from_dict(cand_cfg.get("scoring", {}))
    budget_config = BudgetConfig.from_dict(cand_cfg.get("budget", {}))
    ctx_before = cand_cfg.get("context_lines_before", 5)
    ctx_after = cand_cfg.get("context_lines_after", 5)
    safe_call_boosts = parse_pattern_float_map(safe_call_boost, DEFAULT_SAFE_CALL_BOOSTS)
    safe_call_min_counts = parse_pattern_int_map(safe_call_min, DEFAULT_SAFE_CALL_MIN_COUNTS)
    if shortage_summary:
        safe_call_boosts, safe_call_min_counts = _apply_shortage_to_safe_call_supply(
            shortage_summary,
            safe_call_boosts,
            safe_call_min_counts,
        )

    releases = list(release) if release else [
        d.name for d in sorted(normalized_dir.iterdir()) if d.is_dir()
    ]
    pattern_policy, operator_router = build_runtime_policy(
        enabled=enable_v2_policy,
        defect_profile_path=defect_profile_path,
        pattern_policy_file=pattern_policy_file,
        project_profile_path=_resolve_project_profile_path(config_dir, project_profile),
    )

    logger.info(
        "[select-candidates] round=%d releases=%s budget=%d",
        round_index, releases, budget_config.total_budget,
    )

    round_dir = output_dir / f"round_{round_index}"
    sampled, report = select_and_sample(
        normalized_dir=normalized_dir,
        cache_dir=cache_dir,
        catalog=catalog,
        releases=releases,
        weight_table=weight_table,
        scoring_config=scoring_config,
        budget_config=budget_config,
        pattern_policy=pattern_policy,
        operator_router=operator_router,
        context_before=ctx_before,
        context_after=ctx_after,
        limit=limit,
        allow_on_demand_ast=allow_on_demand_ast,
        selection_mode=selection_mode,
        shallow_top_k=shallow_top_k,
        enable_safe_call_supply=enable_safe_call_supply,
        safe_call_boosts=safe_call_boosts,
        safe_call_min_counts=safe_call_min_counts,
    )

    paths = export_candidates(sampled, report, round_dir)
    click.echo(f"Selected {report.output_count} candidates from {report.input_count} eligible (round {round_index})")
    click.echo(f"Per family: {report.family_counts}")
    click.echo(f"Output: {round_dir}")


def _apply_shortage_to_safe_call_supply(
    shortage_summary: Path,
    boosts: dict[str, float],
    min_counts: dict[str, int],
) -> tuple[dict[str, float], dict[str, int]]:
    """Use finalize shortage report to increase next-round safe-call supply."""
    import json
    import math

    if not shortage_summary.exists():
        raise click.ClickException(f"Shortage summary not found: {shortage_summary}")
    with shortage_summary.open("r", encoding="utf-8") as f:
        data = json.load(f)
    pattern_shortage = data.get("pattern_shortage", {})
    boosts = dict(boosts)
    min_counts = dict(min_counts)
    for pattern in ("method_call", "function_call", "assign_method_call", "assign_function_call"):
        item = pattern_shortage.get(pattern) or {}
        target = int(item.get("target") or 0)
        shortage = int(item.get("shortage") or 0)
        if target <= 0 or shortage <= 0:
            continue
        ratio = min(shortage / target, 1.0)
        boosts[pattern] = round(boosts.get(pattern, 1.0) + ratio * 0.2, 4)
        min_counts[pattern] = int(min_counts.get(pattern, 0) + math.ceil(shortage * 1.5))
    return boosts, min_counts


@cli.command()
@click.option("--round-index", type=int, default=0)
@click.option("--candidates-dir", type=click.Path(exists=True, path_type=Path), default="artifacts/candidates")
@click.option("--output-dir", type=click.Path(path_type=Path), default="artifacts/templates")
@click.option("--limit", type=int, default=None, help="Max candidates to template (for testing)")
@click.pass_context
def build_templates(
    ctx: click.Context,
    round_index: int,
    candidates_dir: Path,
    output_dir: Path,
    limit: int | None,
) -> None:
    """Build structural templates from candidates."""
    from scfd_syn.template.api import build_and_export_templates

    logger = get_main_logger()
    candidates_path = candidates_dir / f"round_{round_index}" / "candidates.jsonl"
    round_output_dir = output_dir / f"round_{round_index}"
    logger.info("[build-templates] round=%d candidates=%s output=%s", round_index, candidates_path, round_output_dir)

    if not candidates_path.exists():
        raise click.ClickException(f"Candidate artifact not found: {candidates_path}")

    _templates, summary, _paths = build_and_export_templates(
        candidates_path=candidates_path,
        output_dir=round_output_dir,
        limit=limit,
    )
    click.echo(
        f"Built {summary['success']} templates, {summary['failed']} failures "
        f"from {summary['total']} candidates (round {round_index})"
    )
    click.echo(f"Success rate: {summary['success_rate']}")
    click.echo(f"Output: {round_output_dir}")


@cli.command()
@click.option("--round-index", type=int, default=0)
@click.option("--dry-run", is_flag=True, default=False)
@click.option("--templates-dir", type=click.Path(exists=True, path_type=Path), default="artifacts/templates")
@click.option("--output-dir", type=click.Path(path_type=Path), default="artifacts/generation")
@click.option("--examples-file", type=click.Path(path_type=Path), default=None)
@click.option("--limit", type=int, default=None, help="Max templates to generate from")
@click.option("--project-profile", type=str, default=None, help="Project profile name or JSON path, e.g. activemq")
@click.pass_context
def run_generation(
    ctx: click.Context,
    round_index: int,
    dry_run: bool,
    templates_dir: Path,
    output_dir: Path,
    examples_file: Path | None,
    limit: int | None,
    project_profile: str | None,
) -> None:
    """Run LLM-based defect-like sample generation."""
    from scfd_syn.generation.client import DryRunLLMClient, LLMClientConfig, OpenAIChatClient
    from scfd_syn.generation.example_pool import ExamplePool
    from scfd_syn.generation.runner import GenerationRunConfig, run_generation_from_artifacts
    from scfd_syn.utils.io import read_yaml

    logger = get_main_logger()
    config_dir = ctx.obj["config_dir"]
    gen_config_path = config_dir / "generation" / "llm.yaml"
    raw_cfg = read_yaml(gen_config_path) if gen_config_path.exists() else {}
    gen_cfg = raw_cfg.get("generation", {})

    templates_path = templates_dir / f"round_{round_index}" / "templates.jsonl"
    round_output_dir = output_dir / f"round_{round_index}"
    if not templates_path.exists():
        raise click.ClickException(f"Template artifact not found: {templates_path}")

    run_cfg = GenerationRunConfig(
        round_index=round_index,
        strategy=gen_cfg.get("strategy", "slot_local_defect"),
        examples_per_prompt=int(gen_cfg.get("examples_per_prompt", 3)),
        temperature=float(gen_cfg.get("temperature", 0.8)),
        max_tokens=int(gen_cfg.get("max_tokens", 512)),
        limit=limit,
        project_profile_path=_resolve_project_profile_path(config_dir, project_profile),
    )
    client_cfg = LLMClientConfig(
        model=gen_cfg.get("model_name", "gpt-4o-mini"),
        temperature=run_cfg.temperature,
        max_tokens=run_cfg.max_tokens,
        retries=int(gen_cfg.get("retries", 2)),
        api_base=gen_cfg.get("api_base", ""),
        api_key_env=gen_cfg.get("api_key_env", "OPENAI_API_KEY"),
    )
    client = DryRunLLMClient() if dry_run else OpenAIChatClient(client_cfg)
    pool = ExamplePool.from_jsonl(examples_file) if examples_file else ExamplePool()

    logger.info("[run-generation] round=%d dry_run=%s templates=%s output=%s", round_index, dry_run, templates_path, round_output_dir)
    _samples, summary, _paths = run_generation_from_artifacts(
        templates_path,
        round_output_dir,
        client,
        example_pool=pool,
        config=run_cfg,
    )
    click.echo(f"Generated {summary['generated']} samples from {summary['selected_templates']} templates (round {round_index})")
    click.echo(f"Postprocess failures: {summary['postprocess_failed']}")
    click.echo(f"Output: {round_output_dir}")


@cli.command()
@click.option("--round-index", type=int, default=0)
@click.option("--release", type=str, default=None, help="Release used for label alignment, e.g. activemq-5.0.0")
@click.option("--generation-dir", type=click.Path(exists=True, path_type=Path), default="artifacts/generation")
@click.option("--templates-dir", type=click.Path(exists=True, path_type=Path), default="artifacts/templates")
@click.option("--normalized-dir", type=click.Path(exists=True, path_type=Path), default="artifacts/normalized")
@click.option("--output-dir", type=click.Path(path_type=Path), default="artifacts/validation")
@click.option("--enable-v2-policy/--disable-v2-policy", default=True)
@click.option("--defect-profile-path", type=click.Path(path_type=Path), default="/root/SCFD-Syn/tools/defect_profile_output/defect_profile.json")
@click.option("--pattern-policy-file", type=click.Path(path_type=Path), default=None)
@click.option("--project-profile", type=str, default=None, help="Project profile name or JSON path, e.g. activemq")
@click.pass_context
def run_validation(
    ctx: click.Context,
    round_index: int,
    release: str | None,
    generation_dir: Path,
    templates_dir: Path,
    normalized_dir: Path,
    output_dir: Path,
    enable_v2_policy: bool,
    defect_profile_path: Path,
    pattern_policy_file: Path | None,
    project_profile: str | None,
) -> None:
    """Run multi-pass validation on generated samples."""
    from scfd_syn.policy.runtime import build_runtime_policy
    from scfd_syn.validation.label_alignment import build_mapping_index
    from scfd_syn.validation.orchestrator import validate_from_artifacts

    logger = get_main_logger()
    samples_path = generation_dir / f"round_{round_index}" / "generated_samples.jsonl"
    templates_path = templates_dir / f"round_{round_index}" / "templates.jsonl"
    round_output_dir = output_dir / f"round_{round_index}"

    if not samples_path.exists():
        raise click.ClickException(f"Generated sample artifact not found: {samples_path}")
    if not templates_path.exists():
        raise click.ClickException(f"Template artifact not found: {templates_path}")

    if release:
        normalized_release_dir = normalized_dir / release
        if not normalized_release_dir.exists():
            raise click.ClickException(f"Normalized release directory not found: {normalized_release_dir}")
    else:
        release_dirs = [d for d in sorted(normalized_dir.iterdir()) if d.is_dir()]
        if not release_dirs:
            raise click.ClickException(f"No normalized release directories found under {normalized_dir}")
        normalized_release_dir = release_dirs[0]
        logger.warning(
            "[run-validation] --release not provided; using first normalized release directory: %s",
            normalized_release_dir,
        )
    mapping = build_mapping_index(normalized_release_dir)
    pattern_policy, _operator_router = build_runtime_policy(
        enabled=enable_v2_policy,
        defect_profile_path=defect_profile_path,
        pattern_policy_file=pattern_policy_file,
        project_profile_path=_resolve_project_profile_path(ctx.obj["config_dir"], project_profile),
    )

    logger.info("[run-validation] round=%d samples=%s templates=%s output=%s", round_index, samples_path, templates_path, round_output_dir)
    _reports, _accepted, summary, _paths = validate_from_artifacts(
        samples_path,
        templates_path,
        round_output_dir,
        mapping,
        pattern_policy=pattern_policy,
    )
    click.echo(f"Validated {summary['total']} samples: accepted={summary['accepted']} rejected={summary['rejected']}")
    click.echo(f"Output: {round_output_dir}")


@cli.command("run-project-context-build")
@click.option("--accepted-samples", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--profile", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--output-dir", type=click.Path(path_type=Path), required=True)
@click.option("--workers", type=int, default=None, help="Requested workers; execution remains conservative for shared build caches")
@click.option("--sample-id", "sample_ids", multiple=True, help="Run only selected sample IDs")
@click.option("--limit", type=int, default=None)
@click.option("--resume/--no-resume", default=True)
@click.option("--run-tests/--skip-tests", default=False, help="Tests are evidence only and never an acceptance gate")
def run_project_context_build(
    accepted_samples: Path,
    profile: Path,
    output_dir: Path,
    workers: int | None,
    sample_ids: tuple[str, ...],
    limit: int | None,
    resume: bool,
    run_tests: bool,
) -> None:
    """Compile each candidate in an isolated official project checkout."""
    from scfd_syn.project_context.runner import run_project_context_build as _run_build

    _results, summary, paths = _run_build(
        accepted_samples,
        profile,
        output_dir,
        resume=resume,
        run_tests=run_tests,
        workers=workers,
        sample_ids=set(sample_ids) if sample_ids else None,
        limit=limit,
    )
    click.echo(
        f"Project-context build: pass={summary['build_pass']}/{summary['total']} "
        f"statuses={summary['status_counts']}"
    )
    click.echo(f"Results: {paths['jsonl']}")


@cli.command("import-project-context-build")
@click.option("--results", "results_csv", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--accepted-samples", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--output-dir", type=click.Path(path_type=Path), required=True)
def import_project_context_build(results_csv: Path, accepted_samples: Path, output_dir: Path) -> None:
    """Import and normalize externally executed build results."""
    from scfd_syn.project_context.runner import import_project_context_build as _import_build

    _results, summary, paths = _import_build(results_csv, accepted_samples, output_dir)
    click.echo(f"Imported {summary['total']} build results; BUILD_PASS={summary['build_pass']}")
    click.echo(f"Canonical results: {paths['jsonl']}")


@cli.command("run-build-qualified-loop")
@click.option("--project", required=True)
@click.option("--release", required=True)
@click.option("--target-count", type=int, required=True)
@click.option("--build-profile", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--artifacts-root", type=click.Path(path_type=Path), default="artifacts")
@click.option("--output-dir", type=click.Path(path_type=Path), default="artifacts/build_qualified")
@click.option("--normalized-dir", type=click.Path(exists=True, path_type=Path), default="artifacts/normalized")
@click.option("--ast-cache-dir", type=click.Path(path_type=Path), default="artifacts/ast_cache")
@click.option("--catalog-file", type=click.Path(exists=True, path_type=Path), default="configs/target_types/catalog.yaml")
@click.option("--start-round", type=int, default=0)
@click.option("--max-new-llm-calls", type=int, default=500)
@click.option("--resume/--no-resume", default=True)
@click.option("--dry-run-generation/--real-generation", default=False)
@click.option("--initial-pool", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--run-tests/--skip-tests", default=False)
@click.pass_context
def run_build_qualified_loop(
    ctx: click.Context,
    project: str,
    release: str,
    target_count: int,
    build_profile: Path,
    artifacts_root: Path,
    output_dir: Path,
    normalized_dir: Path,
    ast_cache_dir: Path,
    catalog_file: Path,
    start_round: int,
    max_new_llm_calls: int,
    resume: bool,
    dry_run_generation: bool,
    initial_pool: Path | None,
    run_tests: bool,
) -> None:
    """Reject build failures and generate replacements on previously unused files."""
    from scfd_syn.orchestration.build_qualified_loop import BuildQualifiedLoopConfig, run_build_qualified_loop as _run_loop

    summary = _run_loop(BuildQualifiedLoopConfig(
        project=project,
        release=release,
        target_count=target_count,
        build_profile=build_profile,
        artifacts_root=artifacts_root,
        output_dir=output_dir,
        config_dir=ctx.obj["config_dir"],
        normalized_dir=normalized_dir,
        ast_cache_dir=ast_cache_dir,
        catalog_file=catalog_file,
        start_round=start_round,
        max_new_llm_calls=max_new_llm_calls,
        resume=resume,
        dry_run_generation=dry_run_generation,
        initial_pool_path=initial_pool,
        run_project_tests=run_tests,
    ))
    click.echo(
        f"Build-qualified loop status={summary['status']} "
        f"selected={summary.get('selected', summary.get('selected_build_pass_pool', 0))} "
        f"target={summary['target']}"
    )
    if summary["status"] != "complete":
        raise click.ClickException(f"build-qualified deficit remains: {summary['deficit']}")


@cli.command()
@click.option("--round-index", type=int, default=0)
@click.option("--validation-dir", type=click.Path(exists=True, path_type=Path), default="artifacts/validation")
@click.option("--output-dir", type=click.Path(path_type=Path), default=None, help="Output directory; defaults to validation round directory")
@click.option("--target-count", type=int, required=True, help="Final number of quality-passed samples to keep for training")
@click.option("--max-risk", type=click.Choice(["low", "medium", "high"]), default=None, help="Only sample records at or below this risk level")
@click.option("--min-realism-score", type=int, default=0, help="Minimum realism score (1-5) for final sampling; 0=no filter, 4=recommended")
@click.option("--enable-v2-policy/--disable-v2-policy", default=True)
@click.option("--defect-profile-path", type=click.Path(path_type=Path), default="/root/SCFD-Syn/tools/defect_profile_output/defect_profile.json")
@click.option("--pattern-policy-file", type=click.Path(path_type=Path), default=None)
@click.option("--project-profile", type=str, default=None, help="Project profile name or JSON path, e.g. activemq")
@click.option("--project-context-build-results", type=click.Path(exists=True, path_type=Path), default=None, help="Canonical build_results.jsonl; required for formal finalization")
@click.option("--allow-uncompiled", is_flag=True, default=False, help="Legacy non-formal mode; output is explicitly marked unsuitable for revised-paper results")
@click.pass_context
def finalize_samples(
    ctx: click.Context,
    round_index: int,
    validation_dir: Path,
    output_dir: Path | None,
    target_count: int,
    max_risk: str | None,
    min_realism_score: int,
    enable_v2_policy: bool,
    defect_profile_path: Path,
    pattern_policy_file: Path | None,
    project_profile: str | None,
    project_context_build_results: Path | None,
    allow_uncompiled: bool,
) -> None:
    """Finalize training samples by sampling quality-passed records with project profile budgets."""
    from scfd_syn.policy.runtime import build_runtime_policy
    from scfd_syn.validation.finalize import finalize_samples as _finalize_samples

    logger = get_main_logger()
    round_validation_dir = validation_dir / f"round_{round_index}"
    quality_passed_path = round_validation_dir / "quality_passed_samples.jsonl"
    if not quality_passed_path.exists():
        fallback = round_validation_dir / "accepted_samples.jsonl"
        if fallback.exists():
            quality_passed_path = fallback
        else:
            raise click.ClickException(f"Quality-passed samples artifact not found: {quality_passed_path}")

    pattern_policy, _operator_router = build_runtime_policy(
        enabled=enable_v2_policy,
        defect_profile_path=defect_profile_path,
        pattern_policy_file=pattern_policy_file,
        project_profile_path=_resolve_project_profile_path(ctx.obj["config_dir"], project_profile),
    )
    round_output_dir = output_dir or round_validation_dir
    logger.info(
        "[finalize-samples] round=%d quality_passed=%s output=%s target=%d",
        round_index,
        quality_passed_path,
        round_output_dir,
        target_count,
    )
    try:
        _selected, summary, _paths = _finalize_samples(
            quality_passed_path,
            round_output_dir,
            pattern_policy=pattern_policy,
            target_count=target_count,
            max_risk=max_risk,
            min_realism_score=min_realism_score,
            project_context_build_results=project_context_build_results,
            allow_uncompiled=allow_uncompiled,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        f"Finalized {summary['final_accepted']} samples from {summary['quality_passed']} "
        f"quality-passed candidates (target={target_count})"
    )
    click.echo(f"Budget source: {summary['budget_source']}")
    click.echo(f"Output: {round_output_dir}")


@cli.command()
@click.option("--round-index", type=int, default=0)
@click.option("--release", type=str, default="activemq-5.0.0")
@click.option("--project", type=str, default="activemq")
@click.option("--accepted-dir", type=click.Path(exists=True, path_type=Path), default="artifacts/validation")
@click.option("--normalized-dir", type=click.Path(exists=True, path_type=Path), default="artifacts/normalized")
@click.option("--output-dir", type=click.Path(path_type=Path), default="artifacts/training")
@click.option("--invoke-predictor", is_flag=True, default=False)
@click.option(
    "--reference-root",
    type=click.Path(path_type=Path),
    default="/root/BAFLineDP-main",
    help="Reference backbone root; override this for BARLineDP/DeepLineDP/PLEASE/LineCodeGSeq",
)
@click.option("--max-synthetic-files", type=int, default=None, help="Cap on synthetic files injected (None=all)")
@click.option(
    "--placement-mode",
    type=click.Choice(["add_only", "inplace_only", "hybrid", "paired_hybrid"]),
    default="add_only",
    help="How finalized samples are placed into the training CSV",
)
@click.option("--inplace-target", type=int, default=None, help="Max samples selected for in-place injection")
@click.option("--add-target", type=int, default=None, help="Max samples selected for synthetic file addition")
@click.option("--max-inplace-per-file", type=int, default=1, help="Max in-place samples per original source file")
@click.option("--max-add-per-file", type=int, default=1, help="Max added synthetic samples per original source file")
@click.option("--min-realism-score", type=int, default=4, help="Minimum realism score for non-add-only placement")
@click.option("--max-risk", type=click.Choice(["low", "medium", "high"]), default="low", help="Risk cap for non-add-only placement")
@click.option("--require-effective-change/--allow-no-effective-change", default=True, help="Discard samples whose processed target line is unchanged")
@click.option("--allow-uncompiled", is_flag=True, default=False, help="Legacy non-formal mode; formal training requires BUILD_PASS evidence")
@click.pass_context
def build_training_data(
    ctx: click.Context,
    round_index: int,
    release: str,
    project: str,
    accepted_dir: Path,
    normalized_dir: Path,
    output_dir: Path,
    invoke_predictor: bool,
    reference_root: Path,
    max_synthetic_files: int | None,
    placement_mode: str,
    inplace_target: int | None,
    add_target: int | None,
    max_inplace_per_file: int,
    max_add_per_file: int,
    min_realism_score: int,
    max_risk: str | None,
    require_effective_change: bool,
    allow_uncompiled: bool,
) -> None:
    """Build augmented training dataset from accepted samples."""
    from scfd_syn.training.runner import TrainingRunConfig, run_training

    logger = get_main_logger()
    accepted_path = accepted_dir / f"round_{round_index}" / "accepted_samples.jsonl"
    normalized_release_dir = normalized_dir / release
    round_output_dir = output_dir / f"round_{round_index}"
    if not accepted_path.exists():
        raise click.ClickException(f"Accepted samples artifact not found: {accepted_path}")
    if not normalized_release_dir.exists():
        raise click.ClickException(f"Normalized release directory not found: {normalized_release_dir}")

    logger.info("[build-training-data] round=%d release=%s accepted=%s output=%s max_synthetic=%s",
                round_index, release, accepted_path, round_output_dir, max_synthetic_files)
    summary = run_training(TrainingRunConfig(
        release=release,
        project=project,
        normalized_release_dir=normalized_release_dir,
        accepted_samples_path=accepted_path,
        output_dir=round_output_dir,
        reference_root=reference_root,
        invoke_predictor=invoke_predictor,
        max_synthetic_files=max_synthetic_files,
        placement_mode=placement_mode,
        inplace_target=inplace_target,
        add_target=add_target,
        max_inplace_per_file=max_inplace_per_file,
        max_add_per_file=max_add_per_file,
        min_realism_score=min_realism_score,
        max_risk=max_risk,
        require_effective_change=require_effective_change,
        allow_uncompiled=allow_uncompiled,
    ))
    click.echo(f"Built augmented release for {release}: windows={summary['training_windows']} accepted={summary['accepted_samples']}")
    click.echo(f"CSV: {summary['csv_path']}")


@cli.command()
@click.option("--prediction-dir", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--validation-release", type=str, required=True)
@click.option("--test-releases", type=str, required=True, help="Comma-separated test releases")
@click.option("--optimize", type=click.Choice(["BA", "MCC"], case_sensitive=False), default="BA")
@click.option("--threshold-start", type=float, default=0.05)
@click.option("--threshold-end", type=float, default=0.95)
@click.option("--threshold-step", type=float, default=0.01)
@click.option("--output-dir", type=click.Path(path_type=Path), required=True)
@click.pass_context
def calibrate_threshold(
    ctx: click.Context,
    prediction_dir: Path,
    validation_release: str,
    test_releases: str,
    optimize: str,
    threshold_start: float,
    threshold_end: float,
    threshold_step: float,
    output_dir: Path,
) -> None:
    """Calibrate file-level prediction threshold on a validation release."""
    from scfd_syn.evaluation.threshold_calibration import calibrate_threshold_from_prediction_dir

    logger = get_main_logger()
    parsed_test_releases = [item.strip() for item in test_releases.split(",") if item.strip()]
    if not parsed_test_releases:
        raise click.ClickException("--test-releases must contain at least one release")

    logger.info(
        "[calibrate-threshold] validation=%s tests=%s prediction_dir=%s output=%s optimize=%s",
        validation_release,
        parsed_test_releases,
        prediction_dir,
        output_dir,
        optimize.upper(),
    )
    report = calibrate_threshold_from_prediction_dir(
        prediction_dir,
        validation_release,
        parsed_test_releases,
        output_dir,
        optimize=optimize.upper(),
        threshold_start=threshold_start,
        threshold_end=threshold_end,
        threshold_step=threshold_step,
    )
    click.echo(
        f"Selected threshold {report['selected_threshold']:.4f} "
        f"on {validation_release} optimizing {report['optimize']}"
    )
    click.echo(f"Output: {output_dir}")


@cli.command()
@click.option("--round-index", type=int, default=0)
@click.option("--predictions-file", type=click.Path(path_type=Path), default=None)
@click.option("--output-dir", type=click.Path(path_type=Path), default="artifacts/feedback")
@click.option("--catalog-file", type=click.Path(path_type=Path), default=None)
@click.pass_context
def run_feedback(ctx: click.Context, round_index: int, predictions_file: Path | None, output_dir: Path, catalog_file: Path | None) -> None:
    """Run feedback controller to produce directives for next round."""
    from scfd_syn.catalog.loader import load_catalog as _load_catalog
    from scfd_syn.feedback.controller import run_feedback_from_artifacts

    logger = get_main_logger()
    logger.info("[run-feedback] round=%d", round_index)
    catalog_file = catalog_file or ctx.obj["config_dir"] / "target_types" / "catalog.yaml"
    predictions_file = predictions_file or Path("artifacts/training") / f"round_{round_index}" / "predictor" / "validation_predictions.jsonl"
    round_output_dir = output_dir / f"round_{round_index}"
    logger.info("[run-feedback] predictions=%s output=%s", predictions_file, round_output_dir)
    result = run_feedback_from_artifacts(
        round_index=round_index,
        catalog=_load_catalog(catalog_file),
        predictions_path=predictions_file,
        output_dir=round_output_dir,
    )
    click.echo(f"Mined {len(result.failures)} predictor failures for round {round_index}")
    click.echo(f"Next weights: {round_output_dir / 'next_round_weights.yaml'}")


@cli.command()
@click.option("--round-index", type=int, default=0)
@click.option("--run-id", type=str, default=None)
@click.option("--release", type=str, default="activemq-5.0.0")
@click.option("--project", type=str, default="activemq")
@click.option("--dry-run-generation/--real-generation", default=True)
@click.option("--invoke-predictor", is_flag=True, default=False)
@click.option("--limit", type=int, default=None)
@click.option("--resume/--no-resume", default=True)
@click.option("--resume-from-stage", type=str, default=None)
@click.option("--enable-v2-policy/--disable-v2-policy", default=True)
@click.option("--defect-profile-path", type=click.Path(path_type=Path), default="/root/SCFD-Syn/tools/defect_profile_output/defect_profile.json")
@click.option("--pattern-policy-file", type=click.Path(path_type=Path), default=None)
@click.option("--project-profile", type=str, default=None, help="Project profile name or JSON path, e.g. activemq")
@click.option("--final-target-count", type=int, default=None, help="If set, run finalize-samples before training with this target count")
@click.option("--final-max-risk", type=click.Choice(["low", "medium", "high"]), default=None, help="Risk cap used by run-round finalization")
@click.option("--final-min-realism-score", type=int, default=0, help="Minimum realism score (1-5) for run-round finalization; 0=no filter, 4=recommended")
@click.option("--project-build-profile", type=click.Path(exists=True, path_type=Path), default=None, help="YAML profile used by ProjectContextBuildCheck")
@click.option("--project-build-results", type=click.Path(exists=True, path_type=Path), default=None, help="Canonical imported build_results.jsonl")
@click.option("--require-project-context-build/--no-require-project-context-build", default=True)
@click.option("--allow-uncompiled", is_flag=True, default=False, help="Explicit non-formal legacy mode")
@click.option("--run-project-tests/--skip-project-tests", default=False, help="Optional evidence; does not affect acceptance")
@click.option("--build-workers", type=int, default=1)
@click.option("--allow-on-demand-ast/--require-ast-cache", default=True)
@click.option("--selection-mode", type=click.Choice(["topk_ast", "file_on_demand", "cache_only"]), default="topk_ast")
@click.option("--shallow-top-k", type=int, default=None)
@click.option("--baseline-metrics-path", type=click.Path(path_type=Path), default=None)
@click.option("--full-metrics-path", type=click.Path(path_type=Path), default=None)
@click.pass_context
def run_round(
    ctx: click.Context,
    round_index: int,
    run_id: str | None,
    release: str,
    project: str,
    dry_run_generation: bool,
    invoke_predictor: bool,
    limit: int | None,
    resume: bool,
    resume_from_stage: str | None,
    enable_v2_policy: bool,
    defect_profile_path: Path,
    pattern_policy_file: Path | None,
    project_profile: str | None,
    final_target_count: int | None,
    final_max_risk: str | None,
    final_min_realism_score: int,
    project_build_profile: Path | None,
    project_build_results: Path | None,
    require_project_context_build: bool,
    allow_uncompiled: bool,
    run_project_tests: bool,
    build_workers: int,
    allow_on_demand_ast: bool,
    selection_mode: str,
    shallow_top_k: int | None,
    baseline_metrics_path: Path | None,
    full_metrics_path: Path | None,
) -> None:
    """Execute a single pipeline round (candidate -> feedback)."""
    from scfd_syn.orchestration.round_runner import RoundRunnerConfig, run_round as _run_round

    logger = get_main_logger()
    logger.info("[run-round] round=%d run_id=%s", round_index, run_id)
    summary = _run_round(RoundRunnerConfig(
        round_index=round_index,
        release=release,
        project=project,
        config_dir=ctx.obj["config_dir"],
        dry_run_generation=dry_run_generation,
        invoke_predictor=invoke_predictor,
        limit=limit,
        resume=resume,
        resume_from_stage=resume_from_stage,
        enable_v2_policy=enable_v2_policy,
        defect_profile_path=defect_profile_path,
        pattern_policy_file=pattern_policy_file,
        project_profile_path=_resolve_project_profile_path(ctx.obj["config_dir"], project_profile),
        final_target_count=final_target_count,
        final_max_risk=final_max_risk,
        final_min_realism_score=final_min_realism_score,
        project_build_profile=project_build_profile,
        project_build_results_path=project_build_results,
        require_project_context_build=require_project_context_build,
        allow_uncompiled=allow_uncompiled,
        run_project_tests=run_project_tests,
        build_workers=build_workers,
        allow_on_demand_ast=allow_on_demand_ast,
        selection_mode=selection_mode,
        shallow_top_k=shallow_top_k,
        baseline_metrics_path=baseline_metrics_path,
        full_metrics_path=full_metrics_path,
    ))
    click.echo(f"Round {round_index} completed: candidates={summary.candidates_selected} generated={summary.samples_generated} accepted={summary.samples_accepted}")
    click.echo(f"Summary: artifacts/rounds/round_{round_index}/round_summary.json")


@cli.command()
@click.option("--experiment", type=str, default="round_runner")
@click.option("--run-id", type=str, default=None)
@click.option("--max-rounds", type=int, default=None)
@click.option("--start-round", type=int, default=0)
@click.option("--dry-run-generation/--real-generation", default=True)
@click.pass_context
def run_experiment(ctx: click.Context, experiment: str, run_id: str | None, max_rounds: int | None, start_round: int, dry_run_generation: bool) -> None:
    """Run a full multi-round experiment."""
    from scfd_syn.orchestration.experiment_runner import ExperimentRunnerConfig, run_experiment as _run_experiment
    from scfd_syn.orchestration.round_runner import RoundRunnerConfig

    logger = get_main_logger()
    config = load_experiment_config(ctx.obj["config_dir"], experiment)
    rounds = max_rounds or config.get("run", {}).get("max_rounds", 5)
    logger.info("[run-experiment] experiment=%s max_rounds=%d run_id=%s", experiment, rounds, run_id)
    report = _run_experiment(ExperimentRunnerConfig(
        max_rounds=rounds,
        start_round=start_round,
        round_config=RoundRunnerConfig(
            config_dir=ctx.obj["config_dir"],
            dry_run_generation=dry_run_generation,
        ),
    ))
    click.echo(f"Experiment completed: {report['rounds_completed']} rounds")
    click.echo("Report: artifacts/experiments/experiment_summary.json")


if __name__ == "__main__":
    cli()
