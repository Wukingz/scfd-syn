"""Public API for candidate selection stage.

Orchestrates: weight loading -> selection -> sampling -> export.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from scfd_syn.candidate.sampler import BudgetConfig, SamplingReport, sample_candidates
from scfd_syn.candidate.scorer import ScoringConfig
from scfd_syn.candidate.selector import select_candidates_for_release
from scfd_syn.candidate.weights import WeightTable, default_weights, load_weights
from scfd_syn.catalog.loader import load_catalog
from scfd_syn.catalog.schema import TargetCatalog
from scfd_syn.policy.generation_policy import PatternGenerationPolicy
from scfd_syn.policy.operator_router import OperatorRouter
from scfd_syn.schemas.candidate import CandidateLocation
from scfd_syn.utils.io import write_json, write_jsonl

logger = logging.getLogger("scfd_syn.candidate")


def select_and_sample(
    normalized_dir: Path,
    cache_dir: Path,
    catalog: TargetCatalog,
    releases: list[str],
    weight_table: WeightTable | None = None,
    scoring_config: ScoringConfig | None = None,
    budget_config: BudgetConfig | None = None,
    pattern_policy: PatternGenerationPolicy | None = None,
    operator_router: OperatorRouter | None = None,
    context_before: int = 5,
    context_after: int = 5,
    limit: int | None = None,
    allow_on_demand_ast: bool = True,
    selection_mode: str = "topk_ast",
    shallow_top_k: int | None = None,
    enable_safe_call_supply: bool = True,
    safe_call_boosts: dict[str, float] | None = None,
    safe_call_min_counts: dict[str, int] | None = None,
) -> tuple[list[CandidateLocation], SamplingReport]:
    """Run full candidate selection + sampling for given releases.

    Returns (sampled_candidates, sampling_report).
    """
    if weight_table is None:
        weight_table = default_weights(catalog)
    if budget_config is None:
        budget_config = BudgetConfig()
    effective_shallow_top_k = shallow_top_k or max(budget_config.total_budget * 3, 300)

    all_candidates: list[CandidateLocation] = []
    selection_stats: dict[str, int | str] = {}
    for release in releases:
        cands = select_candidates_for_release(
            normalized_dir=normalized_dir,
            release=release,
            cache_dir=cache_dir,
            catalog=catalog,
            weight_table=weight_table,
            scoring_config=scoring_config,
            pattern_policy=pattern_policy,
            operator_router=operator_router,
            context_before=context_before,
            context_after=context_after,
            limit=limit,
            allow_on_demand_ast=allow_on_demand_ast,
            selection_mode=selection_mode,
            shallow_top_k=effective_shallow_top_k,
            selection_stats=selection_stats,
            enable_safe_call_supply=enable_safe_call_supply,
            safe_call_boosts=safe_call_boosts,
            safe_call_min_counts=safe_call_min_counts,
        )
        all_candidates.extend(cands)

    sampled, report = sample_candidates(all_candidates, budget_config, pattern_policy=pattern_policy)
    report.selection_stats = selection_stats
    return sampled, report


def export_candidates(
    candidates: list[CandidateLocation],
    report: SamplingReport,
    output_dir: Path,
) -> dict[str, Path]:
    """Write candidates and report to disk.

    Returns dict of output file paths.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    cand_records = [c.model_dump(mode="json") for c in candidates]
    cand_path = write_jsonl(output_dir / "candidates.jsonl", cand_records)

    report_path = write_json(
        output_dir / "selection_report.json",
        report.model_dump(mode="json"),
    )

    summary = _build_summary(candidates, report)
    summary_path = write_json(output_dir / "selection_summary.json", summary)

    logger.info(
        "[export] %d candidates -> %s",
        len(candidates), output_dir,
    )
    return {
        "candidates": cand_path,
        "report": report_path,
        "summary": summary_path,
    }


def _build_summary(
    candidates: list[CandidateLocation],
    report: SamplingReport,
) -> dict[str, Any]:
    """Build a human-readable summary dict."""
    from collections import Counter

    family_counts: Counter[str] = Counter()
    subtype_counts: Counter[str] = Counter()
    project_counts: Counter[str] = Counter()
    pattern_counts: Counter[str] = Counter()
    tier_counts: Counter[str] = Counter()
    site_counts: Counter[str] = Counter()
    operator_counts: Counter[str] = Counter()
    safe_call_counts: Counter[str] = Counter()
    defect_count = 0

    for c in candidates:
        family_counts[c.primary_family_id] += 1
        subtype_counts[c.primary_subtype_id] += 1
        project_counts[c.project] += 1
        pattern_counts[c.statement_pattern or "unknown"] += 1
        tier_counts[c.policy_tier or "unknown"] += 1
        site_counts[c.site_family or "unknown"] += 1
        operator_counts[c.operator_id or "unknown"] += 1
        if c.safe_call_safety:
            safe_call_counts[c.safe_call_safety] += 1
        if c.line_label:
            defect_count += 1

    score_values = [c.score for c in candidates]
    avg_score = sum(score_values) / len(score_values) if score_values else 0.0
    multi_match = sum(1 for c in candidates if len(c.eligible_subtypes) > 1)

    return {
        "total_candidates": len(candidates),
        "from_pool": report.input_count,
        "avg_score": round(avg_score, 4),
        "defect_lines_included": defect_count,
        "multi_subtype_matches": multi_match,
        "per_family": dict(family_counts.most_common()),
        "per_subtype": dict(subtype_counts.most_common()),
        "per_project": dict(project_counts.most_common()),
        "per_statement_pattern": dict(pattern_counts.most_common()),
        "per_policy_tier": dict(tier_counts.most_common()),
        "per_site_family": dict(site_counts.most_common()),
        "per_operator": dict(operator_counts.most_common()),
        "per_safe_call_safety": dict(safe_call_counts.most_common()),
        "budget_drops": {
            "total_budget": report.dropped_total_budget,
            "family_cap": report.dropped_family_cap,
            "subtype_cap": report.dropped_subtype_cap,
            "file_cap": report.dropped_file_cap,
            "function_cap": report.dropped_function_cap,
        },
        "selection_stats": getattr(report, "selection_stats", {}),
    }
