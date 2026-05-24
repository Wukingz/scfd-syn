"""Budget-aware sampling from the candidate pool.

Enforces quotas at four levels:
  1. Total budget per round
  2. Per-family cap
  3. Per-subtype cap
  4. Per-file and per-function cap (source diversity)

A two-phase strategy ensures pattern diversity:
  Phase 1 (reserve): each PRIORITY statement_pattern gets a minimum
      number of slots filled first (sorted by score within each pattern).
  Phase 2 (greedy): remaining budget is filled by global score ranking,
      still respecting all caps.
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from typing import Any

from pydantic import BaseModel, Field

from scfd_syn.policy.generation_policy import PATTERN_BUDGETS, PatternGenerationPolicy
from scfd_syn.schemas.candidate import CandidateLocation

logger = logging.getLogger("scfd_syn.candidate")

# ---------------------------------------------------------------------------
# Reserve budget: 25% of total_budget, distributed proportionally using
# PATTERN_BUDGETS from generation_policy.  This is project-agnostic.
# ---------------------------------------------------------------------------
_RESERVE_RATIO: float = 0.25
_MIN_RESERVE_PER_PATTERN: int = 5


def _pattern_budget_share(pattern: str, pattern_policy: PatternGenerationPolicy | None = None) -> float:
    if pattern_policy is not None:
        entry = pattern_policy.entry_for(pattern)
        if pattern_policy.budget_source == "project":
            return max(entry.budget, 0.0)
        if entry.budget > 0:
            return entry.budget
    return PATTERN_BUDGETS.get(pattern, 0.02)


def _compute_pattern_reserve(
    pattern: str,
    total_budget: int,
    pattern_policy: PatternGenerationPolicy | None = None,
) -> int:
    """Dynamically compute reserve for a pattern from the active policy budget."""
    budget_share = _pattern_budget_share(pattern, pattern_policy)
    if budget_share <= 0:
        return 0
    return max(_MIN_RESERVE_PER_PATTERN, int(round(total_budget * _RESERVE_RATIO * budget_share)))


class BudgetConfig(BaseModel):
    """Quota limits for candidate sampling."""
    total_budget: int = Field(default=1000, ge=1, description="Max candidates per round")
    per_family: int = Field(default=300, ge=1, description="Max candidates per family")
    per_subtype: int = Field(default=100, ge=1, description="Max candidates per subtype")
    per_file: int = Field(default=30, ge=1, description="Max candidates per source file")
    per_function: int = Field(default=10, ge=1, description="Max candidates per function")
    enable_pattern_reserve: bool = Field(default=True, description="Enable phase-1 pattern reserve")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BudgetConfig:
        return cls(**{k: v for k, v in d.items() if k in cls.model_fields})


class SamplingReport(BaseModel):
    """Summary of the sampling process."""
    input_count: int = Field(default=0)
    output_count: int = Field(default=0)
    dropped_total_budget: int = Field(default=0)
    dropped_family_cap: int = Field(default=0)
    dropped_subtype_cap: int = Field(default=0)
    dropped_file_cap: int = Field(default=0)
    dropped_function_cap: int = Field(default=0)
    reserved_count: int = Field(default=0, description="Candidates admitted in reserve phase")
    family_counts: dict[str, int] = Field(default_factory=dict)
    subtype_counts: dict[str, int] = Field(default_factory=dict)
    pattern_counts: dict[str, int] = Field(default_factory=dict)
    selection_stats: dict[str, int | str] = Field(default_factory=dict)


def _try_admit(
    cand: CandidateLocation,
    sampled: list[CandidateLocation],
    budget: BudgetConfig,
    family_counts: Counter,
    subtype_counts: Counter,
    file_counts: Counter,
    func_counts: Counter,
    admitted_ids: set[str],
) -> bool:
    """Try to admit a candidate respecting all caps. Returns True if admitted."""
    if cand.candidate_id in admitted_ids:
        return False
    if len(sampled) >= budget.total_budget:
        return False
    fam = cand.primary_family_id
    sub = cand.primary_subtype_id
    if family_counts[fam] >= budget.per_family:
        return False
    if subtype_counts[sub] >= budget.per_subtype:
        return False
    if file_counts[cand.file_path] >= budget.per_file:
        return False
    if cand.function_id and func_counts[cand.function_id] >= budget.per_function:
        return False
    # Admit
    sampled.append(cand)
    admitted_ids.add(cand.candidate_id)
    family_counts[fam] += 1
    subtype_counts[sub] += 1
    file_counts[cand.file_path] += 1
    if cand.function_id:
        func_counts[cand.function_id] += 1
    return True


def sample_candidates(
    candidates: list[CandidateLocation],
    budget: BudgetConfig | None = None,
    pattern_policy: PatternGenerationPolicy | None = None,
) -> tuple[list[CandidateLocation], SamplingReport]:
    """Sample from the candidate pool respecting all budget constraints.

    Two-phase strategy:
      Phase 1 — reserve: for each PRIORITY pattern, admit up to its
          minimum reserve quota (sorted by score within that pattern).
      Phase 2 — greedy: fill remaining budget by global score ranking.

    Returns (sampled_candidates, report).
    """
    budget = budget or BudgetConfig()
    report = SamplingReport(input_count=len(candidates))

    family_counts: Counter[str] = Counter()
    subtype_counts: Counter[str] = Counter()
    file_counts: Counter[str] = Counter()
    func_counts: Counter[str] = Counter()
    sampled: list[CandidateLocation] = []
    admitted_ids: set[str] = set()

    # ── Phase 1: pattern reserve ──────────────────────────────────────
    if budget.enable_pattern_reserve:
        # Group candidates by statement_pattern, sorted by score within each
        by_pattern: dict[str, list[CandidateLocation]] = defaultdict(list)
        for cand in candidates:
            if cand.policy_tier == "priority":
                by_pattern[cand.statement_pattern].append(cand)
        for items in by_pattern.values():
            items.sort(key=lambda c: c.score, reverse=True)

        # Fill reserves: iterate patterns by lift descending so highest-value
        # patterns get first pick when subtype caps are still open.
        pattern_order = sorted(
            by_pattern.keys(),
            key=lambda p: max((c.lift for c in by_pattern[p]), default=0),
            reverse=True,
        )
        for pattern in pattern_order:
            reserve = _compute_pattern_reserve(pattern, budget.total_budget, pattern_policy)
            filled = 0
            for cand in by_pattern[pattern]:
                if filled >= reserve:
                    break
                if _try_admit(cand, sampled, budget, family_counts,
                              subtype_counts, file_counts, func_counts,
                              admitted_ids):
                    filled += 1

        report.reserved_count = len(sampled)
        logger.info("[sample] phase-1 reserve admitted %d candidates", len(sampled))

    # ── Phase 2: greedy by global score ───────────────────────────────
    sorted_cands = sorted(candidates, key=lambda c: c.score, reverse=True)

    for cand in sorted_cands:
        if len(sampled) >= budget.total_budget:
            report.dropped_total_budget += 1
            continue
        if cand.candidate_id in admitted_ids:
            continue

        fam = cand.primary_family_id
        sub = cand.primary_subtype_id

        if family_counts[fam] >= budget.per_family:
            report.dropped_family_cap += 1
            continue
        if subtype_counts[sub] >= budget.per_subtype:
            report.dropped_subtype_cap += 1
            continue
        if file_counts[cand.file_path] >= budget.per_file:
            report.dropped_file_cap += 1
            continue
        if cand.function_id and func_counts[cand.function_id] >= budget.per_function:
            report.dropped_function_cap += 1
            continue

        sampled.append(cand)
        admitted_ids.add(cand.candidate_id)
        family_counts[fam] += 1
        subtype_counts[sub] += 1
        file_counts[cand.file_path] += 1
        if cand.function_id:
            func_counts[cand.function_id] += 1

    report.output_count = len(sampled)
    report.family_counts = dict(family_counts)
    report.subtype_counts = dict(subtype_counts)
    # Pattern-level counts for diagnostics
    pattern_counts: Counter[str] = Counter()
    for cand in sampled:
        pattern_counts[cand.statement_pattern] += 1
    report.pattern_counts = dict(pattern_counts)

    logger.info(
        "[sample] %d -> %d candidates (reserved=%d, budget=%d, family_cap=%d, subtype_cap=%d)",
        len(candidates), len(sampled), report.reserved_count,
        budget.total_budget, budget.per_family, budget.per_subtype,
    )
    return sampled, report
