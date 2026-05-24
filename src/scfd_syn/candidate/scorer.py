"""Configurable candidate scoring.

Linear weighted scoring with six components:
  1. structural_support  — how many catalog rule dimensions matched
  2. family_weight       — current round weight for the family
  3. subtype_weight      — current round weight for the subtype
  4. novelty             — bonus for under-represented subtypes
  5. failure_bonus       — reserved slot for feedback (defaults to 0)
  6. source_diversity    — bonus for less-seen files/functions
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from scfd_syn.candidate.weights import WeightTable
from scfd_syn.policy.generation_policy import PatternGenerationPolicy
from scfd_syn.schemas.candidate import ScoreBreakdown


class ScoringConfig(BaseModel):
    """Weights for combining score components."""
    w_structural: float = Field(default=0.30, description="Weight for structural_support")
    w_family: float = Field(default=0.15, description="Weight for family_weight")
    w_subtype: float = Field(default=0.20, description="Weight for subtype_weight")
    w_novelty: float = Field(default=0.20, description="Weight for novelty score")
    w_failure: float = Field(default=0.05, description="Weight for failure_bonus")
    w_diversity: float = Field(default=0.10, description="Weight for source_diversity")
    w_pattern_prior: float = Field(default=0.20, description="Weight for defect-profile pattern prior")
    w_danger: float = Field(default=0.25, description="Penalty weight for disabled/risky patterns")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ScoringConfig:
        return cls(**{k: v for k, v in d.items() if k in cls.model_fields})


def _structural_support_score(
    n_match_reasons: int,
    n_eligible_subtypes: int,
) -> float:
    """Score based on how strongly the catalog supports this location.

    More match reasons → higher structural support.
    Multiple eligible subtypes add a small bonus (multi-match versatility).
    """
    base = min(n_match_reasons / 4.0, 1.0)
    multi_bonus = min((n_eligible_subtypes - 1) * 0.1, 0.3) if n_eligible_subtypes > 1 else 0.0
    return min(base + multi_bonus, 1.0)


def _novelty_score(
    subtype_id: str,
    subtype_counts: Counter[str],
    total_matched: int,
) -> float:
    """Higher score for subtypes that are under-represented in the pool.

    If a subtype has appeared 0 times, novelty is 1.0.
    As count grows toward the uniform share, novelty drops toward 0.
    """
    if total_matched == 0:
        return 1.0
    count = subtype_counts.get(subtype_id, 0)
    n_subtypes = max(len(subtype_counts), 1)
    fair_share = total_matched / n_subtypes
    if fair_share <= 0:
        return 1.0
    ratio = count / fair_share
    return max(1.0 - ratio, 0.0)


def _source_diversity_score(
    file_path: str,
    function_id: str,
    file_counts: Counter[str],
    func_counts: Counter[str],
) -> float:
    """Bonus for locations in less-seen files and functions."""
    file_count = file_counts.get(file_path, 0)
    func_count = func_counts.get(function_id, 0)
    file_part = 1.0 / (1.0 + file_count)
    func_part = 1.0 / (1.0 + func_count)
    return (file_part + func_part) / 2.0


class CandidateScorer:
    """Scores candidate locations using linear-weighted components."""

    def __init__(
        self,
        weight_table: WeightTable,
        config: ScoringConfig | None = None,
        pattern_policy: PatternGenerationPolicy | None = None,
    ) -> None:
        self.weight_table = weight_table
        self.config = config or ScoringConfig()
        self.pattern_policy = pattern_policy
        self._subtype_counts: Counter[str] = Counter()
        self._file_counts: Counter[str] = Counter()
        self._func_counts: Counter[str] = Counter()
        self._total_scored = 0

    def update_counts(
        self,
        subtype_id: str,
        file_path: str,
        function_id: str,
    ) -> None:
        """Track running counts for novelty and diversity scoring."""
        self._subtype_counts[subtype_id] += 1
        self._file_counts[file_path] += 1
        self._func_counts[function_id] += 1
        self._total_scored += 1

    def score(
        self,
        primary_family_id: str,
        primary_subtype_id: str,
        n_match_reasons: int,
        n_eligible_subtypes: int,
        file_path: str,
        function_id: str,
        failure_bonus: float = 0.0,
        statement_pattern: str = "",
        mutability_factor: float = 1.0,
        safety_factor: float | None = None,
    ) -> ScoreBreakdown:
        """Compute a ScoreBreakdown for a single candidate."""
        structural = _structural_support_score(n_match_reasons, n_eligible_subtypes)
        fam_w = self.weight_table.family_weight(primary_family_id)
        sub_w = self.weight_table.subtype_weight(primary_subtype_id)
        novelty = _novelty_score(
            primary_subtype_id, self._subtype_counts, self._total_scored,
        )
        diversity = _source_diversity_score(
            file_path, function_id, self._file_counts, self._func_counts,
        )
        pattern_prior = (
            self.pattern_policy.pattern_prior_score(
                statement_pattern,
                mutability_factor=mutability_factor,
                safety_factor=safety_factor,
            )
            if self.pattern_policy and statement_pattern
            else 0.0
        )
        danger_penalty = 1.0 if self.pattern_policy and statement_pattern and self.pattern_policy.is_disabled(statement_pattern) else 0.0

        cfg = self.config
        total = (
            cfg.w_structural * structural
            + cfg.w_family * fam_w
            + cfg.w_subtype * sub_w
            + cfg.w_novelty * novelty
            + cfg.w_failure * failure_bonus
            + cfg.w_diversity * diversity
            + cfg.w_pattern_prior * pattern_prior
            - cfg.w_danger * danger_penalty
        )
        total = max(total, 0.0)

        return ScoreBreakdown(
            structural_support=round(structural, 4),
            family_weight=round(fam_w, 4),
            subtype_weight=round(sub_w, 4),
            novelty=round(novelty, 4),
            failure_bonus=round(failure_bonus, 4),
            source_diversity=round(diversity, 4),
            pattern_prior_score=round(pattern_prior, 4),
            danger_penalty=round(danger_penalty, 4),
            total=round(total, 4),
        )
