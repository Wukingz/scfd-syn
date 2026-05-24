"""Feedback-driven weight update for the fixed taxonomy."""

from __future__ import annotations

from scfd_syn.catalog.schema import TargetCatalog
from scfd_syn.schemas.feedback import FamilyWeight, GapScore, SubtypeWeight


def update_family_weights(
    old_weights: dict[str, float],
    gap_scores: dict[str, GapScore],
    catalog: TargetCatalog,
    *,
    alpha: float = 0.2,
    min_weight: float = 0.25,
    max_weight: float = 3.0,
) -> tuple[dict[str, float], list[FamilyWeight]]:
    target = _target_weights(gap_scores)
    next_weights: dict[str, float] = {}
    changes: list[FamilyWeight] = []
    for fam in catalog.enabled_families():
        old = float(old_weights.get(fam.family_id, 1.0))
        new = _ema(old, target.get(fam.family_id, 1.0), alpha, min_weight, max_weight)
        next_weights[fam.family_id] = new
        changes.append(FamilyWeight(family=fam.family_id, old_weight=old, new_weight=new, reason="gap-score EMA update"))
    return next_weights, changes


def update_subtype_weights(
    old_weights: dict[str, float],
    gap_scores: dict[str, GapScore],
    catalog: TargetCatalog,
    *,
    alpha: float = 0.2,
    min_weight: float = 0.25,
    max_weight: float = 3.0,
) -> tuple[dict[str, float], list[SubtypeWeight]]:
    target = _target_weights(gap_scores)
    next_weights: dict[str, float] = {}
    changes: list[SubtypeWeight] = []
    for fam in catalog.enabled_families():
        for subtype in fam.enabled_subtypes():
            old = float(old_weights.get(subtype.subtype_id, 1.0))
            new = _ema(old, target.get(subtype.subtype_id, 1.0), alpha, min_weight, max_weight)
            next_weights[subtype.subtype_id] = new
            changes.append(
                SubtypeWeight(
                    family=fam.family_id,
                    subtype=subtype.subtype_id,
                    old_weight=old,
                    new_weight=new,
                    reason="gap-score EMA update",
                )
            )
    return next_weights, changes


def _target_weights(gap_scores: dict[str, GapScore]) -> dict[str, float]:
    if not gap_scores:
        return {}
    mean = sum(score.score for score in gap_scores.values()) / len(gap_scores)
    if mean <= 0:
        return {key: 1.0 for key in gap_scores}
    return {key: max(0.25, score.score / mean) for key, score in gap_scores.items()}


def _ema(old: float, target: float, alpha: float, min_weight: float, max_weight: float) -> float:
    value = (1.0 - alpha) * old + alpha * target
    return round(min(max(value, min_weight), max_weight), 6)
