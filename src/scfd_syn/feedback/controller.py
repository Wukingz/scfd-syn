"""Feedback controller that prepares the next round."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from scfd_syn.catalog.schema import TargetCatalog
from scfd_syn.feedback.failure_mining import mine_failures
from scfd_syn.feedback.gap_score import compute_gap_scores
from scfd_syn.feedback.pattern_mapping import map_failures_to_taxonomy
from scfd_syn.feedback.weight_update import update_family_weights, update_subtype_weights
from scfd_syn.schemas.feedback import ArmReward, FeedbackControllerResult, FeedbackDirective
from scfd_syn.utils.io import read_jsonl, write_json, write_jsonl, write_yaml


BANNED_FEEDBACK_PATTERNS = {"other.generated_artifact", "other.unknown"}


class FeedbackControllerConfig(BaseModel):
    alpha: float = Field(default=0.2, ge=0.0, le=1.0)
    smoothing: float = Field(default=0.25, ge=0.0)
    min_weight: float = 0.25
    max_weight: float = 3.0
    false_negative_threshold: float = 0.5
    false_positive_threshold: float = 0.9
    boundary_low: float = 0.4
    boundary_high: float = 0.6
    arm_alpha: float = Field(default=0.3, ge=0.0, le=1.0)
    min_arm_weight: float = 0.2
    max_arm_weight: float = 3.0


def run_feedback_controller(
    *,
    round_index: int,
    catalog: TargetCatalog,
    prediction_records: list[dict[str, Any]],
    current_family_weights: dict[str, float] | None = None,
    current_subtype_weights: dict[str, float] | None = None,
    current_arm_weights: dict[str, float] | None = None,
    arm_reward_records: list[dict[str, Any]] | None = None,
    quick_eval_status: str = "missing_or_failed",
    config: FeedbackControllerConfig | None = None,
) -> FeedbackControllerResult:
    cfg = config or FeedbackControllerConfig()
    family_weights = current_family_weights or {fam.family_id: 1.0 for fam in catalog.enabled_families()}
    subtype_weights = current_subtype_weights or {
        sub.subtype_id: 1.0 for fam in catalog.enabled_families() for sub in fam.enabled_subtypes()
    }

    failures = mine_failures(
        prediction_records,
        false_negative_threshold=cfg.false_negative_threshold,
        false_positive_threshold=cfg.false_positive_threshold,
        boundary_low=cfg.boundary_low,
        boundary_high=cfg.boundary_high,
    )
    mappings = map_failures_to_taxonomy(failures, catalog)
    family_gap, subtype_gap = compute_gap_scores(failures, mappings, catalog, smoothing=cfg.smoothing)
    next_family, family_changes = update_family_weights(
        family_weights,
        family_gap,
        catalog,
        alpha=cfg.alpha,
        min_weight=cfg.min_weight,
        max_weight=cfg.max_weight,
    )
    next_subtype, subtype_changes = update_subtype_weights(
        subtype_weights,
        subtype_gap,
        catalog,
        alpha=cfg.alpha,
        min_weight=cfg.min_weight,
        max_weight=cfg.max_weight,
    )
    directive = FeedbackDirective(
        round_index=round_index + 1,
        family_weights=family_changes,
        subtype_weights=subtype_changes,
        prompt_hints=_prompt_hints(subtype_gap),
        budget_overrides=_budget_overrides(family_gap),
        arm_weight_overrides={k: v.next_weight for k, v in _update_arm_rewards(arm_reward_records or [], current_arm_weights or {}, cfg).items()},
        notes=f"Updated weights from {len(failures)} predictor failures; taxonomy unchanged.",
    )
    arm_rewards = _update_arm_rewards(arm_reward_records or [], current_arm_weights or {}, cfg)
    return FeedbackControllerResult(
        round_index=round_index,
        next_round_index=round_index + 1,
        failures=failures,
        mappings=mappings,
        family_gap_scores=family_gap,
        subtype_gap_scores=subtype_gap,
        next_round_family_weights=next_family,
        next_round_subtype_weights=next_subtype,
        directive_bundle=directive,
        example_pool_priority_updates=_example_priority_updates(subtype_gap),
        arm_rewards=arm_rewards,
        quick_eval_status=quick_eval_status,
    )


def run_feedback_from_artifacts(
    *,
    round_index: int,
    catalog: TargetCatalog,
    predictions_path: Path,
    output_dir: Path,
    current_family_weights: dict[str, float] | None = None,
    current_subtype_weights: dict[str, float] | None = None,
    current_arm_weights: dict[str, float] | None = None,
    arm_rewards_path: Path | None = None,
    quick_eval_status: str = "missing_or_failed",
    config: FeedbackControllerConfig | None = None,
) -> FeedbackControllerResult:
    records = read_jsonl(predictions_path) if predictions_path.exists() else []
    arm_records = read_jsonl(arm_rewards_path) if arm_rewards_path and arm_rewards_path.exists() else []
    result = run_feedback_controller(
        round_index=round_index,
        catalog=catalog,
        prediction_records=records,
        current_family_weights=current_family_weights,
        current_subtype_weights=current_subtype_weights,
        current_arm_weights=current_arm_weights,
        arm_reward_records=arm_records,
        quick_eval_status=quick_eval_status,
        config=config,
    )
    export_feedback(result, output_dir)
    return result


def export_feedback(result: FeedbackControllerResult, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    weights = {
        "family_weights": result.next_round_family_weights,
        "subtype_weights": result.next_round_subtype_weights,
    }
    return {
        "failures": write_jsonl(output_dir / "failures.jsonl", [f.model_dump(mode="json") for f in result.failures]),
        "mappings": write_jsonl(output_dir / "pattern_mappings.jsonl", [m.model_dump(mode="json") for m in result.mappings]),
        "directive": write_json(output_dir / "feedback_directive.json", result.directive_bundle.model_dump(mode="json")),
        "weights": write_yaml(output_dir / "next_round_weights.yaml", weights),
        "summary": write_json(output_dir / "feedback_summary.json", result.model_dump(mode="json")),
    }


def _prompt_hints(subtype_gap: dict) -> dict[str, str]:
    ranked = sorted(subtype_gap.values(), key=lambda score: score.score, reverse=True)
    return {
        score.key: "Prioritize templates that resemble recent predictor failures while preserving structural constraints."
        for score in ranked[:5]
        if score.count > 0
    }


def _budget_overrides(family_gap: dict) -> dict[str, int]:
    ranked = sorted(family_gap.values(), key=lambda score: score.score, reverse=True)
    return {score.key: max(1, int(round(score.score * 100))) for score in ranked if score.count > 0}


def _example_priority_updates(subtype_gap: dict) -> dict[str, float]:
    return {score.key: round(1.0 + score.score, 6) for score in subtype_gap.values() if score.count > 0}


def make_arm(statement_pattern: str, edit_family: str, operator_id: str) -> str:
    return f"{statement_pattern}|{edit_family}|{operator_id}"


def _update_arm_rewards(
    records: list[dict[str, Any]],
    current_weights: dict[str, float],
    cfg: FeedbackControllerConfig,
) -> dict[str, ArmReward]:
    rewards: dict[str, ArmReward] = {}
    for rec in records:
        pattern = str(rec.get("statement_pattern", ""))
        site_family = str(rec.get("site_family", ""))
        edit_family = str(rec.get("edit_family", ""))
        operator_id = str(rec.get("operator_id", rec.get("operator", "")))
        if pattern in BANNED_FEEDBACK_PATTERNS or site_family == "E" or edit_family == "M5":
            continue
        arm = str(rec.get("arm") or make_arm(pattern, edit_family, operator_id))
        old_weight = float(current_weights.get(arm, rec.get("current_weight", 1.0)))
        reward = (
            float(rec.get("delta_valid_auc", 0.0))
            + float(rec.get("delta_pr_auc", 0.0))
            + 0.5 * float(rec.get("cross_release_auc", 0.0))
            - max(float(rec.get("false_positive_shift", 0.0)), 0.0)
        )
        reward_ema = (1.0 - cfg.arm_alpha) * float(rec.get("reward_ema", 0.0)) + cfg.arm_alpha * reward
        next_weight = min(max(old_weight * (1.0 + reward_ema), cfg.min_arm_weight), cfg.max_arm_weight)
        rewards[arm] = ArmReward(
            arm=arm,
            statement_pattern=pattern,
            edit_family=edit_family,
            operator_id=operator_id,
            site_family=site_family,
            acceptance_rate=float(rec.get("acceptance_rate", 0.0)),
            validation_success_rate=float(rec.get("validation_success_rate", 0.0)),
            delta_valid_auc=float(rec.get("delta_valid_auc", 0.0)),
            delta_pr_auc=float(rec.get("delta_pr_auc", 0.0)),
            cross_release_auc=float(rec.get("cross_release_auc", 0.0)),
            false_positive_shift=float(rec.get("false_positive_shift", 0.0)),
            reward_ema=round(reward_ema, 6),
            current_weight=round(old_weight, 6),
            next_weight=round(next_weight, 6),
        )
    return rewards
