"""Runtime helpers for enabling SCFD-Syn v2 policy in orchestration entrypoints."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from scfd_syn.policy.generation_policy import PatternGenerationPolicy, load_pattern_generation_policy
from scfd_syn.policy.operator_router import OperatorRouter


DEFAULT_DEFECT_PROFILE_PATH = Path("/root/SCFD-Syn/tools/defect_profile_output/defect_profile.json")


def build_runtime_policy(
    *,
    enabled: bool = True,
    defect_profile_path: Path | str | None = DEFAULT_DEFECT_PROFILE_PATH,
    pattern_policy_file: Path | str | None = None,
    project_profile_path: Path | str | None = None,
    arm_weight_overrides: dict[str, float] | None = None,
) -> tuple[PatternGenerationPolicy | None, OperatorRouter | None]:
    """Build the v2 policy/router pair used by CLI and round orchestration.

    *arm_weight_overrides* comes from the previous round's
    ``FeedbackDirective.arm_weight_overrides``.  Each key is an arm string
    ``"pattern|edit_family|operator_id"``; the value is the next-round weight
    computed by the feedback controller.  We aggregate per *operator_id* and
    convert to ``reward_scores`` consumed by :class:`OperatorRouter`.
    """
    if not enabled:
        return None, None
    profile = Path(defect_profile_path) if defect_profile_path else None
    if profile is not None and not profile.exists():
        profile = None
    project_profile = Path(project_profile_path) if project_profile_path else None
    policy = load_pattern_generation_policy(
        pattern_policy_file,
        profile_path=profile,
        project_profile_path=project_profile,
    )
    reward_scores = _arm_overrides_to_reward_scores(arm_weight_overrides)
    return policy, OperatorRouter(
        policy=policy,
        reward_scores=reward_scores,
    )


def _arm_overrides_to_reward_scores(
    overrides: dict[str, float] | None,
) -> dict[str, float]:
    """Convert arm-level weight overrides to per-operator reward scores.

    The arm key format is ``"pattern|edit_family|operator_id"``.  The same
    operator may appear across multiple patterns, so we average the weights
    and express the result as a deviation from the neutral baseline (1.0).
    A positive value means the operator performed above average; negative
    means below.
    """
    if not overrides:
        return {}
    op_weights: dict[str, list[float]] = defaultdict(list)
    for arm_key, weight in overrides.items():
        parts = arm_key.split("|")
        if len(parts) == 3:
            operator_id = parts[2]
            op_weights[operator_id].append(weight)
    return {
        op_id: sum(ws) / len(ws) - 1.0
        for op_id, ws in op_weights.items()
    }
