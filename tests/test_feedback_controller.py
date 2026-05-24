"""Tests for the feedback controller."""

from scfd_syn.feedback.controller import FeedbackControllerConfig, run_feedback_controller
from tests.test_feedback_helpers import make_catalog, prediction_records


def test_feedback_controller_outputs_next_round_weights_and_directive():
    result = run_feedback_controller(
        round_index=0,
        catalog=make_catalog(),
        prediction_records=prediction_records(),
        current_family_weights={"A": 1.0, "B": 1.0},
        current_subtype_weights={"A1": 1.0, "B1": 1.0},
        config=FeedbackControllerConfig(alpha=0.5, smoothing=0.1),
    )

    assert len(result.failures) == 2
    assert result.directive_bundle.round_index == 1
    assert set(result.next_round_family_weights) == {"A", "B"}
    assert "A1" in result.next_round_subtype_weights
    assert "taxonomy unchanged" in result.directive_bundle.notes


def test_feedback_controller_updates_arm_weights():
    result = run_feedback_controller(
        round_index=0,
        catalog=make_catalog(),
        prediction_records=[],
        current_arm_weights={"if_condition|M3|M3.boundary_condition_change": 1.0},
        arm_reward_records=[
            {
                "statement_pattern": "if_condition",
                "edit_family": "M3",
                "operator_id": "M3.boundary_condition_change",
                "delta_valid_auc": 0.1,
                "delta_pr_auc": 0.05,
            }
        ],
        config=FeedbackControllerConfig(arm_alpha=0.5),
    )

    arm = "if_condition|M3|M3.boundary_condition_change"
    assert arm in result.arm_rewards
    assert result.arm_rewards[arm].next_weight > 1.0
    assert result.directive_bundle.arm_weight_overrides[arm] == result.arm_rewards[arm].next_weight


def test_feedback_controller_skips_disabled_arms():
    result = run_feedback_controller(
        round_index=0,
        catalog=make_catalog(),
        prediction_records=[],
        arm_reward_records=[
            {
                "statement_pattern": "other.generated_artifact",
                "site_family": "E",
                "edit_family": "M5",
                "operator_id": "M5.signature_change",
                "delta_valid_auc": 0.5,
            }
        ],
    )

    assert result.arm_rewards == {}
    assert result.directive_bundle.arm_weight_overrides == {}
