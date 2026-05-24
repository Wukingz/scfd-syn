"""Feedback controller for multi-round reweighting."""

from scfd_syn.feedback.controller import FeedbackControllerConfig, run_feedback_controller, run_feedback_from_artifacts
from scfd_syn.feedback.failure_mining import mine_failures
from scfd_syn.feedback.gap_score import compute_gap_scores
from scfd_syn.feedback.pattern_mapping import map_failure_to_taxonomy, map_failures_to_taxonomy
from scfd_syn.feedback.weight_update import update_family_weights, update_subtype_weights

__all__ = [
    "FeedbackControllerConfig",
    "compute_gap_scores",
    "map_failure_to_taxonomy",
    "map_failures_to_taxonomy",
    "mine_failures",
    "run_feedback_controller",
    "run_feedback_from_artifacts",
    "update_family_weights",
    "update_subtype_weights",
]
