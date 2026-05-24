"""Tests for feedback gap scoring."""

from scfd_syn.feedback.failure_mining import mine_failures
from scfd_syn.feedback.gap_score import compute_gap_scores
from scfd_syn.feedback.pattern_mapping import map_failures_to_taxonomy
from tests.test_feedback_helpers import make_catalog, prediction_records


def test_computes_family_and_subtype_gap_scores():
    catalog = make_catalog()
    failures = mine_failures(prediction_records())
    mappings = map_failures_to_taxonomy(failures, catalog)

    family_gap, subtype_gap = compute_gap_scores(failures, mappings, catalog, smoothing=0.1)

    assert set(family_gap) == {"A", "B"}
    assert set(subtype_gap) == {"A1", "B1"}
    assert family_gap["A"].count == 1
    assert family_gap["A"].score > 0
    assert abs(sum(score.score for score in family_gap.values()) - 1.0) < 0.00001
