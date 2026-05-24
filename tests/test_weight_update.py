"""Tests for taxonomy weight updates."""

from scfd_syn.feedback.gap_score import GapScore
from scfd_syn.feedback.weight_update import update_family_weights, update_subtype_weights
from tests.test_feedback_helpers import make_catalog


def test_updates_family_weights_with_ema():
    catalog = make_catalog()
    gaps = {
        "A": GapScore(key="A", level="family", score=0.8, count=2),
        "B": GapScore(key="B", level="family", score=0.2, count=0),
    }

    weights, changes = update_family_weights({"A": 1.0, "B": 1.0}, gaps, catalog, alpha=0.5)

    assert weights["A"] > weights["B"]
    assert len(changes) == 2


def test_updates_subtype_weights_without_new_subtypes():
    catalog = make_catalog()
    gaps = {
        "A1": GapScore(key="A1", level="subtype", score=0.8, count=2),
        "B1": GapScore(key="B1", level="subtype", score=0.2, count=0),
    }

    weights, _changes = update_subtype_weights({"A1": 1.0, "B1": 1.0}, gaps, catalog, alpha=0.5)

    assert set(weights) == {"A1", "B1"}
    assert weights["A1"] > 1.0
