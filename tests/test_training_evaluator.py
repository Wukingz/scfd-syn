"""Tests for predictor metric evaluator helpers."""

from scfd_syn.training.evaluator import binary_metrics, compare_baseline_enhanced, summarize_by_group


class TestTrainingEvaluator:
    def test_binary_metrics(self):
        metrics = binary_metrics([0, 1, 1, 0], [0.1, 0.9, 0.4, 0.8])

        assert metrics["precision"] == 0.5
        assert metrics["recall"] == 0.5
        assert metrics["f1"] == 0.5
        assert 0.0 <= metrics["auc"] <= 1.0

    def test_group_summaries(self):
        records = [
            {"family_id": "A", "subtype_id": "A1", "label": 1, "score": 0.9},
            {"family_id": "A", "subtype_id": "A1", "label": 0, "score": 0.2},
            {"family_id": "B", "subtype_id": "B1", "label": 1, "score": 0.1},
        ]
        by_family = summarize_by_group(records, "family_id")
        by_subtype = summarize_by_group(records, "subtype_id")

        assert by_family["A"]["f1"] == 1.0
        assert "B1" in by_subtype

    def test_compare_baseline_enhanced(self):
        delta = compare_baseline_enhanced({"f1": 0.4, "auc": 0.6}, {"f1": 0.5, "auc": 0.55})

        assert round(delta["delta_f1"], 3) == 0.1
        assert round(delta["delta_auc"], 3) == -0.05
