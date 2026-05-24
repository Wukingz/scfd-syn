"""Tests for family/subtype budgeting and weight interaction."""

import pytest
from pathlib import Path

from scfd_syn.candidate.sampler import BudgetConfig, sample_candidates
from scfd_syn.candidate.scorer import CandidateScorer, ScoringConfig
from scfd_syn.candidate.weights import (
    DEFAULT_FAMILY_WEIGHT,
    DEFAULT_SUBTYPE_WEIGHT,
    WeightTable,
    default_weights,
    load_weights,
    save_weights,
)
from scfd_syn.catalog.loader import load_catalog
from scfd_syn.catalog.schema import TargetCatalog
from scfd_syn.schemas.candidate import CandidateLocation, EligibleSubtype, ScoreBreakdown


CATALOG_PATH = Path("configs/target_types/catalog.yaml")


@pytest.fixture
def catalog() -> TargetCatalog:
    return load_catalog(CATALOG_PATH)


def _make_candidate(
    family_id: str, subtype_id: str,
    file_path: str = "F.java", line: int = 1,
    function_id: str = "f1", score: float = 0.5,
) -> CandidateLocation:
    return CandidateLocation(
        candidate_id=f"r::{file_path}::{line}",
        project="p",
        release="r-1.0",
        file_path=file_path,
        original_line_number=line,
        source_line="x",
        primary_family_id=family_id,
        primary_subtype_id=subtype_id,
        function_id=function_id,
        function_name="m",
        eligible_families=[family_id],
        eligible_subtypes=[
            EligibleSubtype(family_id=family_id, family_name="f", subtype_id=subtype_id, subtype_name="s")
        ],
        score=score,
        score_breakdown=ScoreBreakdown(total=score),
    )


class TestDefaultWeights:
    def test_all_families_have_weights(self, catalog):
        wt = default_weights(catalog)
        for fam in catalog.enabled_families():
            assert wt.family_weight(fam.family_id) == DEFAULT_FAMILY_WEIGHT

    def test_all_subtypes_have_weights(self, catalog):
        wt = default_weights(catalog)
        for _, sub in catalog.all_enabled_subtypes():
            assert wt.subtype_weight(sub.subtype_id) == DEFAULT_SUBTYPE_WEIGHT

    def test_unknown_family_returns_default(self):
        wt = WeightTable()
        assert wt.family_weight("Z") == DEFAULT_FAMILY_WEIGHT

    def test_unknown_subtype_returns_default(self):
        wt = WeightTable()
        assert wt.subtype_weight("Z9") == DEFAULT_SUBTYPE_WEIGHT


class TestWeightPersistence:
    def test_save_and_load(self, catalog, tmp_path):
        wt = default_weights(catalog)
        wt.set_family_weight("A", 2.5)
        wt.set_subtype_weight("B1", 0.3)

        path = tmp_path / "weights.yaml"
        save_weights(wt, path)
        loaded = load_weights(path, catalog)

        assert loaded.family_weight("A") == 2.5
        assert loaded.subtype_weight("B1") == 0.3
        assert loaded.family_weight("B") == DEFAULT_FAMILY_WEIGHT

    def test_missing_file_returns_defaults(self, catalog, tmp_path):
        wt = load_weights(tmp_path / "nonexistent.yaml", catalog)
        assert wt.family_weight("A") == DEFAULT_FAMILY_WEIGHT


class TestWeightTable:
    def test_to_dict(self):
        wt = WeightTable({"A": 1.5}, {"A1": 0.8})
        d = wt.to_dict()
        assert d["family_weights"]["A"] == 1.5
        assert d["subtype_weights"]["A1"] == 0.8

    def test_set_and_get(self):
        wt = WeightTable()
        wt.set_family_weight("X", 3.0)
        assert wt.family_weight("X") == 3.0

    def test_ids_sorted(self):
        wt = WeightTable({"C": 1, "A": 1, "B": 1}, {})
        assert wt.family_ids == ["A", "B", "C"]


class TestFamilySubtypeBudgetInteraction:
    def test_mixed_families_respect_caps(self):
        cands = []
        for i in range(10):
            cands.append(_make_candidate("A", "A1", line=i + 1, file_path=f"F{i}.java", function_id=f"f{i}"))
        for i in range(10):
            cands.append(_make_candidate("B", "B1", line=i + 1, file_path=f"G{i}.java", function_id=f"g{i}"))

        budget = BudgetConfig(total_budget=100, per_family=5, per_subtype=100, per_file=100, per_function=100)
        sampled, report = sample_candidates(cands, budget)
        assert report.family_counts.get("A", 0) <= 5
        assert report.family_counts.get("B", 0) <= 5
        assert len(sampled) == 10

    def test_subtype_cap_within_family(self):
        cands = []
        for i in range(10):
            cands.append(_make_candidate("A", "A1", line=i + 1, file_path=f"F{i}.java", function_id=f"f{i}"))
        for i in range(10):
            cands.append(_make_candidate("A", "A2", line=i + 100, file_path=f"G{i}.java", function_id=f"g{i}"))

        budget = BudgetConfig(total_budget=100, per_family=100, per_subtype=3, per_file=100, per_function=100)
        sampled, report = sample_candidates(cands, budget)
        assert report.subtype_counts.get("A1", 0) <= 3
        assert report.subtype_counts.get("A2", 0) <= 3
        assert len(sampled) == 6

    def test_higher_weight_preferred_via_scoring(self, catalog):
        wt = WeightTable({"A": 1.0, "B": 3.0}, {"A1": 1.0, "B1": 3.0})
        scorer = CandidateScorer(wt)

        bd_a = scorer.score("A", "A1", 2, 1, "F.java", "f1")
        bd_b = scorer.score("B", "B1", 2, 1, "G.java", "g1")
        assert bd_b.total > bd_a.total

    def test_diversity_prevents_file_monopoly(self):
        cands_same = [_make_candidate("A", "A1", file_path="Same.java", line=i, function_id=f"f{i}", score=1.0) for i in range(1, 20)]
        cands_diverse = [_make_candidate("A", "A1", file_path=f"F{i}.java", line=1, function_id=f"f{i}", score=0.5) for i in range(1, 20)]
        all_cands = cands_same + cands_diverse

        budget = BudgetConfig(total_budget=15, per_family=100, per_subtype=100, per_file=3, per_function=100)
        sampled, _ = sample_candidates(all_cands, budget)
        from collections import Counter
        file_dist = Counter(c.file_path for c in sampled)
        assert file_dist.get("Same.java", 0) <= 3
