"""Tests for candidate sampling with budget constraints."""

import pytest

from scfd_syn.candidate.sampler import BudgetConfig, SamplingReport, sample_candidates
from scfd_syn.schemas.candidate import CandidateLocation, EligibleSubtype, ScoreBreakdown


def _make_candidate(
    file_path: str = "F.java",
    line: int = 1,
    family_id: str = "A",
    subtype_id: str = "A1",
    function_id: str = "f1",
    score: float = 1.0,
) -> CandidateLocation:
    return CandidateLocation(
        candidate_id=f"r::{file_path}::{line}",
        project="proj",
        release="r-1.0",
        file_path=file_path,
        original_line_number=line,
        source_line=f"line {line}",
        primary_family_id=family_id,
        primary_subtype_id=subtype_id,
        function_id=function_id,
        function_name="m",
        eligible_families=[family_id],
        eligible_subtypes=[
            EligibleSubtype(
                family_id=family_id, family_name="fam",
                subtype_id=subtype_id, subtype_name="sub",
            )
        ],
        score=score,
        score_breakdown=ScoreBreakdown(total=score),
    )


class TestSampleCandidates:
    def test_empty_pool(self):
        sampled, report = sample_candidates([])
        assert len(sampled) == 0
        assert report.input_count == 0
        assert report.output_count == 0

    def test_within_budget(self):
        cands = [_make_candidate(line=i) for i in range(1, 6)]
        budget = BudgetConfig(total_budget=100, per_family=50, per_subtype=50, per_file=50, per_function=50)
        sampled, report = sample_candidates(cands, budget)
        assert len(sampled) == 5
        assert report.output_count == 5

    def test_total_budget_enforced(self):
        cands = [_make_candidate(line=i) for i in range(1, 20)]
        budget = BudgetConfig(total_budget=5, per_family=100, per_subtype=100, per_file=100, per_function=100)
        sampled, report = sample_candidates(cands, budget)
        assert len(sampled) == 5
        assert report.dropped_total_budget > 0

    def test_family_cap_enforced(self):
        cands = [_make_candidate(line=i, family_id="A", subtype_id="A1") for i in range(1, 20)]
        budget = BudgetConfig(total_budget=100, per_family=3, per_subtype=100, per_file=100, per_function=100)
        sampled, report = sample_candidates(cands, budget)
        assert len(sampled) == 3
        assert report.dropped_family_cap > 0

    def test_subtype_cap_enforced(self):
        cands = [_make_candidate(line=i, subtype_id="B2") for i in range(1, 20)]
        budget = BudgetConfig(total_budget=100, per_family=100, per_subtype=4, per_file=100, per_function=100)
        sampled, report = sample_candidates(cands, budget)
        assert len(sampled) == 4
        assert report.dropped_subtype_cap > 0

    def test_file_cap_enforced(self):
        cands = [_make_candidate(file_path="Same.java", line=i) for i in range(1, 20)]
        budget = BudgetConfig(total_budget=100, per_family=100, per_subtype=100, per_file=5, per_function=100)
        sampled, report = sample_candidates(cands, budget)
        assert len(sampled) == 5
        assert report.dropped_file_cap > 0

    def test_function_cap_enforced(self):
        cands = [_make_candidate(line=i, function_id="fn_1") for i in range(1, 20)]
        budget = BudgetConfig(total_budget=100, per_family=100, per_subtype=100, per_file=100, per_function=3)
        sampled, report = sample_candidates(cands, budget)
        assert len(sampled) == 3
        assert report.dropped_function_cap > 0

    def test_sorted_by_score_descending(self):
        cands = [
            _make_candidate(line=1, score=0.1),
            _make_candidate(line=2, score=0.9),
            _make_candidate(line=3, score=0.5),
        ]
        budget = BudgetConfig(total_budget=2, per_family=10, per_subtype=10, per_file=10, per_function=10)
        sampled, _ = sample_candidates(cands, budget)
        assert sampled[0].score >= sampled[1].score

    def test_report_has_family_and_subtype_counts(self):
        cands = [
            _make_candidate(line=1, family_id="A", subtype_id="A1"),
            _make_candidate(line=2, family_id="B", subtype_id="B1"),
            _make_candidate(line=3, family_id="A", subtype_id="A2"),
        ]
        _, report = sample_candidates(cands)
        assert report.family_counts["A"] == 2
        assert report.family_counts["B"] == 1
        assert report.subtype_counts["A1"] == 1

    def test_budget_config_from_dict(self):
        cfg = BudgetConfig.from_dict({"total_budget": 500, "per_file": 15, "ignored": True})
        assert cfg.total_budget == 500
        assert cfg.per_file == 15
        assert cfg.per_family == 300  # default
