"""Tests for candidate scoring logic."""

import pytest
from collections import Counter

from scfd_syn.candidate.scorer import (
    CandidateScorer,
    ScoringConfig,
    _novelty_score,
    _source_diversity_score,
    _structural_support_score,
)
from scfd_syn.candidate.weights import WeightTable
from scfd_syn.policy import default_pattern_generation_policy
from scfd_syn.schemas.candidate import ScoreBreakdown


class TestStructuralSupportScore:
    def test_zero_reasons(self):
        assert _structural_support_score(0, 1) == 0.0

    def test_one_reason(self):
        score = _structural_support_score(1, 1)
        assert 0.2 < score < 0.3

    def test_four_reasons_caps_at_one(self):
        score = _structural_support_score(4, 1)
        assert score == 1.0

    def test_multi_subtype_bonus(self):
        single = _structural_support_score(2, 1)
        multi = _structural_support_score(2, 3)
        assert multi > single

    def test_caps_at_one(self):
        score = _structural_support_score(10, 5)
        assert score <= 1.0


class TestNoveltyScore:
    def test_no_prior_data(self):
        assert _novelty_score("A1", Counter(), 0) == 1.0

    def test_unseen_subtype(self):
        counts = Counter({"A1": 5, "B1": 5})
        score = _novelty_score("C1", counts, 10)
        assert score == 1.0

    def test_over_represented(self):
        counts = Counter({"A1": 20, "B1": 5})
        score = _novelty_score("A1", counts, 25)
        assert score < 0.1

    def test_exactly_fair_share(self):
        counts = Counter({"A1": 5, "B1": 5})
        score = _novelty_score("A1", counts, 10)
        assert score == 0.0


class TestSourceDiversityScore:
    def test_unseen_file(self):
        score = _source_diversity_score("X.java", "f1", Counter(), Counter())
        assert score == 1.0

    def test_seen_file_lowers_score(self):
        fc = Counter({"X.java": 10})
        score = _source_diversity_score("X.java", "f1", fc, Counter())
        assert score < 0.55


class TestCandidateScorer:
    def test_default_weights_produce_positive_score(self):
        wt = WeightTable({"A": 1.0}, {"A1": 1.0})
        scorer = CandidateScorer(wt)
        bd = scorer.score("A", "A1", 2, 1, "F.java", "f::m::1")
        assert bd.total > 0
        assert isinstance(bd, ScoreBreakdown)

    def test_higher_weight_increases_score(self):
        wt_low = WeightTable({"A": 0.5}, {"A1": 0.5})
        wt_high = WeightTable({"A": 2.0}, {"A1": 2.0})
        scorer_low = CandidateScorer(wt_low)
        scorer_high = CandidateScorer(wt_high)
        bd_low = scorer_low.score("A", "A1", 2, 1, "F.java", "f1")
        bd_high = scorer_high.score("A", "A1", 2, 1, "F.java", "f1")
        assert bd_high.total > bd_low.total

    def test_update_counts_affects_novelty(self):
        wt = WeightTable({"A": 1.0}, {"A1": 1.0})
        scorer = CandidateScorer(wt)
        bd1 = scorer.score("A", "A1", 2, 1, "F.java", "f1")
        for _ in range(20):
            scorer.update_counts("A1", "F.java", "f1")
        bd2 = scorer.score("A", "A1", 2, 1, "F.java", "f1")
        assert bd2.novelty <= bd1.novelty
        assert bd2.source_diversity <= bd1.source_diversity

    def test_custom_config(self):
        cfg = ScoringConfig(w_structural=1.0, w_family=0, w_subtype=0, w_novelty=0, w_failure=0, w_diversity=0)
        wt = WeightTable({"A": 1.0}, {"A1": 1.0})
        scorer = CandidateScorer(wt, cfg)
        bd = scorer.score("A", "A1", 4, 1, "F.java", "f1")
        assert bd.total == pytest.approx(bd.structural_support, abs=0.01)

    def test_scoring_config_from_dict(self):
        cfg = ScoringConfig.from_dict({"w_structural": 0.5, "w_novelty": 0.5, "extra_key": 99})
        assert cfg.w_structural == 0.5
        assert cfg.w_novelty == 0.5

    def test_profile_prior_boosts_enriched_pattern(self):
        policy = default_pattern_generation_policy()
        policy.entries["if_condition"].defect_count = 1000
        policy.entries["if_condition"].discriminability = 0.3
        policy.entries["if_condition"].lift = 2.0
        wt = WeightTable({"C": 1.0}, {"C1": 1.0})
        scorer = CandidateScorer(wt, pattern_policy=policy)

        bd = scorer.score("C", "C1", 2, 1, "F.java", "f1", statement_pattern="if_condition")

        assert bd.pattern_prior_score > 0
        assert bd.total > 0

    def test_disabled_pattern_gets_danger_penalty(self):
        policy = default_pattern_generation_policy()
        wt = WeightTable({"E": 1.0}, {"E1": 1.0})
        scorer = CandidateScorer(wt, pattern_policy=policy)

        bd = scorer.score("E", "E1", 2, 1, "F.java", "f1", statement_pattern="import")

        assert bd.pattern_prior_score == 0
        assert bd.danger_penalty == 1.0
