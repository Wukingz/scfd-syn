"""Tests for generated sample deduplication."""

from scfd_syn.validation.dedup import DedupState, validate_dedup

from tests.test_validation_helpers import make_generated_sample


class TestValidationDedup:
    def test_accepts_first_sample_and_rejects_lexical_duplicate(self):
        state = DedupState()
        sample = make_generated_sample()

        assert validate_dedup(sample, state).passed is True
        result = validate_dedup(sample, state)

        assert result.passed is False
        assert result.message == "lexical duplicate"

    def test_rejects_pattern_duplicate_limit_per_subtype(self):
        state = DedupState(max_per_subtype_pattern=1)
        first = make_generated_sample(sample_id="s1", edited_function="void f(){ x = 1; }")
        second = make_generated_sample(sample_id="s2", edited_function="void f(){ y = 2; }")

        assert validate_dedup(first, state).passed is True
        result = validate_dedup(second, state)

        assert result.passed is False
        assert result.message == "family/subtype pattern duplicate limit reached"
