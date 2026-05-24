"""Tests for line-level label alignment."""

from scfd_syn.validation.label_alignment import align_labels, validate_label_alignment

from tests.test_validation_helpers import make_generated_sample, make_mapping, make_validation_template


class TestLabelAlignment:
    def test_aligns_changed_line_to_original_filtered_and_local(self):
        result = align_labels(make_generated_sample(), make_validation_template(), make_mapping())

        assert result.valid is True
        assert result.original_aligned_lines == [10]
        assert result.filtered_aligned_lines == [7]
        assert result.function_local_lines == [2]
        assert result.aligned_line_labels == [1]
        assert result.alignment_confidence == 1.0

    def test_rejects_missing_filtered_mapping(self):
        template = make_validation_template()
        template.target_line_number = 99
        result = align_labels(make_generated_sample(), template, make_mapping())

        assert result.valid is False
        assert "no filtered line mapping" in result.reason

    def test_validation_pass_result_carries_alignment(self):
        result = validate_label_alignment(make_generated_sample(), make_validation_template(), make_mapping())

        assert result.passed is True
        assert result.details["alignment"]["original_aligned_lines"] == [10]
