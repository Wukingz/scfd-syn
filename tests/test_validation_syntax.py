"""Tests for syntax validation."""

from scfd_syn.validation.syntax import validate_syntax

from tests.test_validation_helpers import make_generated_sample, make_validation_template


class TestValidationSyntax:
    def test_accepts_parseable_function_with_consistent_metadata(self):
        result = validate_syntax(make_generated_sample(), make_validation_template())

        assert result.passed is True

    def test_rejects_missing_edited_function(self):
        sample = make_generated_sample(edited_function=None)
        result = validate_syntax(sample, make_validation_template())

        assert result.passed is False
        assert result.message == "missing edited_function"

    def test_rejects_template_metadata_mismatch(self):
        sample = make_generated_sample(metadata={"template_id": "other", "family_id": "B", "subtype_id": "B1"})
        result = validate_syntax(sample, make_validation_template())

        assert result.passed is False
        assert result.message == "metadata template_id mismatch"

    def test_rejects_unbalanced_delimiters(self):
        sample = make_generated_sample(edited_function="void f() {\n x = z;\n")
        result = validate_syntax(sample, make_validation_template())

        assert result.passed is False
        assert result.message == "edited function has unbalanced delimiters"

    def test_rejects_no_op_edit(self):
        sample = make_generated_sample(edited_line="x = y;", changed_lines=["x = y;"])
        result = validate_syntax(sample, make_validation_template())

        assert result.passed is False
        assert result.message == "no-op edit"
