"""Tests for structure validation."""

from scfd_syn.validation.structure import validate_structure

from tests.test_validation_helpers import make_generated_sample, make_validation_template


class TestValidationStructure:
    def test_accepts_allowed_slot_edit(self):
        result = validate_structure(make_generated_sample(), make_validation_template())

        assert result.passed is True

    def test_rejects_unknown_slot(self):
        sample = make_generated_sample(metadata={"template_id": "tpl::rel::Foo.java::10", "changed_slot_ids": ["bad"]})
        result = validate_structure(sample, make_validation_template())

        assert result.passed is False
        assert result.message == "changed slot outside allowed slots"

    def test_rejects_statement_kind_change(self):
        sample = make_generated_sample(edited_line="return z;", changed_lines=["return z;"])
        result = validate_structure(sample, make_validation_template())

        assert result.passed is False
        assert result.message == "statement kind changed"

    def test_rejects_too_many_changed_lines(self):
        sample = make_generated_sample(changed_lines=["x = z;", "y = z;"])
        result = validate_structure(sample, make_validation_template())

        assert result.passed is False
        assert result.message == "too many changed lines"

    def test_rejects_method_signature_edit_for_statement_template(self):
        sample = make_generated_sample(
            edited_line="void execute(List<Object> objects) throws Exception;",
            changed_lines=["void execute(List<Object> objects) throws Exception;"],
        )
        result = validate_structure(sample, make_validation_template())

        assert result.passed is False
        assert result.message == "method signature changed"
