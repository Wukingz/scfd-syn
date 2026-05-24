"""Tests for static approximate semantic validation."""

from scfd_syn.validation.semantic import validate_semantic

from tests.test_validation_helpers import make_generated_sample, make_validation_template


class TestValidationSemantic:
    def test_accepts_visible_symbol_replacement(self):
        template = make_validation_template()
        template.constraints.require_existing_symbols = True

        result = validate_semantic(make_generated_sample(), template)

        assert result.passed is True

    def test_rejects_undefined_variable_when_required(self):
        template = make_validation_template()
        template.constraints.require_existing_symbols = True
        sample = make_generated_sample(edited_line="x = ghost;", changed_lines=["x = ghost;"])

        result = validate_semantic(sample, template)

        assert result.passed is False
        assert result.message == "uses undefined variable"

    def test_rejects_malformed_selector(self):
        sample = make_generated_sample(edited_line="x..call();", changed_lines=["x..call();"])

        result = validate_semantic(sample, make_validation_template())

        assert result.passed is False
        assert result.message == "malformed receiver or selector"

    def test_marks_possible_invented_api_as_warning(self):
        sample = make_generated_sample(
            edited_line="factory.createConnectionWithUser();",
            changed_lines=["factory.createConnectionWithUser();"],
        )

        result = validate_semantic(sample, make_validation_template())

        assert result.passed is True
        assert result.details["risk_level"] == "high"
        assert "possible invented api: createConnectionWithUser" in result.details["warnings"]

    def test_allows_empty_changed_text_for_deletion_operator(self):
        sample = make_generated_sample(
            edited_line="",
            changed_lines=[""],
            metadata={
                "template_id": "tpl::rel::Foo.java::10",
                "family_id": "B",
                "subtype_id": "B1",
                "operator_id": "M1.missing_extra_break",
            },
        )

        result = validate_semantic(sample, make_validation_template())

        assert result.passed is True

    def test_rejects_no_arg_equals(self):
        sample = make_generated_sample(edited_line="this.equals();", changed_lines=["this.equals();"])

        result = validate_semantic(sample, make_validation_template())

        assert result.passed is False
        assert result.message == "obvious semantic error: equals requires an argument"

    def test_rejects_invalid_to_lower_case_argument(self):
        sample = make_generated_sample(edited_line="String key = token.toLowerCase(1);", changed_lines=["String key = token.toLowerCase(1);"])

        result = validate_semantic(sample, make_validation_template())

        assert result.passed is False
        assert result.message == "obvious semantic error: invalid toLowerCase argument"

    def test_rejects_bare_method_reference_assignment(self):
        sample = make_generated_sample(edited_line="session.consumer = createConsumer;", changed_lines=["session.consumer = createConsumer;"])

        result = validate_semantic(sample, make_validation_template())

        assert result.passed is False
        assert result.message == "obvious semantic error: bare method reference assignment"

    def test_rejects_boolean_style_call_assigned_to_object(self):
        sample = make_generated_sample(edited_line="Set values = map.containsKey(key);", changed_lines=["Set values = map.containsKey(key);"])

        result = validate_semantic(sample, make_validation_template())

        assert result.passed is False
        assert result.message == "obvious semantic error: boolean-style call assigned to object"
