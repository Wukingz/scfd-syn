"""Tests for fixed-structure prompt building."""

from scfd_syn.generation.directive_builder import build_directive
from scfd_syn.generation.example_pool import GenerationExample
from scfd_syn.generation.prompt_builder import build_generation_request, build_prompt_text

from tests.test_generation_helpers import make_template


class TestPromptBuilder:
    def test_prompt_contains_fixed_sections_and_template_json(self):
        template = make_template()
        directive = build_directive(template)
        prompt = build_prompt_text(template, directive, [])

        for section in [
            "# RULES",
            "# TASK",
            "# CONTEXT",
            "# EDITABLE",
            "# PATTERN_RULES",
            "# ACTIONS",
            "# OPERATOR_RULES",
            "# OUTPUT_CONTRACT",
        ]:
            assert section in prompt
        assert "family=B" in prompt
        assert "Return JSON only" in prompt
        assert '"edit_action":"replace_line|delete_line|cannot_generate"' in prompt
        assert "cannot_generate" in prompt
        assert "Do not output edited_function" in prompt

    def test_prompt_includes_family_subtype_examples(self):
        template = make_template()
        directive = build_directive(template)
        example = GenerationExample(
            family_id="B",
            subtype_id="B1",
            original_function="void f() { x = y; }",
            edited_function="void f() { x = z; }",
            changed_lines=["x = z;"],
            validation_summary="accepted",
            usefulness_score=0.9,
        )
        request = build_generation_request(template, directive, [example], round_index=2)

        assert request.family_id == "B"
        assert request.subtype_id == "B1"
        assert request.round_index == 2
        assert "Example 1: family=B, subtype=B1" in request.prompt_text
        assert request.template_snapshot["template_id"] == template.template_id

    def test_prompt_includes_operator_contract_when_present(self):
        template = make_template()
        template.statement_pattern = "assign_method_call"
        template.site_family = "A"
        template.edit_family = "M3"
        template.operator_id = "M3.argument_substitution"
        directive = build_directive(template)

        request = build_generation_request(template, directive, [])

        assert request.operator_id == "M3.argument_substitution"
        assert "# TASK" in request.prompt_text
        assert "operator=M3.argument_substitution" in request.prompt_text
        assert "Preserve receiver and method name" in request.prompt_text
        assert '"after":"edited target line; empty for delete_line"' in request.prompt_text

    def test_function_call_prompt_forbids_declarations(self):
        template = make_template()
        template.statement_pattern = "function_call"
        directive = build_directive(template)

        prompt = build_prompt_text(template, directive, [])

        assert "one invocation statement" in prompt
        assert "No return type" in prompt
        assert "method declaration" in prompt

    def test_deletion_operator_prompt_includes_delete_line(self):
        template = make_template()
        template.statement_pattern = "break"
        template.operator_id = "M1.missing_extra_break"
        directive = build_directive(template)

        prompt = build_prompt_text(template, directive, [])

        assert "delete_line" in prompt
        assert "after must be empty string" in prompt
