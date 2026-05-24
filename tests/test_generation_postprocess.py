"""Tests for generation completion postprocessing."""

from scfd_syn.generation.postprocess import postprocess_completion, strip_markdown_fence


class TestGenerationPostprocess:
    def test_strips_markdown_fence(self):
        assert strip_markdown_fence("```json\n{\"a\": 1}\n```") == "{\"a\": 1}"

    def test_parses_json_completion(self):
        parsed = postprocess_completion(
            '{"metadata":{"family_id":"B","subtype_id":"B1"},'
            '"edited_function":"void f() { x = z; }","changed_lines":["x = z;"]}'
        )

        assert parsed.success is True
        assert parsed.metadata["family_id"] == "B"
        assert parsed.edited_line == "x = z;"
        assert parsed.edited_function == "void f() { x = z; }"

    def test_reports_unparseable_json(self):
        parsed = postprocess_completion("not json")

        assert parsed.success is False
        assert parsed.failure_reason == "completion is not parseable JSON"

    def test_reports_missing_edited_function(self):
        parsed = postprocess_completion('{"metadata": {}, "changed_lines": ["x = z;"]}')

        assert parsed.success is False
        assert parsed.failure_reason == "missing edited_function"

    def test_compact_schema_after_only_is_successful(self):
        parsed = postprocess_completion(
            '{"edit_action":"replace_line","after":"x = z;",'
            '"changed_slot_ids":["b1_rhs"],"rationale":"Wrong nearby variable."}'
        )

        assert parsed.success is True
        assert parsed.edit_action == "replace_line"
        assert parsed.edited_line == "x = z;"
        assert parsed.changed_lines == ["x = z;"]
        assert parsed.metadata["changed_slot_ids"] == ["b1_rhs"]
        assert parsed.metadata["rationale"] == "Wrong nearby variable."

    def test_parses_operator_guided_before_after(self):
        parsed = postprocess_completion(
            '{"operator":"M3.boundary_condition_change",'
            '"before":"if (a > b) {","after":"if (a >= b) {"}'
        )

        assert parsed.success is True
        assert parsed.edited_line == "if (a >= b) {"
        assert parsed.changed_lines == ["if (a >= b) {"]
        assert parsed.metadata["operator"] == "M3.boundary_condition_change"

    def test_parses_replace_line_edit_action(self):
        parsed = postprocess_completion(
            '{"edit_action":"replace_line","metadata":{"operator":"M3.argument_substitution"},'
            '"edited_function":"void f() { call(b); }","changed_lines":["call(b);"]}'
        )

        assert parsed.success is True
        assert parsed.edit_action == "replace_line"
        assert parsed.metadata["edit_action"] == "replace_line"
        assert parsed.edited_line == "call(b);"

    def test_parses_cannot_generate_as_quality_control_failure(self):
        parsed = postprocess_completion(
            '{"edit_action":"cannot_generate","metadata":{"template_id":"tpl-1","operator":"M3.argument_substitution"},'
            '"reason":"No safe local edit without inventing APIs."}'
        )

        assert parsed.success is False
        assert parsed.failure_reason == "cannot_generate"
        assert parsed.edit_action == "cannot_generate"
        assert parsed.metadata["reason"] == "No safe local edit without inventing APIs."

    def test_delete_line_keeps_empty_changed_line(self):
        parsed = postprocess_completion(
            '{"edit_action":"delete_line","metadata":{"operator":"M1.missing_extra_break"},'
            '"before":"break;","after":"","edited_function":"void f() {\\n}","changed_lines":[""]}'
        )

        assert parsed.success is True
        assert parsed.edit_action == "delete_line"
        assert parsed.edited_line == ""
        assert parsed.changed_lines == [""]
