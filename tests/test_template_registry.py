"""Tests for subtype extractor registry behavior."""

from scfd_syn.schemas.candidate import CandidateLocation
from scfd_syn.schemas.template import StructuralTemplate
from scfd_syn.template.registry import failed_template, get_extractor, register_extractor


def _candidate(subtype_id: str = "Z9") -> CandidateLocation:
    return CandidateLocation(
        candidate_id="rel::Foo.java::3",
        release="rel-1.0",
        file_path="Foo.java",
        original_line_number=3,
        function_name="f",
        function_source="void f() {\n  x = y;\n}",
        source_line="x = y;",
        statement_kind="expression_statement",
        node_type="assignment_expression",
        primary_family_id=subtype_id[:1],
        primary_subtype_id=subtype_id,
        symbol_context=["x", "y"],
        context_before=["void f() {"],
        context_after=["}"],
    )


class TestTemplateRegistry:
    def test_register_and_lookup_extractor(self):
        def extractor(candidate: CandidateLocation) -> StructuralTemplate:
            return failed_template(candidate, "Z9", "test extractor")

        register_extractor("Z9", extractor)

        assert get_extractor("Z9") is extractor

    def test_failed_template_wraps_common_fields(self):
        candidate = _candidate("Z8")
        template = failed_template(candidate, "Z8", "not supported")

        assert template.template_id == "tpl::rel::Foo.java::3"
        assert template.catalog_ref.family == "Z"
        assert template.catalog_ref.subtype == "Z8"
        assert template.extraction_success is False
        assert template.failure_reason == "not supported"
        assert template.context_window == ["void f() {", "x = y;", "}"]
