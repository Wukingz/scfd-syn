"""Shared helpers for validation tests."""

from scfd_syn.schemas.catalog import CatalogRef
from scfd_syn.schemas.generation import GeneratedSample
from scfd_syn.schemas.template import EditableSlot, StructuralTemplate
from scfd_syn.schemas.validation import LabelAlignmentResult
from scfd_syn.validation.label_alignment import LineMappingIndex


def make_validation_template() -> StructuralTemplate:
    return StructuralTemplate(
        template_id="tpl::rel::Foo.java::10",
        candidate_id="rel::Foo.java::10",
        family_id="B",
        family_name="state_value_flow",
        subtype_id="B1",
        subtype_name="assignment_rhs",
        catalog_ref=CatalogRef(family="B", subtype="B1"),
        function_source="void f() {\n  x = y;\n}",
        target_line="x = y;",
        target_line_number=10,
        target_line_offset=13,
        statement_kind="expression_statement",
        node_type="assignment_expression",
        editable_slots=[
            EditableSlot(
                slot_id="b1_rhs",
                slot_type="rhs_expr",
                original_text="y",
                start_offset=17,
                end_offset=18,
                line_number=10,
                description="right-hand side",
            )
        ],
        visible_symbols=["x", "y", "z"],
        context_window=["void f() {", "x = y;", "}"],
        context_before=["void f() {"],
        context_after=["}"],
        file_path="Foo.java",
        function_name="f",
        release="rel-1.0",
    )


def make_generated_sample(**overrides) -> GeneratedSample:
    data = {
        "sample_id": "gen-1",
        "request_id": "req-1",
        "catalog_ref": CatalogRef(family="B", subtype="B1"),
        "raw_completion": "{}",
        "edited_line": "x = z;",
        "edited_function": "void f() {\n  x = z;\n}",
        "changed_lines": ["x = z;"],
        "metadata": {
            "family_id": "B",
            "subtype_id": "B1",
            "template_id": "tpl::rel::Foo.java::10",
            "changed_slot_ids": ["b1_rhs"],
        },
        "postprocess_success": True,
    }
    data.update(overrides)
    return GeneratedSample(**data)


def make_mapping() -> LineMappingIndex:
    return LineMappingIndex(
        filtered_by_file_line={"Foo.java": {10: 7, 11: 8}},
        labels_by_file_line={"Foo.java": {10: 0, 11: 0}},
    )
