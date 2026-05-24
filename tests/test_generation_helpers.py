"""Shared helpers for generation tests."""

from scfd_syn.schemas.catalog import CatalogRef
from scfd_syn.schemas.template import EditableSlot, StructuralTemplate


def make_template() -> StructuralTemplate:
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
