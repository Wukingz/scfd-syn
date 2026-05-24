"""Shared helpers for stage-10 feedback tests."""

from scfd_syn.catalog.schema import CoarseFamilyDef, SubtypeDef, TargetCatalog


def make_catalog() -> TargetCatalog:
    return TargetCatalog(
        families=[
            CoarseFamilyDef(
                family_id="A",
                name="call_interface",
                subtypes=[
                    SubtypeDef(
                        subtype_id="A1",
                        name="call_statement",
                        eligible_statement_kinds=["expression_statement"],
                        eligible_node_patterns=["method_invocation"],
                    )
                ],
            ),
            CoarseFamilyDef(
                family_id="B",
                name="state_value_flow",
                subtypes=[
                    SubtypeDef(
                        subtype_id="B1",
                        name="assignment_rhs",
                        eligible_statement_kinds=["expression_statement"],
                        eligible_node_patterns=["assignment_expression"],
                    )
                ],
            ),
        ]
    )


def prediction_records() -> list[dict]:
    return [
        {
            "project": "p",
            "release": "r1",
            "file_path": "src/Foo.java",
            "line_number": 10,
            "true_label": 1,
            "score": 0.2,
            "family_id": "A",
            "subtype_id": "A1",
            "statement_kind": "expression_statement",
            "node_type": "method_invocation",
        },
        {
            "project": "p",
            "release": "r1",
            "file_path": "src/Bar.java",
            "line_number": 11,
            "true_label": 0,
            "score": 0.95,
            "family_id": "B",
            "subtype_id": "B1",
            "statement_kind": "expression_statement",
            "node_type": "assignment_expression",
        },
    ]
