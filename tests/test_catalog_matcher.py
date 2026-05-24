"""Test catalog matching logic."""

import pytest

from scfd_syn.ast.schemas import LineStructureRecord, NodeInfo, Span
from scfd_syn.catalog.loader import load_catalog
from scfd_syn.catalog.matcher import match_line
from scfd_syn.catalog.schema import TargetCatalog

from pathlib import Path

CATALOG_PATH = Path("configs/target_types/catalog.yaml")


@pytest.fixture
def catalog() -> TargetCatalog:
    return load_catalog(CATALOG_PATH)


def _make_record(
    statement_kind: str = "",
    parent_node_type: str = "",
    role_in_parent: str = "",
    covering_node_type: str = "",
) -> LineStructureRecord:
    covering = None
    if covering_node_type:
        covering = NodeInfo(
            node_type=covering_node_type,
            span=Span(start_line=1, end_line=1, start_col=0, end_col=10),
        )
    return LineStructureRecord(
        file_path="Test.java",
        release="test-1.0",
        original_line_number=1,
        statement_kind=statement_kind,
        parent_node_type=parent_node_type,
        role_in_parent=role_in_parent,
        covering_node=covering,
    )


class TestMatchCallInterface:
    def test_a1_expression_statement_with_method_invocation(self, catalog):
        rec = _make_record(
            statement_kind="expression_statement",
            covering_node_type="method_invocation",
        )
        result = match_line(rec, catalog)
        matched_ids = {m.subtype_id for m in result.matched_subtypes()}
        assert "A1" in matched_ids

    def test_a1_expression_statement_with_object_creation(self, catalog):
        rec = _make_record(
            statement_kind="expression_statement",
            covering_node_type="object_creation_expression",
        )
        result = match_line(rec, catalog)
        matched_ids = {m.subtype_id for m in result.matched_subtypes()}
        assert "A1" in matched_ids

    def test_a2_return_with_method_invocation(self, catalog):
        rec = _make_record(
            statement_kind="return_statement",
            covering_node_type="method_invocation",
        )
        result = match_line(rec, catalog)
        matched_ids = {m.subtype_id for m in result.matched_subtypes()}
        assert "A2" in matched_ids


class TestMatchStateValueFlow:
    def test_b1_assignment(self, catalog):
        rec = _make_record(
            statement_kind="expression_statement",
            parent_node_type="block",
            covering_node_type="assignment_expression",
        )
        result = match_line(rec, catalog)
        matched_ids = {m.subtype_id for m in result.matched_subtypes()}
        assert "B1" in matched_ids

    def test_b2_local_var_decl(self, catalog):
        rec = _make_record(
            statement_kind="local_variable_declaration",
            covering_node_type="variable_declarator",
        )
        result = match_line(rec, catalog)
        matched_ids = {m.subtype_id for m in result.matched_subtypes()}
        assert "B2" in matched_ids

    def test_b3_return_statement(self, catalog):
        rec = _make_record(statement_kind="return_statement")
        result = match_line(rec, catalog)
        matched_ids = {m.subtype_id for m in result.matched_subtypes()}
        assert "B3" in matched_ids

    def test_b3_throw_statement(self, catalog):
        rec = _make_record(statement_kind="throw_statement")
        result = match_line(rec, catalog)
        matched_ids = {m.subtype_id for m in result.matched_subtypes()}
        assert "B3" in matched_ids


class TestMatchControlFlow:
    def test_c1_if_statement(self, catalog):
        rec = _make_record(
            statement_kind="if_statement",
        )
        result = match_line(rec, catalog)
        matched_ids = {m.subtype_id for m in result.matched_subtypes()}
        assert "C1" in matched_ids

    def test_c1_while_statement(self, catalog):
        rec = _make_record(
            statement_kind="while_statement",
        )
        result = match_line(rec, catalog)
        matched_ids = {m.subtype_id for m in result.matched_subtypes()}
        assert "C1" in matched_ids

    def test_c1_for_statement(self, catalog):
        rec = _make_record(
            statement_kind="for_statement",
        )
        result = match_line(rec, catalog)
        matched_ids = {m.subtype_id for m in result.matched_subtypes()}
        assert "C1" in matched_ids

    def test_c3_break(self, catalog):
        rec = _make_record(statement_kind="break_statement")
        result = match_line(rec, catalog)
        matched_ids = {m.subtype_id for m in result.matched_subtypes()}
        assert "C3" in matched_ids

    def test_c3_continue(self, catalog):
        rec = _make_record(statement_kind="continue_statement")
        result = match_line(rec, catalog)
        matched_ids = {m.subtype_id for m in result.matched_subtypes()}
        assert "C3" in matched_ids

    def test_c4_catch_clause_body(self, catalog):
        rec = _make_record(
            statement_kind="block",
            parent_node_type="catch_clause",
            role_in_parent="body",
        )
        result = match_line(rec, catalog)
        matched_ids = {m.subtype_id for m in result.matched_subtypes()}
        assert "C4" in matched_ids


class TestMatchDeclarationSignature:
    def test_d1_method_declaration(self, catalog):
        rec = _make_record(
            parent_node_type="class_body",
            covering_node_type="method_declaration",
        )
        rec.containing_node_types = ["method_declaration", "formal_parameters"]
        result = match_line(rec, catalog)
        matched_ids = {m.subtype_id for m in result.matched_subtypes()}
        assert "D1" in matched_ids

    def test_d2_field_declaration(self, catalog):
        rec = _make_record(
            parent_node_type="class_body",
            covering_node_type="field_declaration",
        )
        result = match_line(rec, catalog)
        matched_ids = {m.subtype_id for m in result.matched_subtypes()}
        assert "D2" in matched_ids


class TestMatchFileTypeScaffold:
    def test_e1_import(self, catalog):
        rec = _make_record(
            parent_node_type="program",
            covering_node_type="import_declaration",
        )
        result = match_line(rec, catalog)
        matched_ids = {m.subtype_id for m in result.matched_subtypes()}
        assert "E1" in matched_ids

    def test_e2_class_declaration(self, catalog):
        rec = _make_record(covering_node_type="class_declaration")
        result = match_line(rec, catalog)
        matched_ids = {m.subtype_id for m in result.matched_subtypes()}
        assert "E2" in matched_ids


class TestMultipleMatches:
    def test_return_matches_both_a2_and_b3(self, catalog):
        rec = _make_record(
            statement_kind="return_statement",
            covering_node_type="method_invocation",
        )
        result = match_line(rec, catalog)
        matched_ids = {m.subtype_id for m in result.matched_subtypes()}
        assert "A2" in matched_ids
        assert "B3" in matched_ids

    def test_unmatched_line_has_no_matches(self, catalog):
        rec = _make_record(
            statement_kind="assert_statement",
            parent_node_type="block",
        )
        result = match_line(rec, catalog)
        assert not result.is_matched


class TestMatchReasons:
    def test_match_has_reasons(self, catalog):
        rec = _make_record(
            statement_kind="break_statement",
        )
        result = match_line(rec, catalog)
        c3_matches = [m for m in result.matches if m.subtype_id == "C3"]
        assert len(c3_matches) == 1
        assert c3_matches[0].matched
        assert len(c3_matches[0].match_reasons) > 0

    def test_reject_has_reasons(self, catalog):
        rec = _make_record(
            statement_kind="break_statement",
        )
        result = match_line(rec, catalog)
        non_matches = [m for m in result.matches if not m.matched and m.reject_reasons]
        assert len(non_matches) > 0
