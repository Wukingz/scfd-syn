"""Test line-level structure extraction."""

import pytest

from scfd_syn.ast.parser import parse_java_source
from scfd_syn.ast.structure_extractor import extract_line_structure


CODE = """\
public class Demo {
    void run() {
        int x = 10;
        if (x > 5) {
            x = x - 1;
        }
        String s = "hello";
    }
}
"""


@pytest.fixture
def parsed():
    return parse_java_source(CODE)


class TestExtractLineStructure:
    def test_local_var_declaration(self, parsed):
        struct = extract_line_structure(parsed, 3)
        assert struct["statement_kind"] == "local_variable_declaration"

    def test_if_statement_line(self, parsed):
        struct = extract_line_structure(parsed, 4)
        assert struct["statement_kind"] == "if_statement"

    def test_expression_inside_if(self, parsed):
        struct = extract_line_structure(parsed, 5)
        assert struct["statement_kind"] == "expression_statement"
        assert struct["parent_node_type"] == "block"

    def test_identifiers_extracted(self, parsed):
        struct = extract_line_structure(parsed, 5)
        assert "x" in struct["identifiers"]

    def test_operators_extracted(self, parsed):
        struct = extract_line_structure(parsed, 5)
        assert "-" in struct["operators"] or "=" in struct["operators"]

    def test_literals_extracted(self, parsed):
        struct = extract_line_structure(parsed, 3)
        assert "10" in struct["literals"]

    def test_string_literal(self, parsed):
        struct = extract_line_structure(parsed, 7)
        # String literal shows up either in literals or tokens
        all_tokens = struct["tokens"]
        assert any("hello" in t for t in all_tokens)

    def test_covering_node_present(self, parsed):
        struct = extract_line_structure(parsed, 3)
        assert struct["covering_node"] is not None

    def test_depth_positive_inside_if(self, parsed):
        struct = extract_line_structure(parsed, 5)
        assert struct["depth"] >= 2

    def test_tokens_nonempty(self, parsed):
        struct = extract_line_structure(parsed, 3)
        assert len(struct["tokens"]) > 0

    def test_class_level_line(self, parsed):
        struct = extract_line_structure(parsed, 1)
        # Class declaration line — no statement
        assert struct["statement_kind"] == "" or struct["statement_kind"] == "block"
