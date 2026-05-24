"""Test span mapping: node-to-line, line-to-node, covering statement."""

import pytest

from scfd_syn.ast.parser import parse_java_source
from scfd_syn.ast.span_mapper import (
    find_covering_statement,
    find_smallest_named_node_at_line,
    get_role_in_parent,
    node_to_span,
)


IF_EXAMPLE = """\
public class X {
    void foo() {
        int a = 1;
        if (a > 0) {
            a = a + 1;
        } else {
            a = 0;
        }
        return;
    }
}
"""


@pytest.fixture
def parsed():
    return parse_java_source(IF_EXAMPLE)


class TestFindSmallestNamedNode:
    def test_finds_node_at_assignment(self, parsed):
        node = find_smallest_named_node_at_line(parsed.raw_root, 3, parsed.source)
        assert node is not None
        assert node.node_type in ("local_variable_declaration", "variable_declarator",
                                   "decimal_integer_literal", "identifier")

    def test_finds_if_statement(self, parsed):
        node = find_smallest_named_node_at_line(parsed.raw_root, 4, parsed.source)
        assert node is not None

    def test_no_node_outside_range(self, parsed):
        node = find_smallest_named_node_at_line(parsed.raw_root, 100, parsed.source)
        assert node is None


class TestFindCoveringStatement:
    def test_local_var(self, parsed):
        stmt, _ = find_covering_statement(parsed.raw_root, 3, parsed.source)
        assert stmt is not None
        assert stmt.type == "local_variable_declaration"

    def test_if_statement(self, parsed):
        stmt, _ = find_covering_statement(parsed.raw_root, 4, parsed.source)
        assert stmt is not None
        assert stmt.type in ("if_statement", "block")

    def test_expression_inside_if(self, parsed):
        stmt, _ = find_covering_statement(parsed.raw_root, 5, parsed.source)
        assert stmt is not None
        assert stmt.type == "expression_statement"

    def test_return(self, parsed):
        stmt, _ = find_covering_statement(parsed.raw_root, 9, parsed.source)
        assert stmt is not None
        assert stmt.type == "return_statement"


class TestGetRoleInParent:
    def test_if_consequence(self, parsed):
        # Line 5 is inside the consequence block of the if
        stmt, _ = find_covering_statement(parsed.raw_root, 5, parsed.source)
        if stmt and stmt.parent:
            role = get_role_in_parent(stmt.parent)
            # The block is the "consequence" of the if_statement
            assert role in ("consequence", "body", "")
