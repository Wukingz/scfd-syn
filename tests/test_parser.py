"""Test the Java AST parser wrapper."""

import pytest

from scfd_syn.ast.parser import parse_java_source, walk_tree


SIMPLE_CLASS = """\
public class Foo {
    public void bar(int x) {
        int y = x + 1;
        if (y > 0) {
            System.out.println(y);
        }
    }
}
"""

EMPTY_SOURCE = ""

BROKEN_SOURCE = "public class { void "


class TestParseJavaSource:
    def test_simple_parse(self):
        result = parse_java_source(SIMPLE_CLASS)
        assert result.success is True
        assert result.root is not None
        assert result.root.type == "program"

    def test_root_spans(self):
        result = parse_java_source(SIMPLE_CLASS)
        assert result.root.start_line == 1
        assert result.root.end_line >= 8

    def test_empty_source(self):
        result = parse_java_source(EMPTY_SOURCE)
        assert result.success is True

    def test_broken_source_still_parses(self):
        result = parse_java_source(BROKEN_SOURCE)
        assert result.success is True
        assert result.has_errors is True
        assert "ERROR" in result.error_message or "error" in result.error_message.lower() or result.has_errors

    def test_raw_root_accessible(self):
        result = parse_java_source(SIMPLE_CLASS)
        assert result.raw_root is not None
        assert result.raw_root.type == "program"


class TestWalkTree:
    def test_walks_named_nodes(self):
        result = parse_java_source(SIMPLE_CLASS)
        nodes = list(walk_tree(result.raw_root, result.source))
        types = [n.type for n in nodes]
        assert "class_declaration" in types
        assert "method_declaration" in types
        assert "if_statement" in types

    def test_node_text(self):
        result = parse_java_source(SIMPLE_CLASS)
        nodes = list(walk_tree(result.raw_root, result.source))
        method_nodes = [n for n in nodes if n.type == "method_declaration"]
        assert len(method_nodes) == 1
        assert "bar" in method_nodes[0].text
