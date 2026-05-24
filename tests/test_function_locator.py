"""Test function/method/constructor location."""

import pytest

from scfd_syn.ast.parser import parse_java_source
from scfd_syn.ast.function_locator import extract_all_functions, locate_enclosing_function


MULTI_METHOD = """\
public class Calc {
    private int value;

    public Calc(int v) {
        this.value = v;
    }

    public int add(int x) {
        return this.value + x;
    }

    public static void main(String[] args) {
        Calc c = new Calc(10);
        System.out.println(c.add(5));
    }
}
"""


@pytest.fixture
def parsed():
    return parse_java_source(MULTI_METHOD)


class TestExtractAllFunctions:
    def test_finds_constructor_and_methods(self, parsed):
        funcs = extract_all_functions(parsed, "Calc.java")
        names = [f.function_name for f in funcs]
        assert "Calc" in names
        assert "add" in names
        assert "main" in names
        assert len(funcs) == 3

    def test_function_id_format(self, parsed):
        funcs = extract_all_functions(parsed, "Calc.java")
        for f in funcs:
            assert f.function_id.startswith("Calc.java::")

    def test_class_name(self, parsed):
        funcs = extract_all_functions(parsed, "Calc.java")
        for f in funcs:
            assert f.class_name == "Calc"

    def test_constructor_kind(self, parsed):
        funcs = extract_all_functions(parsed, "Calc.java")
        ctor = [f for f in funcs if f.function_name == "Calc"][0]
        assert ctor.kind == "constructor_declaration"

    def test_method_kind(self, parsed):
        funcs = extract_all_functions(parsed, "Calc.java")
        add = [f for f in funcs if f.function_name == "add"][0]
        assert add.kind == "method_declaration"

    def test_modifiers(self, parsed):
        funcs = extract_all_functions(parsed, "Calc.java")
        main = [f for f in funcs if f.function_name == "main"][0]
        assert "public" in main.modifiers
        assert "static" in main.modifiers

    def test_return_type(self, parsed):
        funcs = extract_all_functions(parsed, "Calc.java")
        add = [f for f in funcs if f.function_name == "add"][0]
        assert add.return_type == "int"

    def test_parameter_count(self, parsed):
        funcs = extract_all_functions(parsed, "Calc.java")
        main = [f for f in funcs if f.function_name == "main"][0]
        assert main.parameter_count == 1

    def test_signature_and_body_spans(self, parsed):
        funcs = extract_all_functions(parsed, "Calc.java")
        add = [f for f in funcs if f.function_name == "add"][0]
        assert add.signature_span.start_line <= add.body_span.start_line
        assert add.body_span.end_line == add.end_line


class TestLocateEnclosingFunction:
    def test_line_inside_add(self, parsed):
        fc = locate_enclosing_function(parsed, 9, "Calc.java")
        assert fc is not None
        assert fc.function_name == "add"

    def test_line_inside_constructor(self, parsed):
        fc = locate_enclosing_function(parsed, 5, "Calc.java")
        assert fc is not None
        assert fc.function_name == "Calc"

    def test_class_level_line_returns_none(self, parsed):
        fc = locate_enclosing_function(parsed, 2, "Calc.java")
        assert fc is None

    def test_line_outside_class(self, parsed):
        fc = locate_enclosing_function(parsed, 100, "Calc.java")
        assert fc is None
