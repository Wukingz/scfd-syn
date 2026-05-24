"""Test symbol table extraction."""

import pytest

from scfd_syn.ast.parser import parse_java_source
from scfd_syn.ast.symbol_table import extract_all_symbol_tables


CLASS_WITH_FIELDS = """\
public class Service {
    private String name;
    private int count;

    public Service(String name) {
        this.name = name;
        this.count = 0;
    }

    public int process(int x, int y) {
        int result = x + y;
        String msg = "done";
        return result;
    }
}
"""


@pytest.fixture
def tables():
    parsed = parse_java_source(CLASS_WITH_FIELDS)
    return extract_all_symbol_tables(parsed, "Service.java")


class TestSymbolTableExtraction:
    def test_finds_all_functions(self, tables):
        names = [t.function_id for t in tables]
        assert len(tables) == 2  # constructor + process

    def test_constructor_params(self, tables):
        ctor = [t for t in tables if "Service" in t.function_id and "5" in t.function_id][0]
        param_names = [p.name for p in ctor.parameters]
        assert "name" in param_names

    def test_method_params(self, tables):
        proc = [t for t in tables if "process" in t.function_id][0]
        param_names = [p.name for p in proc.parameters]
        assert "x" in param_names
        assert "y" in param_names
        param_types = [p.symbol_type for p in proc.parameters]
        assert "int" in param_types

    def test_local_variables(self, tables):
        proc = [t for t in tables if "process" in t.function_id][0]
        local_names = [v.name for v in proc.local_variables]
        assert "result" in local_names
        assert "msg" in local_names

    def test_local_variable_types(self, tables):
        proc = [t for t in tables if "process" in t.function_id][0]
        result_entry = [v for v in proc.local_variables if v.name == "result"][0]
        assert result_entry.symbol_type == "int"
        msg_entry = [v for v in proc.local_variables if v.name == "msg"][0]
        assert msg_entry.symbol_type == "String"

    def test_fields(self, tables):
        proc = [t for t in tables if "process" in t.function_id][0]
        field_names = [f.name for f in proc.fields]
        assert "name" in field_names
        assert "count" in field_names

    def test_methods_visible(self, tables):
        ctor = tables[0]
        method_names = [m.name for m in ctor.methods]
        assert "process" in method_names

    def test_return_type(self, tables):
        proc = [t for t in tables if "process" in t.function_id][0]
        assert proc.return_type == "int"
