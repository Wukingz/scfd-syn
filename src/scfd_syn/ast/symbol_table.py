"""Approximate symbol table extraction for function scopes."""

from __future__ import annotations

import logging

import tree_sitter

from scfd_syn.ast.parser import ParseResult
from scfd_syn.ast.schemas import FunctionSymbolTable, SymbolEntry

logger = logging.getLogger("scfd_syn.ast")


def _type_text(node: tree_sitter.Node | None, source: bytes) -> str:
    if node is None:
        return ""
    return source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _extract_parameters(func_node: tree_sitter.Node, source: bytes) -> list[SymbolEntry]:
    params_node = func_node.child_by_field_name("parameters")
    if not params_node:
        return []
    entries: list[SymbolEntry] = []
    for child in params_node.named_children:
        if child.type in ("formal_parameter", "spread_parameter"):
            type_node = child.child_by_field_name("type")
            name_node = child.child_by_field_name("name")
            entries.append(SymbolEntry(
                name=_type_text(name_node, source),
                symbol_type=_type_text(type_node, source),
                kind="parameter",
            ))
    return entries


def _extract_local_variables(body_node: tree_sitter.Node, source: bytes) -> list[SymbolEntry]:
    entries: list[SymbolEntry] = []

    def _visit(node: tree_sitter.Node) -> None:
        if node.type == "local_variable_declaration":
            type_node = node.child_by_field_name("type")
            type_str = _type_text(type_node, source)
            for child in node.named_children:
                if child.type == "variable_declarator":
                    name_node = child.child_by_field_name("name")
                    entries.append(SymbolEntry(
                        name=_type_text(name_node, source),
                        symbol_type=type_str,
                        kind="local_variable",
                    ))
        # Don't recurse into nested classes/lambdas
        if node.type not in ("class_declaration", "lambda_expression", "anonymous_class_body"):
            for child in node.children:
                _visit(child)

    _visit(body_node)
    return entries


def _extract_class_members(func_node: tree_sitter.Node, source: bytes) -> tuple[list[SymbolEntry], list[SymbolEntry]]:
    """Extract visible fields and methods from the enclosing class."""
    fields: list[SymbolEntry] = []
    methods: list[SymbolEntry] = []

    class_node = func_node.parent
    while class_node and class_node.type not in ("class_body", "interface_body", "enum_body"):
        class_node = class_node.parent

    if not class_node:
        return fields, methods

    for child in class_node.named_children:
        if child.type == "field_declaration":
            type_node = child.child_by_field_name("type")
            type_str = _type_text(type_node, source)
            for decl in child.named_children:
                if decl.type == "variable_declarator":
                    name_node = decl.child_by_field_name("name")
                    fields.append(SymbolEntry(
                        name=_type_text(name_node, source),
                        symbol_type=type_str,
                        kind="field",
                    ))
        elif child.type == "method_declaration":
            name_node = child.child_by_field_name("name")
            ret_type = _type_text(child.child_by_field_name("type"), source)
            methods.append(SymbolEntry(
                name=_type_text(name_node, source),
                symbol_type=ret_type,
                kind="method",
            ))

    return fields, methods


def build_function_symbol_table(
    func_node: tree_sitter.Node,
    source: bytes,
    function_id: str,
) -> FunctionSymbolTable:
    """Build an approximate symbol table for a single function."""
    params = _extract_parameters(func_node, source)

    body_node = func_node.child_by_field_name("body")
    locals_ = _extract_local_variables(body_node, source) if body_node else []

    fields, methods = _extract_class_members(func_node, source)

    ret_type = _type_text(func_node.child_by_field_name("type"), source)

    return FunctionSymbolTable(
        function_id=function_id,
        parameters=params,
        local_variables=locals_,
        fields=fields,
        methods=methods,
        return_type=ret_type,
    )


def extract_all_symbol_tables(
    parse_result: ParseResult,
    file_path: str,
) -> list[FunctionSymbolTable]:
    """Extract symbol tables for all functions in a parsed file."""
    if not parse_result.success or not parse_result.raw_root:
        return []

    source = parse_result.source
    tables: list[FunctionSymbolTable] = []
    _FUNC_TYPES = {"method_declaration", "constructor_declaration"}

    def _visit(node: tree_sitter.Node) -> None:
        if node.type in _FUNC_TYPES:
            name_node = node.child_by_field_name("name")
            func_name = _type_text(name_node, source)
            start_line = node.start_point.row + 1
            fid = f"{file_path}::{func_name}::{start_line}"
            tables.append(build_function_symbol_table(node, source, fid))
        for child in node.children:
            _visit(child)

    _visit(parse_result.raw_root)
    return tables
