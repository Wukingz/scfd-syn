"""Locate enclosing functions/methods/constructors for source lines."""

from __future__ import annotations

import logging

import tree_sitter

from scfd_syn.ast.parser import ParseResult, _field_name_of
from scfd_syn.ast.schemas import FunctionContext, Span

logger = logging.getLogger("scfd_syn.ast")

_FUNCTION_TYPES = frozenset({
    "method_declaration",
    "constructor_declaration",
})


def _extract_modifiers(node: tree_sitter.Node, source: bytes) -> list[str]:
    mods: list[str] = []
    for child in node.children:
        if child.type == "modifiers":
            for m in child.children:
                text = source[m.start_byte:m.end_byte].decode("utf-8", errors="replace").strip()
                if text:
                    mods.append(text)
    return mods


def _extract_return_type(node: tree_sitter.Node, source: bytes) -> str:
    type_node = node.child_by_field_name("type")
    if type_node:
        return source[type_node.start_byte:type_node.end_byte].decode("utf-8", errors="replace")
    return ""


def _extract_class_name(node: tree_sitter.Node, source: bytes) -> str:
    parent = node.parent
    while parent:
        if parent.type in ("class_declaration", "interface_declaration", "enum_declaration"):
            name_node = parent.child_by_field_name("name")
            if name_node:
                return source[name_node.start_byte:name_node.end_byte].decode("utf-8", errors="replace")
        parent = parent.parent
    return ""


def _count_parameters(node: tree_sitter.Node) -> int:
    params = node.child_by_field_name("parameters")
    if not params:
        return 0
    return sum(1 for c in params.named_children if c.type == "formal_parameter"
               or c.type == "spread_parameter")


def _build_function_context(
    node: tree_sitter.Node,
    source: bytes,
    file_path: str,
) -> FunctionContext:
    name_node = node.child_by_field_name("name")
    func_name = source[name_node.start_byte:name_node.end_byte].decode("utf-8", errors="replace") if name_node else "<anonymous>"

    body_node = node.child_by_field_name("body")

    start_line = node.start_point.row + 1
    end_line = node.end_point.row + 1

    if body_node:
        sig_span = Span(
            start_line=start_line,
            end_line=body_node.start_point.row + 1,
            start_col=node.start_point.column,
            end_col=body_node.start_point.column,
        )
        body_span = Span(
            start_line=body_node.start_point.row + 1,
            end_line=body_node.end_point.row + 1,
            start_col=body_node.start_point.column,
            end_col=body_node.end_point.column,
        )
    else:
        sig_span = Span(start_line=start_line, end_line=end_line, start_col=0, end_col=0)
        body_span = Span(start_line=start_line, end_line=end_line, start_col=0, end_col=0)

    func_source = source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")
    function_id = f"{file_path}::{func_name}::{start_line}"

    return FunctionContext(
        function_id=function_id,
        function_name=func_name,
        kind=node.type,
        start_line=start_line,
        end_line=end_line,
        function_source=func_source,
        signature_span=sig_span,
        body_span=body_span,
        class_name=_extract_class_name(node, source),
        modifiers=_extract_modifiers(node, source),
        return_type=_extract_return_type(node, source),
        parameter_count=_count_parameters(node),
    )


def extract_all_functions(parse_result: ParseResult, file_path: str) -> list[FunctionContext]:
    """Extract all function/method/constructor contexts from a parsed file."""
    if not parse_result.success or not parse_result.raw_root:
        return []

    source = parse_result.source
    functions: list[FunctionContext] = []

    def _visit(node: tree_sitter.Node) -> None:
        if node.type in _FUNCTION_TYPES:
            functions.append(_build_function_context(node, source, file_path))
        for child in node.children:
            _visit(child)

    _visit(parse_result.raw_root)
    return functions


def locate_enclosing_function(
    parse_result: ParseResult,
    target_line: int,
    file_path: str,
) -> FunctionContext | None:
    """Find the innermost function/method/constructor enclosing *target_line* (1-based)."""
    functions = extract_all_functions(parse_result, file_path)
    best: FunctionContext | None = None
    best_size = float("inf")

    for fc in functions:
        if fc.start_line <= target_line <= fc.end_line:
            size = fc.end_line - fc.start_line
            if size < best_size:
                best = fc
                best_size = size

    return best
