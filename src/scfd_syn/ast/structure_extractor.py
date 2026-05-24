"""Extract statement kind, parent type, role, tokens, and line-level structure."""

from __future__ import annotations

import logging

import tree_sitter

from scfd_syn.ast.parser import ParseResult
from scfd_syn.ast.span_mapper import (
    compute_depth_from_root,
    find_covering_statement,
    find_smallest_named_node_at_line,
    get_role_in_parent,
    node_to_info,
)
from scfd_syn.ast.schemas import LineStructureRecord, NodeInfo

logger = logging.getLogger("scfd_syn.ast")

_OPERATOR_TYPES = frozenset({
    ">", "<", ">=", "<=", "==", "!=", "&&", "||", "!",
    "+", "-", "*", "/", "%", "++", "--",
    "&", "|", "^", "~", "<<", ">>", ">>>",
    "=", "+=", "-=", "*=", "/=", "%=",
    "&=", "|=", "^=", "<<=", ">>=", ">>>=",
    "?", ":", "->", "::",
    "instanceof",
})

_LITERAL_TYPES = frozenset({
    "decimal_integer_literal", "hex_integer_literal", "octal_integer_literal",
    "binary_integer_literal", "decimal_floating_point_literal",
    "hex_floating_point_literal", "true", "false", "null_literal",
    "character_literal", "string_literal", "string_fragment",
})


def _collect_leaf_tokens_on_line(
    node: tree_sitter.Node,
    target_line: int,
    source: bytes,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Collect tokens, identifiers, operators, and literals on target_line."""
    tokens: list[str] = []
    identifiers: list[str] = []
    operators: list[str] = []
    literals: list[str] = []

    def _visit(n: tree_sitter.Node) -> None:
        n_start = n.start_point.row + 1
        n_end = n.end_point.row + 1
        if n_start > target_line or n_end < target_line:
            return
        if n.child_count == 0:
            text = source[n.start_byte:n.end_byte].decode("utf-8", errors="replace")
            if n_start == target_line:
                tokens.append(text)
                if n.type == "identifier":
                    identifiers.append(text)
                elif text in _OPERATOR_TYPES or n.type in _OPERATOR_TYPES:
                    operators.append(text)
                elif n.type in _LITERAL_TYPES:
                    literals.append(text)
        else:
            for child in n.children:
                _visit(child)

    _visit(node)
    return tokens, identifiers, operators, literals


def _find_function_raw_node(
    raw_root: tree_sitter.Node,
    target_line: int,
) -> tree_sitter.Node | None:
    """Find the innermost method/constructor raw node covering target_line."""
    _FUNC_TYPES = {"method_declaration", "constructor_declaration"}
    best: tree_sitter.Node | None = None
    best_size = float("inf")

    def _visit(node: tree_sitter.Node) -> None:
        nonlocal best, best_size
        ns = node.start_point.row + 1
        ne = node.end_point.row + 1
        if ns > target_line or ne < target_line:
            return
        if node.type in _FUNC_TYPES:
            sz = ne - ns
            if sz < best_size:
                best = node
                best_size = sz
        for c in node.children:
            _visit(c)

    _visit(raw_root)
    return best


def _collect_containing_node_types(
    stmt_node: tree_sitter.Node | None,
    target_line: int,
) -> list[str]:
    """Collect named node types within the statement that cover target_line.

    Starts from the statement node (not root) and walks down, so ancestor
    types like class_declaration don't leak into every line inside the class.
    """
    if stmt_node is None:
        return []
    types: list[str] = []

    def _visit(n: tree_sitter.Node) -> None:
        ns = n.start_point.row + 1
        ne = n.end_point.row + 1
        if ns > target_line or ne < target_line:
            return
        if n.is_named:
            types.append(n.type)
        for c in n.children:
            _visit(c)

    _visit(stmt_node)
    return types


_DECLARATION_TYPES = frozenset({
    "method_declaration", "constructor_declaration",
    "field_declaration", "static_initializer",
    "import_declaration", "package_declaration",
    "marker_annotation", "annotation",
    "class_declaration", "interface_declaration", "enum_declaration",
})


def _find_covering_declaration(
    raw_root: tree_sitter.Node,
    target_line: int,
) -> tree_sitter.Node | None:
    """Find the smallest declaration-level node covering target_line."""
    best: tree_sitter.Node | None = None
    best_size = float("inf")

    def _visit(node: tree_sitter.Node) -> None:
        nonlocal best, best_size
        ns = node.start_point.row + 1
        ne = node.end_point.row + 1
        if ns > target_line or ne < target_line:
            return
        if node.is_named and node.type in _DECLARATION_TYPES:
            sz = ne - ns
            if sz < best_size:
                best = node
                best_size = sz
        for c in node.children:
            _visit(c)

    _visit(raw_root)
    return best


def extract_line_structure(
    parse_result: ParseResult,
    target_line: int,
) -> dict:
    """Extract structural information for a single line.

    Returns a dict of fields suitable for populating LineStructureRecord
    (minus file_path, release, labels — those come from the caller).
    """
    result: dict = {
        "statement_kind": "",
        "parent_node_type": "",
        "role_in_parent": "",
        "covering_node": None,
        "depth": 0,
        "tokens": [],
        "identifiers": [],
        "operators": [],
        "literals": [],
        "containing_node_types": [],
    }

    if not parse_result.success or not parse_result.raw_root:
        return result

    raw_root = parse_result.raw_root
    source = parse_result.source

    covering = find_smallest_named_node_at_line(raw_root, target_line, source)
    result["covering_node"] = covering

    stmt_node, _ = find_covering_statement(raw_root, target_line, source)
    context_node = stmt_node
    if stmt_node:
        result["statement_kind"] = stmt_node.type
        if stmt_node.parent and stmt_node.parent.is_named:
            result["parent_node_type"] = stmt_node.parent.type
        result["role_in_parent"] = get_role_in_parent(stmt_node)

        func_node = _find_function_raw_node(raw_root, target_line)
        result["depth"] = compute_depth_from_root(stmt_node, func_node)
    else:
        decl_node = _find_covering_declaration(raw_root, target_line)
        if decl_node:
            context_node = decl_node
            if decl_node.parent and decl_node.parent.is_named:
                result["parent_node_type"] = decl_node.parent.type
            result["role_in_parent"] = get_role_in_parent(decl_node)

    result["containing_node_types"] = _collect_containing_node_types(
        context_node, target_line
    )

    tokens, ids, ops, lits = _collect_leaf_tokens_on_line(raw_root, target_line, source)
    result["tokens"] = tokens
    result["identifiers"] = ids
    result["operators"] = ops
    result["literals"] = lits

    return result
