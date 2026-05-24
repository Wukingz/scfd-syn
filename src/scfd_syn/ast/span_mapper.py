"""Map between AST node spans and line numbers."""

from __future__ import annotations

import tree_sitter

from scfd_syn.ast.parser import ParseResult, TSNode
from scfd_syn.ast.schemas import NodeInfo, Span


def node_to_span(node: tree_sitter.Node) -> Span:
    """Convert a raw tree-sitter node to a 1-based Span."""
    return Span(
        start_line=node.start_point.row + 1,
        end_line=node.end_point.row + 1,
        start_col=node.start_point.column,
        end_col=node.end_point.column,
    )


def node_to_info(node: tree_sitter.Node, source: bytes) -> NodeInfo:
    """Convert a raw tree-sitter node to a NodeInfo."""
    text = source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")
    return NodeInfo(
        node_type=node.type,
        span=node_to_span(node),
        is_named=node.is_named,
        text_preview=text[:120],
    )


def find_smallest_named_node_at_line(
    raw_root: tree_sitter.Node,
    target_line: int,
    source: bytes,
) -> NodeInfo | None:
    """Find the smallest named node whose span covers *target_line* (1-based).

    Among nodes that cover the target line, returns the one with the narrowest
    line span.  Prefers deeper (more specific) nodes.
    """
    best: tree_sitter.Node | None = None
    best_size = float("inf")

    def _visit(node: tree_sitter.Node) -> None:
        nonlocal best, best_size
        node_start = node.start_point.row + 1
        node_end = node.end_point.row + 1

        if node_start > target_line or node_end < target_line:
            return

        if node.is_named:
            size = node_end - node_start
            if size < best_size or (size == best_size and best is not None
                                     and _depth(node) > _depth(best)):
                best = node
                best_size = size

        for child in node.children:
            _visit(child)

    _visit(raw_root)
    return node_to_info(best, source) if best else None


def find_covering_statement(
    raw_root: tree_sitter.Node,
    target_line: int,
    source: bytes,
) -> tuple[tree_sitter.Node | None, str | None]:
    """Find the smallest statement-level node covering *target_line*.

    Returns (raw_node, field_name_in_parent).
    """
    _STATEMENT_TYPES = frozenset({
        "expression_statement", "local_variable_declaration", "return_statement",
        "if_statement", "for_statement", "enhanced_for_statement", "while_statement",
        "do_statement", "switch_expression", "switch_statement",
        "try_statement", "try_with_resources_statement",
        "throw_statement", "break_statement", "continue_statement",
        "assert_statement", "synchronized_statement",
        "block", "labeled_statement",
    })

    best: tree_sitter.Node | None = None
    best_size = float("inf")
    best_field: str | None = None

    def _visit(node: tree_sitter.Node, field_name: str | None) -> None:
        nonlocal best, best_size, best_field
        node_start = node.start_point.row + 1
        node_end = node.end_point.row + 1

        if node_start > target_line or node_end < target_line:
            return

        if node.is_named and node.type in _STATEMENT_TYPES:
            size = node_end - node_start
            if size < best_size:
                best = node
                best_size = size
                best_field = field_name

        for i, child in enumerate(node.children):
            fname = None
            try:
                fname = node.field_name_for_child(i)
            except Exception:
                pass
            _visit(child, fname)

    _visit(raw_root, None)
    return best, best_field


def get_role_in_parent(node: tree_sitter.Node) -> str:
    """Return the field name of *node* within its parent, or ''."""
    parent = node.parent
    if not parent:
        return ""
    for i, child in enumerate(parent.children):
        if child.id == node.id:
            try:
                fname = parent.field_name_for_child(i)
                return fname or ""
            except Exception:
                return ""
    return ""


def _depth(node: tree_sitter.Node) -> int:
    d = 0
    n = node
    while n.parent:
        d += 1
        n = n.parent
    return d


def compute_depth_from_root(node: tree_sitter.Node, func_root: tree_sitter.Node | None) -> int:
    """Compute depth of *node* relative to *func_root*."""
    if func_root is None:
        return _depth(node)
    d = 0
    n = node
    while n and n.id != func_root.id:
        d += 1
        n = n.parent
    return d
