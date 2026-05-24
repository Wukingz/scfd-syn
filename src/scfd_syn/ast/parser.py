"""Tree-sitter based Java parser with a stable abstraction layer."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterator

import tree_sitter
import tree_sitter_java

logger = logging.getLogger("scfd_syn.ast")

_LANGUAGE = tree_sitter.Language(tree_sitter_java.language())


@dataclass(frozen=True)
class TSNode:
    """Thin stable wrapper around a tree-sitter node.

    Hides the raw C-backed object so callers never depend on tree-sitter
    internals.  All row/col values are converted to 1-based lines.
    """
    type: str
    start_line: int          # 1-based
    end_line: int            # 1-based inclusive
    start_col: int           # 0-based
    end_col: int             # 0-based
    start_byte: int
    end_byte: int
    is_named: bool
    field_name: str | None   # field name within parent, if any
    text: str
    child_count: int

    @staticmethod
    def from_raw(node: tree_sitter.Node, source: bytes, field_name: str | None = None) -> TSNode:
        return TSNode(
            type=node.type,
            start_line=node.start_point.row + 1,
            end_line=node.end_point.row + 1,
            start_col=node.start_point.column,
            end_col=node.end_point.column,
            start_byte=node.start_byte,
            end_byte=node.end_byte,
            is_named=node.is_named,
            field_name=field_name,
            text=source[node.start_byte:node.end_byte].decode("utf-8", errors="replace"),
            child_count=node.child_count,
        )


@dataclass
class ParseResult:
    """Result of parsing a Java source string."""
    success: bool
    root: TSNode | None
    _raw_tree: tree_sitter.Tree | None
    source: bytes
    error_message: str = ""
    has_errors: bool = False

    @property
    def raw_root(self) -> tree_sitter.Node | None:
        return self._raw_tree.root_node if self._raw_tree else None


def parse_java_source(source: str) -> ParseResult:
    """Parse a Java source string and return a ParseResult."""
    source_bytes = source.encode("utf-8")
    parser = tree_sitter.Parser(_LANGUAGE)

    try:
        tree = parser.parse(source_bytes)
    except Exception as e:
        logger.warning("tree-sitter parse failed: %s", e)
        return ParseResult(
            success=False, root=None, _raw_tree=None,
            source=source_bytes, error_message=str(e),
        )

    root = tree.root_node
    has_errors = root.has_error if hasattr(root, "has_error") else False

    wrapped_root = TSNode.from_raw(root, source_bytes)
    error_msg = ""
    if has_errors:
        error_msg = "partial parse: tree contains ERROR nodes"
        logger.debug("Partial parse for source of length %d", len(source_bytes))

    return ParseResult(
        success=True,
        root=wrapped_root,
        _raw_tree=tree,
        source=source_bytes,
        error_message=error_msg,
        has_errors=has_errors,
    )


def iter_named_children(node: tree_sitter.Node, source: bytes) -> Iterator[tuple[str | None, TSNode]]:
    """Yield (field_name, TSNode) for each named child."""
    for i in range(node.named_child_count):
        child = node.named_children[i]
        fname = node.field_name_for_child(i) if hasattr(node, "field_name_for_child") else None
        # field_name_for_child uses the raw child index, not named_child index
        # so we need to find the actual index
        yield _field_name_of(node, child), TSNode.from_raw(child, source)


def _field_name_of(parent: tree_sitter.Node, child: tree_sitter.Node) -> str | None:
    """Find the field name for child within parent."""
    for i in range(parent.child_count):
        if parent.children[i].id == child.id:
            try:
                return parent.field_name_for_child(i)
            except Exception:
                return None
    return None


def walk_tree(raw_root: tree_sitter.Node, source: bytes) -> Iterator[TSNode]:
    """Depth-first walk yielding TSNode wrappers for all named nodes."""
    stack = [raw_root]
    while stack:
        node = stack.pop()
        if node.is_named:
            yield TSNode.from_raw(node, source)
        for child in reversed(node.children):
            stack.append(child)
