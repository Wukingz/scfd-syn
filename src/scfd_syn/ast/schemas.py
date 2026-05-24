"""AST-layer schemas for function context, line structure, and symbol info."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Span(BaseModel):
    """A byte/line range within source text."""
    start_line: int = Field(ge=1, description="1-based start line (inclusive)")
    end_line: int = Field(ge=1, description="1-based end line (inclusive)")
    start_col: int = Field(ge=0, description="0-based start column")
    end_col: int = Field(ge=0, description="0-based end column")


class FunctionContext(BaseModel):
    """Enclosing function / method / constructor context for a source line."""
    function_id: str = Field(description="Stable ID: file_path::function_name::start_line")
    function_name: str
    kind: str = Field(description="method_declaration | constructor_declaration | lambda_expression")
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    function_source: str = Field(description="Full source text of the function")
    signature_span: Span = Field(description="Span of the signature (up to opening brace)")
    body_span: Span = Field(description="Span of the function body block")
    class_name: str = Field(default="", description="Enclosing class/interface name")
    modifiers: list[str] = Field(default_factory=list, description="e.g. ['public', 'static']")
    return_type: str = Field(default="", description="Return type string, empty for constructors")
    parameter_count: int = Field(default=0, ge=0)


class NodeInfo(BaseModel):
    """Lightweight description of an AST node covering a specific line."""
    node_type: str = Field(description="tree-sitter node type, e.g. if_statement")
    span: Span
    is_named: bool = Field(default=True)
    text_preview: str = Field(default="", description="First 120 chars of node text")


class LineStructureRecord(BaseModel):
    """Structural attachment of a single source line — the key output of Stage 3.

    This is the record that catalog matchers and candidate selectors consume.
    """
    file_path: str
    release: str
    original_line_number: int = Field(ge=1)
    filtered_line_number: int | None = None
    source_text: str = Field(default="")

    function_ctx: FunctionContext | None = Field(
        default=None, description="Enclosing function; None for class-level lines"
    )
    statement_kind: str = Field(
        default="", description="Statement type of the smallest statement covering this line"
    )
    parent_node_type: str = Field(
        default="", description="Parent of the covering statement"
    )
    role_in_parent: str = Field(
        default="", description="Named field of this node within its parent, e.g. 'condition', 'consequence'"
    )
    covering_node: NodeInfo | None = Field(
        default=None, description="Smallest meaningful named node covering this line"
    )
    depth: int = Field(default=0, ge=0, description="AST depth from function root")
    tokens: list[str] = Field(default_factory=list, description="Leaf tokens on this line")
    identifiers: list[str] = Field(default_factory=list, description="Identifier tokens")
    operators: list[str] = Field(default_factory=list, description="Operator tokens")
    literals: list[str] = Field(default_factory=list, description="Literal tokens")
    containing_node_types: list[str] = Field(
        default_factory=list,
        description="All named AST node types covering this line, outermost to innermost",
    )

    is_comment: bool = Field(default=False)
    is_blank: bool = Field(default=False)
    line_label: bool = Field(default=False)
    file_label: bool = Field(default=False)


class SymbolEntry(BaseModel):
    """One symbol visible in a function scope."""
    name: str
    symbol_type: str = Field(default="", description="Type annotation if available")
    kind: str = Field(description="parameter | local_variable | field | method | return_type")


class FunctionSymbolTable(BaseModel):
    """Approximate symbol table for a single function scope."""
    function_id: str
    parameters: list[SymbolEntry] = Field(default_factory=list)
    local_variables: list[SymbolEntry] = Field(default_factory=list)
    fields: list[SymbolEntry] = Field(default_factory=list)
    methods: list[SymbolEntry] = Field(default_factory=list)
    return_type: str = Field(default="")


class FileASTSummary(BaseModel):
    """Cached AST summary for an entire file."""
    file_path: str
    release: str
    source_hash: str = Field(description="SHA-256 of the source text for cache invalidation")
    parse_success: bool = Field(default=True)
    parse_error: str = Field(default="")
    functions: list[FunctionContext] = Field(default_factory=list)
    line_structures: list[LineStructureRecord] = Field(default_factory=list)
    symbol_tables: list[FunctionSymbolTable] = Field(default_factory=list)
