"""AST parsing, function location, structure extraction, and caching."""

from scfd_syn.ast.api import (
    build_ast_cache_for_release,
    build_file_ast_summary,
    parse_java_file,
)
from scfd_syn.ast.function_locator import extract_all_functions, locate_enclosing_function
from scfd_syn.ast.structure_extractor import extract_line_structure
from scfd_syn.ast.schemas import (
    FileASTSummary,
    FunctionContext,
    FunctionSymbolTable,
    LineStructureRecord,
    NodeInfo,
    Span,
    SymbolEntry,
)

__all__ = [
    "parse_java_file",
    "build_file_ast_summary",
    "build_ast_cache_for_release",
    "extract_all_functions",
    "locate_enclosing_function",
    "extract_line_structure",
    "FileASTSummary",
    "FunctionContext",
    "FunctionSymbolTable",
    "LineStructureRecord",
    "NodeInfo",
    "Span",
    "SymbolEntry",
]
