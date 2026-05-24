"""High-level AST API: parse, locate, extract, cache."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from scfd_syn.ast.cache import ASTCache
from scfd_syn.ast.function_locator import extract_all_functions, locate_enclosing_function
from scfd_syn.ast.parser import parse_java_source, ParseResult
from scfd_syn.ast.schemas import (
    FileASTSummary,
    FunctionContext,
    LineStructureRecord,
)
from scfd_syn.ast.structure_extractor import extract_line_structure
from scfd_syn.ast.symbol_table import extract_all_symbol_tables
from scfd_syn.utils.hash import hash_string

logger = logging.getLogger("scfd_syn.ast")


def parse_java_file(source: str) -> ParseResult:
    """Parse Java source text and return a ParseResult."""
    return parse_java_source(source)


def build_file_ast_summary(
    source: str,
    file_path: str,
    release: str,
    lines_meta: list[dict] | None = None,
) -> FileASTSummary:
    """Build a complete AST summary for one file.

    *lines_meta* is an optional list of dicts with keys:
        original_line_number, filtered_line_number, source_text,
        is_comment, is_blank, line_label, file_label
    If provided, LineStructureRecords are generated for all code lines.
    """
    src_hash = hash_string(source)
    parse_result = parse_java_source(source)

    if not parse_result.success:
        return FileASTSummary(
            file_path=file_path,
            release=release,
            source_hash=src_hash,
            parse_success=False,
            parse_error=parse_result.error_message,
        )

    functions = extract_all_functions(parse_result, file_path)
    sym_tables = extract_all_symbol_tables(parse_result, file_path)

    line_structures: list[LineStructureRecord] = []
    if lines_meta:
        for lm in lines_meta:
            if lm.get("is_comment") or lm.get("is_blank"):
                continue
            orig_ln = lm["original_line_number"]
            struct = extract_line_structure(parse_result, orig_ln)
            func_ctx = locate_enclosing_function(parse_result, orig_ln, file_path)

            line_structures.append(LineStructureRecord(
                file_path=file_path,
                release=release,
                original_line_number=orig_ln,
                filtered_line_number=lm.get("filtered_line_number"),
                source_text=lm.get("source_text", ""),
                function_ctx=func_ctx,
                statement_kind=struct["statement_kind"],
                parent_node_type=struct["parent_node_type"],
                role_in_parent=struct["role_in_parent"],
                covering_node=struct["covering_node"],
                depth=struct["depth"],
                tokens=struct["tokens"],
                identifiers=struct["identifiers"],
                operators=struct["operators"],
                literals=struct["literals"],
                containing_node_types=struct.get("containing_node_types", []),
                is_comment=lm.get("is_comment", False),
                is_blank=lm.get("is_blank", False),
                line_label=lm.get("line_label", False),
                file_label=lm.get("file_label", False),
            ))

    return FileASTSummary(
        file_path=file_path,
        release=release,
        source_hash=src_hash,
        parse_success=True,
        parse_error=parse_result.error_message,
        functions=functions,
        line_structures=line_structures,
        symbol_tables=sym_tables,
    )


def build_ast_cache_for_release(
    normalized_dir: Path,
    release: str,
    cache_dir: Path,
    limit: int | None = None,
) -> dict[str, int]:
    """Process a normalized release and cache AST summaries.

    Returns stats dict with keys: total, cached, parsed, errors.
    """
    cache = ASTCache(cache_dir)
    files_path = normalized_dir / release / "files.jsonl"
    if not files_path.exists():
        raise FileNotFoundError(f"Normalized files not found: {files_path}")

    stats = {"total": 0, "cached": 0, "parsed": 0, "errors": 0}

    with open(files_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            rec = json.loads(line)
            stats["total"] += 1

            source_lines = rec.get("lines", [])
            source_text = "\n".join(ln["source_text"] for ln in source_lines)

            # Reconstruct full source from original source_text with original lines
            # We need the FULL source for parsing, including comments/blanks
            # Reconstruct from the line records preserving original line numbers
            full_source_lines: list[str] = [""] * rec.get("total_lines", 0)
            for ln in source_lines:
                idx = ln["original_line_number"] - 1
                if idx < len(full_source_lines):
                    full_source_lines[idx] = ln["source_text"]
            full_source = "\n".join(full_source_lines)

            src_hash = hash_string(full_source)

            if cache.has(src_hash):
                stats["cached"] += 1
                continue

            summary = build_file_ast_summary(
                source=full_source,
                file_path=rec["file_path"],
                release=release,
                lines_meta=[{
                    "original_line_number": ln["original_line_number"],
                    "filtered_line_number": ln["filtered_line_number"],
                    "source_text": ln["source_text"],
                    "is_comment": ln["is_comment"],
                    "is_blank": ln["is_blank"],
                    "line_label": ln["line_label"],
                    "file_label": rec.get("file_label", False),
                } for ln in source_lines],
            )

            if summary.parse_success:
                stats["parsed"] += 1
            else:
                stats["errors"] += 1

            cache.put(summary)

            if (i + 1) % 200 == 0:
                logger.info("  processed %d / ... files for %s", i + 1, release)

    logger.info(
        "AST cache for %s: %d total, %d cached, %d parsed, %d errors",
        release, stats["total"], stats["cached"], stats["parsed"], stats["errors"],
    )
    return stats
