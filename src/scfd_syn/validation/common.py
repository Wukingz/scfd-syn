"""Shared helpers for validation passes."""

from __future__ import annotations

import re

from scfd_syn.schemas.validation import ValidationPass, ValidationPassResult


JAVA_KEYWORDS = {
    "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char",
    "class", "const", "continue", "default", "do", "double", "else", "enum",
    "extends", "final", "finally", "float", "for", "goto", "if", "implements",
    "import", "instanceof", "int", "interface", "long", "native", "new", "package",
    "private", "protected", "public", "return", "short", "static", "strictfp",
    "super", "switch", "synchronized", "this", "throw", "throws", "transient",
    "try", "void", "volatile", "while", "true", "false", "null",
}

IDENT_RE = re.compile(r"\b[A-Za-z_$][A-Za-z0-9_$]*\b")


def pass_result(pass_name: ValidationPass, message: str = "", **details: object) -> ValidationPassResult:
    return ValidationPassResult(pass_name=pass_name, passed=True, message=message, details=details)


def fail_result(pass_name: ValidationPass, message: str, **details: object) -> ValidationPassResult:
    return ValidationPassResult(pass_name=pass_name, passed=False, message=message, details=details)


def identifiers(text: str) -> list[str]:
    return [tok for tok in IDENT_RE.findall(text) if tok not in JAVA_KEYWORDS]


def strip_literals(text: str) -> str:
    text = re.sub(r'"(?:\\.|[^"\\])*"', '""', text)
    text = re.sub(r"'(?:\\.|[^'\\])*'", "''", text)
    text = re.sub(r"\b\d+(?:\.\d+)?\b", "0", text)
    return text


def statement_kind_for_line(line: str) -> str:
    s = line.strip()
    if not s:
        return ""
    if s.startswith("if ") or s.startswith("if("):
        return "if_statement"
    if s.startswith("} else if ") or s.startswith("} else if("):
        return "if_statement"
    if s.startswith("else if ") or s.startswith("else if("):
        return "if_statement"
    if s.startswith("for ") or s.startswith("for("):
        return "for_statement"
    if s.startswith("while ") or s.startswith("while("):
        return "while_statement"
    if s.startswith("return"):
        return "return_statement"
    if s.startswith("throw"):
        return "throw_statement"
    if s.startswith("break"):
        return "break_statement"
    if s.startswith("continue"):
        return "continue_statement"
    if re.match(r"^(?:final\s+)?[A-Za-z_$][A-Za-z0-9_$<>\[\], ?]*\s+[A-Za-z_$][A-Za-z0-9_$]*\s*=", s):
        return "local_variable_declaration"
    if s.endswith(";"):
        return "expression_statement"
    return "block" if "{" in s or "}" in s else "expression_statement"


# Map from tree-sitter AST node type → set of compatible statement_kind_for_line results.
# When the AST covering statement is e.g. "block" but the source line starts with "if (",
# the text-based classifier returns "if_statement". These are compatible.
_COMPATIBLE_KINDS: dict[str, set[str]] = {
    "block": {"if_statement", "for_statement", "while_statement", "block",
              "expression_statement", "local_variable_declaration",
              "return_statement", "throw_statement", "break_statement",
              "continue_statement"},
    "if_statement": {"if_statement", "block"},
    "for_statement": {"for_statement", "local_variable_declaration", "block"},
    "while_statement": {"while_statement", "block"},
    "enhanced_for_statement": {"for_statement", "block"},
    "switch_expression": {"block"},
}


def statement_kinds_compatible(template_kind: str, edited_kind: str) -> bool:
    """Check whether the template's AST-derived kind and the text-derived edited kind are compatible."""
    if template_kind == edited_kind:
        return True
    allowed = _COMPATIBLE_KINDS.get(template_kind)
    if allowed and edited_kind in allowed:
        return True
    # Reverse check: edited_kind from text might be broader
    allowed_rev = _COMPATIBLE_KINDS.get(edited_kind)
    if allowed_rev and template_kind in allowed_rev:
        return True
    return False


def has_balanced_delimiters(text: str) -> bool:
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack: list[str] = []
    for ch in text:
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in pairs.values():
            if not stack or stack.pop() != ch:
                return False
    return not stack
