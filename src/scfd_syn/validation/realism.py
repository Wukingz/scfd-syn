"""Realism scoring for generated defect samples.

Assigns a 1-5 realism_score based on rule-based heuristics that distinguish
realistic programmer mistakes from mechanical mutations or LLM artifacts.

Score semantics:
    5  project-realistic defect (context-aware, plausible developer mistake)
    4  realistic defect (good edit mechanism, uses existing symbols well)
    3  valid but mechanical (structurally correct but mutation-flavored)
    2  LLM-like or suspicious (degenerate, absurd, or clearly non-human)
    1  invalid / unusable (should have been caught earlier, safety net)
"""

from __future__ import annotations

import re
from typing import Any

from scfd_syn.schemas.generation import GeneratedSample
from scfd_syn.schemas.template import StructuralTemplate
from scfd_syn.schemas.validation import ValidationPass
from scfd_syn.safe_call import call_receiver_changed, no_arg_call_mutated
from scfd_syn.validation.common import identifiers, pass_result


# ---------------------------------------------------------------------------
# Penalty / bonus flags and their score impacts
# ---------------------------------------------------------------------------

# Penalties (negative): push score down
_PENALTY_SEVERE: dict[str, str] = {
    "null_receiver": "null used as receiver object (null.xxx())",
    "degenerate_replacement": "replaced with literal 0/null/true/false/empty in non-trivial context",
    "tautological_predicate": "appended && true / || true / && false / || false",
    "duplicate_branch_condition": "edit creates duplicate if/else condition from context",
    "absurd_type_mismatch": "obvious type mismatch (e.g. timestamp replaced with 0L)",
    "invented_receiver_hard": "receiver object completely unknown (not in any context source)",
}

_PENALTY_MODERATE: dict[str, str] = {
    "random_variable_swap": "variable substitution with no semantic relationship",
    "context_free_literal": "literal changed to another literal with no domain reason",
    "method_name_changed": "method name changed to a different method (even if API is valid)",
    "receiver_changed": "method receiver changed instead of preserving the call target",
    "new_api_in_after": "after introduces a new API call not in original line (whitelisted but not realistic)",
    "no_arg_call_mutation": "no-argument call was rewritten instead of returning cannot_generate",
    "invented_receiver_soft": "receiver is an uppercase class name not in function source (might be valid static call)",
}

# Bonuses (positive): push score up
_BONUS_REALISTIC: dict[str, str] = {
    "boundary_off_by_one": "boundary condition change (< vs <= vs == etc.)",
    "null_check_flip": "null/non-null check inversion",
    "flag_confusion": "boolean flag or config option confusion",
    "adjacent_variable_swap": "swapped with variable from same scope/type family",
    "argument_order_swap": "argument order or parameter confusion",
    "wrong_collection_check": "collection/size/empty check confusion",
    "wrong_return_variable": "returned adjacent variable instead of correct one",
    "missing_control_flow": "missing break/continue deletion",
}


def score_realism(
    sample: GeneratedSample,
    template: StructuralTemplate,
) -> tuple[int, list[str]]:
    """Return (realism_score, flags) for a generated sample.

    This is a non-blocking pass: it always 'passes' validation but attaches
    a score and flags to the sample for downstream filtering in finalize.
    """
    flags: list[str] = []
    changed_text = "\n".join(sample.changed_lines) if sample.changed_lines else ""
    original_line = template.target_line or ""
    edited_line = sample.edited_line or changed_text
    function_source = template.function_source or ""
    context_window = _context_to_text(template.context_window)
    visible = set(template.visible_symbols or [])
    pattern = template.statement_pattern or ""

    if not edited_line.strip() or not original_line.strip():
        flags.append("no_edit_content")
        return 1, flags

    # --- Severe penalties (score capped at 2) ---
    if _has_null_receiver(edited_line):
        flags.append("null_receiver")
    if _has_tautological_append(edited_line, original_line):
        flags.append("tautological_predicate")
    if _has_duplicate_branch(edited_line, original_line, function_source, context_window):
        flags.append("duplicate_branch_condition")
    if _has_absurd_type_mismatch(edited_line, original_line):
        flags.append("absurd_type_mismatch")
    if _has_degenerate_replacement(edited_line, original_line, pattern):
        flags.append("degenerate_replacement")
    receiver_severity = _check_invented_receiver(edited_line, original_line, visible, function_source, context_window)
    if receiver_severity == "severe":
        flags.append("invented_receiver_hard")
    elif receiver_severity == "moderate":
        flags.append("invented_receiver_soft")

    severe_count = sum(1 for f in flags if f in _PENALTY_SEVERE)

    # --- Moderate penalties (push toward 3) ---
    if _is_random_variable_swap(edited_line, original_line, function_source, visible):
        flags.append("random_variable_swap")
    if _is_context_free_literal_change(edited_line, original_line, pattern):
        flags.append("context_free_literal")
    method_change = _check_method_name_change(edited_line, original_line, function_source)
    if method_change == "changed":
        flags.append("method_name_changed")
    elif method_change == "new_api":
        flags.append("new_api_in_after")
    if call_receiver_changed(original_line, edited_line):
        flags.append("receiver_changed")
    if no_arg_call_mutated(original_line, edited_line):
        flags.append("no_arg_call_mutation")

    moderate_count = sum(1 for f in flags if f in _PENALTY_MODERATE)

    # --- Realistic bonuses (push toward 4-5) ---
    if _is_boundary_change(edited_line, original_line, pattern):
        flags.append("boundary_off_by_one")
    if _is_null_check_flip(edited_line, original_line):
        flags.append("null_check_flip")
    if _is_flag_confusion(edited_line, original_line, visible):
        flags.append("flag_confusion")
    if _is_adjacent_variable_swap(edited_line, original_line, function_source, visible):
        flags.append("adjacent_variable_swap")
    if _is_argument_order_swap(edited_line, original_line):
        flags.append("argument_order_swap")
    if _is_wrong_collection_check(edited_line, original_line):
        flags.append("wrong_collection_check")
    if _is_wrong_return_variable(edited_line, original_line, pattern, visible):
        flags.append("wrong_return_variable")
    if _is_missing_control_flow(sample, pattern):
        flags.append("missing_control_flow")

    bonus_count = sum(1 for f in flags if f in _BONUS_REALISTIC)

    # --- Compute score ---
    if severe_count >= 1:
        score = 2  # capped
        if severe_count >= 2:
            score = 1
    elif moderate_count >= 2:
        score = 3
    elif moderate_count == 1 and bonus_count == 0:
        score = 3
    elif bonus_count >= 1:
        score = 4
        if bonus_count >= 2:
            score = 5
        elif _uses_only_context_symbols(edited_line, original_line, visible, function_source):
            score = 5
    else:
        # Default: no strong signal either way
        if _uses_only_context_symbols(edited_line, original_line, visible, function_source):
            score = 4
        else:
            score = 3

    return score, flags


def validate_realism(
    sample: GeneratedSample,
    template: StructuralTemplate,
):
    """Non-blocking realism pass. Always passes but attaches score + flags."""
    score, flags = score_realism(sample, template)
    return pass_result(
        ValidationPass.REALISM,
        f"realism_score={score}",
        realism_score=score,
        realism_flags=flags,
    )


# ===========================================================================
# Severe penalty detectors
# ===========================================================================

def _context_to_text(context_window: Any) -> str:
    """Normalize template context into text for regex-based realism checks."""
    if context_window is None:
        return ""
    if isinstance(context_window, str):
        return context_window
    if isinstance(context_window, list):
        return "\n".join(str(item) for item in context_window)
    return str(context_window)

def _has_null_receiver(edited_line: str) -> bool:
    """Detect null.xxx() pattern — no real programmer writes this."""
    return bool(re.search(r'\bnull\s*\.\s*[A-Za-z_]', edited_line))


def _has_tautological_append(edited_line: str, original_line: str) -> bool:
    """Detect appended && true / || true / || false / && false."""
    edited_clean = edited_line.replace(" ", "")
    original_clean = original_line.replace(" ", "")
    for tok in ("&&true", "||true", "||false", "&&false"):
        if tok in edited_clean and tok not in original_clean:
            return True
    return False


def _has_duplicate_branch(edited_line: str, original_line: str,
                          function_source: str, context_window: str) -> bool:
    """Check if edited condition duplicates an existing if/else branch."""
    # Extract the condition from the edited line
    cond_match = re.search(r'if\s*\((.+)\)', edited_line)
    if not cond_match:
        return False
    edited_cond = cond_match.group(1).strip()
    if not edited_cond:
        return False

    # Check original line isn't the same condition (that would be no-op, caught elsewhere)
    orig_match = re.search(r'if\s*\((.+)\)', original_line)
    if orig_match and orig_match.group(1).strip() == edited_cond:
        return False

    # Search context for the same condition in other if/else-if branches
    search_text = function_source or context_window
    for match in re.finditer(r'(?:if|else\s+if)\s*\((.+?)\)', search_text):
        existing_cond = match.group(1).strip()
        if existing_cond == edited_cond:
            # Make sure this isn't the original target line itself
            if match.group(0) not in original_line:
                return True
    return False


def _has_absurd_type_mismatch(edited_line: str, original_line: str) -> bool:
    """Detect obvious absurd replacements like System.currentTimeMillis() -> 0L."""
    # Timestamp replaced with 0
    if re.search(r'currentTimeMillis|nanoTime|System\.currentTime', original_line):
        if re.search(r'[\s=,(]0[lL]?\s*[;),]', edited_line):
            return True
    # Object constructor replaced with null
    if 'new ' in original_line and re.search(r'=\s*null\s*;', edited_line):
        return True
    return False


def _has_degenerate_replacement(edited_line: str, original_line: str, pattern: str) -> bool:
    """Detect replacement with trivial values in non-trivial contexts."""
    if pattern in ("assign_null", "assign_boolean_literal", "assign_numeric_literal"):
        return False  # These patterns legitimately use such values
    # Check if the edit just replaced RHS with null/0/true/false/""
    edited_stripped = edited_line.replace(" ", "")
    for degenerate in ("=null;", "=0;", "=true;", "=false;", '="";', "=0L;"):
        if degenerate in edited_stripped:
            original_stripped = original_line.replace(" ", "")
            if degenerate not in original_stripped:
                return True
    return False


_ALWAYS_ALLOWED_RECEIVERS = frozenset({
    "this", "super", "self", "class",
    # Common Java static class receivers
    "System", "Math", "Arrays", "Collections", "Objects", "String",
    "Integer", "Long", "Double", "Float", "Boolean", "Byte", "Short",
    "Character", "Class", "Thread", "Runtime", "Optional",
})


def _check_invented_receiver(edited_line: str, original_line: str,
                              visible: set[str], function_source: str,
                              context_window: str) -> str | None:
    """Tiered check for invented receiver objects.

    Returns:
        None      - no invented receiver (allowed)
        "moderate" - uppercase class name not in function source (might be valid static call)
        "severe"  - completely unknown lowercase receiver not in any context
    """
    # Extract receiver.method() patterns
    edited_receivers = set(re.findall(
        r'(\b[A-Za-z_$][A-Za-z0-9_$]*)\s*\.\s*[A-Za-z_$]+\s*\(', edited_line))
    original_receivers = set(re.findall(
        r'(\b[A-Za-z_$][A-Za-z0-9_$]*)\s*\.\s*[A-Za-z_$]+\s*\(', original_line))
    new_receivers = edited_receivers - original_receivers
    if not new_receivers:
        return None

    # Build full context: visible_symbols + function source ids + context window ids
    context_ids = visible | set(identifiers(function_source))
    wide_context_ids = context_ids | set(identifiers(context_window))

    # Also extract all receivers already used in function_source (chain intermediates)
    existing_receivers = set(re.findall(
        r'(\b[A-Za-z_$][A-Za-z0-9_$]*)\s*\.\s*[A-Za-z_$]', function_source))

    worst_severity: str | None = None

    for recv in new_receivers:
        # Always allowed: this, super, common JDK classes
        if recv in _ALWAYS_ALLOWED_RECEIVERS:
            continue

        # Already used as a receiver in the function source -> allowed (chain intermediate)
        if recv in existing_receivers:
            continue

        # In visible_symbols or function source identifiers -> allowed
        if recv in context_ids:
            continue

        # Uppercase: likely a class name. Check if it appears in wider context.
        if recv[0].isupper():
            if recv in wide_context_ids:
                continue  # Appears in context window -> allowed
            # Unknown uppercase class name -> moderate (might be valid static import)
            if worst_severity is None:
                worst_severity = "moderate"
            continue

        # Lowercase, not in any context -> severe (truly invented)
        if recv not in wide_context_ids:
            return "severe"  # Early exit, this is the worst case

    return worst_severity


# ===========================================================================
# Moderate penalty detectors
# ===========================================================================

def _is_random_variable_swap(edited_line: str, original_line: str,
                             function_source: str, visible: set[str]) -> bool:
    """Detect variable swap where the replacement has no semantic relationship."""
    edited_ids = set(identifiers(edited_line))
    original_ids = set(identifiers(original_line))
    new_ids = edited_ids - original_ids
    removed_ids = original_ids - edited_ids

    if len(new_ids) != 1 or len(removed_ids) != 1:
        return False

    new_var = next(iter(new_ids))
    old_var = next(iter(removed_ids))

    # Check if new_var appears near old_var in function source (semantic proximity)
    if not function_source:
        return False

    # If both appear within 3 lines of each other, likely related
    lines = function_source.splitlines()
    old_lines = [i for i, line in enumerate(lines) if old_var in line]
    new_lines = [i for i, line in enumerate(lines) if new_var in line]

    if not old_lines or not new_lines:
        return True  # new_var not even in function → random

    min_dist = min(abs(ol - nl) for ol in old_lines for nl in new_lines)
    if min_dist > 10:
        return True  # Far apart → likely random substitution

    return False


def _is_context_free_literal_change(edited_line: str, original_line: str, pattern: str) -> bool:
    """Detect literal-to-literal changes with no domain context."""
    if pattern in ("assign_numeric_literal", "assign_string_literal", "assign_boolean_literal"):
        return False  # These patterns are about literal changes

    # Find numeric literals that changed
    orig_nums = set(re.findall(r'\b(\d+(?:\.\d+)?[lLfFdD]?)\b', original_line))
    edit_nums = set(re.findall(r'\b(\d+(?:\.\d+)?[lLfFdD]?)\b', edited_line))
    new_nums = edit_nums - orig_nums
    removed_nums = orig_nums - edit_nums

    if len(new_nums) == 1 and len(removed_nums) == 1:
        # Single literal swap — check if it's a boundary change (that's good)
        new_val = _parse_num(next(iter(new_nums)))
        old_val = _parse_num(next(iter(removed_nums)))
        if new_val is not None and old_val is not None:
            if abs(new_val - old_val) <= 1:
                return False  # Off-by-one is realistic
        return True  # Random literal change

    return False


# Semantic-domain method groups: methods within a group are plausible confusions
_SEMANTIC_METHOD_GROUPS: list[frozenset[str]] = [
    frozenset({"isEmpty", "size", "length", "count", "contains", "containsKey", "containsValue"}),
    frozenset({"hasNext", "hasPrevious", "next", "previous"}),
    frozenset({"get", "getOrDefault", "put", "putIfAbsent", "remove"}),
    frozenset({"equals", "compareTo", "compareToIgnoreCase", "equalsIgnoreCase"}),
    frozenset({"toLowerCase", "toUpperCase", "trim", "strip"}),
    frozenset({"indexOf", "lastIndexOf", "charAt", "substring"}),
    frozenset({"startsWith", "endsWith", "matches", "contains"}),
    frozenset({"isEnabled", "isActive", "isRunning", "isStarted", "isOpen", "isClosed", "isReady", "isValid"}),
    frozenset({"debug", "info", "warn", "error", "trace"}),
    frozenset({"getKey", "getValue", "getType", "getName", "getId"}),
    frozenset({"add", "addAll", "remove", "removeAll", "clear"}),
    frozenset({"read", "write", "flush", "close"}),
    frozenset({"start", "stop", "init", "destroy", "run", "execute"}),
    frozenset({"keySet", "values", "entrySet"}),
]


def _are_same_semantic_group(method_a: str, method_b: str) -> bool:
    """Check if two methods belong to the same semantic domain."""
    for group in _SEMANTIC_METHOD_GROUPS:
        if method_a in group and method_b in group:
            return True
    return False


def _check_method_name_change(edited_line: str, original_line: str,
                               function_source: str) -> str | None:
    """Check if the edit changed a method name or introduced a new API call.

    Returns:
        None        - method name unchanged or same-semantic-group swap (realistic)
        "changed"   - method name changed to unrelated method
        "new_api"   - after has new .method() call not present in original line
    """
    # Extract .method( patterns
    orig_methods = re.findall(r'\.\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*\(', original_line)
    edit_methods = re.findall(r'\.\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*\(', edited_line)

    orig_set = set(orig_methods)
    edit_set = set(edit_methods)

    new_methods = edit_set - orig_set
    removed_methods = orig_set - edit_set

    if not new_methods:
        return None  # No new methods introduced

    # Case 1: method name was swapped (one removed, one added)
    if len(new_methods) == 1 and len(removed_methods) == 1:
        new_m = next(iter(new_methods))
        old_m = next(iter(removed_methods))
        # Same semantic group = realistic confusion (e.g. isEmpty -> size)
        if _are_same_semantic_group(new_m, old_m):
            return None  # This is actually a realistic bonus, not a penalty
        # Method existed in function source = plausible confusion
        source_methods = set(re.findall(r'\.\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*\(', function_source))
        if new_m in source_methods:
            return None  # Developer confused two methods both used in this function
        return "changed"

    # Case 2: new API call added that was not in the original line at all
    if new_methods and not removed_methods:
        # New call was chained or added -- check if it exists in function source
        source_methods = set(re.findall(r'\.\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*\(', function_source))
        truly_new = [m for m in new_methods if m not in source_methods]
        if truly_new:
            return "new_api"
        return None  # All new methods exist in function source

    # Case 3: multiple changes -- conservative moderate
    if len(new_methods) >= 2:
        return "changed"

    return None


# ===========================================================================
# Realistic bonus detectors
# ===========================================================================

def _is_boundary_change(edited_line: str, original_line: str, pattern: str) -> bool:
    """Detect boundary condition changes: < vs <= vs == vs != etc."""
    if pattern not in ("if_condition", "for_loop", "while_loop", "other.condition_continuation"):
        return False
    # Check for comparison operator changes
    ops = [r'<=', r'>=', r'!=', r'==', r'<', r'>']
    orig_ops = [op for op in ops if re.search(rf'(?<!=)\s*{op}\s*(?!=)', original_line)]
    edit_ops = [op for op in ops if re.search(rf'(?<!=)\s*{op}\s*(?!=)', edited_line)]
    if orig_ops and edit_ops and set(orig_ops) != set(edit_ops):
        return True
    # Off-by-one in numeric bounds
    orig_nums = re.findall(r'\b(\d+)\b', original_line)
    edit_nums = re.findall(r'\b(\d+)\b', edited_line)
    if len(orig_nums) == len(edit_nums):
        for o, e in zip(orig_nums, edit_nums):
            if o != e and abs(int(o) - int(e)) == 1:
                return True
    return False


def _is_null_check_flip(edited_line: str, original_line: str) -> bool:
    """Detect null/non-null check inversion."""
    null_patterns = [
        (r'!=\s*null', r'==\s*null'),
        (r'==\s*null', r'!=\s*null'),
    ]
    for orig_pat, edit_pat in null_patterns:
        if re.search(orig_pat, original_line) and re.search(edit_pat, edited_line):
            return True
    return False


def _is_flag_confusion(edited_line: str, original_line: str, visible: set[str]) -> bool:
    """Detect boolean flag or config option confusion."""
    edited_ids = set(identifiers(edited_line))
    original_ids = set(identifiers(original_line))
    new_ids = edited_ids - original_ids
    removed_ids = original_ids - edited_ids

    if len(new_ids) != 1 or len(removed_ids) != 1:
        return False

    new_var = next(iter(new_ids))
    old_var = next(iter(removed_ids))

    # Flag-like names: isXxx, hasXxx, enableXxx, xxxEnabled, xxxFlag
    flag_pattern = re.compile(r'^(is|has|enable|disable|should|can|allow|use|no)[A-Z]|[Ff]lag$|[Ee]nabled$|[Dd]isabled$')
    if flag_pattern.search(new_var) and flag_pattern.search(old_var):
        return True

    # Config-style string confusion: "ssl" vs "tls", "tcp" vs "udp"
    orig_strings = set(re.findall(r'"([^"]+)"', original_line))
    edit_strings = set(re.findall(r'"([^"]+)"', edited_line))
    if orig_strings and edit_strings and orig_strings != edit_strings:
        # Both are short config-like strings
        all_strings = orig_strings | edit_strings
        if all(len(s) < 30 for s in all_strings):
            return True

    return False


def _is_adjacent_variable_swap(edited_line: str, original_line: str,
                                function_source: str, visible: set[str]) -> bool:
    """Detect swap with a variable that appears nearby in the same function."""
    edited_ids = set(identifiers(edited_line))
    original_ids = set(identifiers(original_line))
    new_ids = edited_ids - original_ids
    removed_ids = original_ids - edited_ids

    if len(new_ids) != 1 or len(removed_ids) != 1:
        return False

    new_var = next(iter(new_ids))
    old_var = next(iter(removed_ids))

    if new_var not in visible:
        return False

    if not function_source:
        return False

    # Check proximity in function source
    lines = function_source.splitlines()
    old_lines = [i for i, line in enumerate(lines) if old_var in line]
    new_lines = [i for i, line in enumerate(lines) if new_var in line]

    if not old_lines or not new_lines:
        return False

    min_dist = min(abs(ol - nl) for ol in old_lines for nl in new_lines)
    # Within 5 lines = adjacent, plausible confusion
    return min_dist <= 5


def _is_argument_order_swap(edited_line: str, original_line: str) -> bool:
    """Detect argument order/parameter swap in a method call."""
    orig_args = _extract_args(original_line)
    edit_args = _extract_args(edited_line)

    if not orig_args or not edit_args:
        return False

    if len(orig_args) == len(edit_args) and len(orig_args) >= 2:
        if sorted(orig_args) == sorted(edit_args) and orig_args != edit_args:
            return True
    return False


def _is_wrong_collection_check(edited_line: str, original_line: str) -> bool:
    """Detect collection check confusion: isEmpty vs size vs contains."""
    collection_methods = {"isEmpty", "size", "contains", "containsKey", "containsValue",
                          "length", "count", "hasNext", "hasPrevious"}
    orig_methods = set(re.findall(r'\.(\w+)\s*\(', original_line))
    edit_methods = set(re.findall(r'\.(\w+)\s*\(', edited_line))

    orig_coll = orig_methods & collection_methods
    edit_coll = edit_methods & collection_methods
    if orig_coll and edit_coll and orig_coll != edit_coll:
        return True
    return False


def _is_wrong_return_variable(edited_line: str, original_line: str,
                               pattern: str, visible: set[str]) -> bool:
    """Detect returning a different but visible variable."""
    if pattern != "return":
        return False

    orig_match = re.search(r'return\s+(\w+)\s*;', original_line)
    edit_match = re.search(r'return\s+(\w+)\s*;', edited_line)
    if not orig_match or not edit_match:
        return False

    orig_var = orig_match.group(1)
    edit_var = edit_match.group(1)
    if orig_var == edit_var:
        return False

    if edit_var in visible and edit_var not in ("null", "true", "false", "0", "1"):
        return True
    return False


def _is_missing_control_flow(sample: GeneratedSample, pattern: str) -> bool:
    """Detect break/continue deletion -- a classic real defect."""
    if pattern not in ("break", "continue"):
        return False
    action = sample.metadata.get("edit_action", "")
    return action == "delete_line"


# ===========================================================================
# Utility helpers
# ===========================================================================

def _uses_only_context_symbols(edited_line: str, original_line: str,
                                visible: set[str], function_source: str) -> bool:
    """Check if all identifiers in edited line come from visible context."""
    edited_ids = set(identifiers(edited_line))
    original_ids = set(identifiers(original_line))
    new_ids = edited_ids - original_ids
    if not new_ids:
        return True
    context_ids = visible | set(identifiers(function_source))
    return all(tok in context_ids or tok[0].isupper() for tok in new_ids)


def _extract_args(line: str) -> list[str] | None:
    """Extract arguments from the first method call in a line."""
    match = re.search(r'\w+\s*\(([^)]+)\)', line)
    if not match:
        return None
    args_str = match.group(1)
    args = [a.strip() for a in args_str.split(',')]
    return args if len(args) >= 2 else None


def _parse_num(s: str) -> float | None:
    """Parse a numeric literal string."""
    try:
        cleaned = s.rstrip('lLfFdD')
        return float(cleaned)
    except (ValueError, TypeError):
        return None
