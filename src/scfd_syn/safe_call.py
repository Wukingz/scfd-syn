"""Utilities for safe method/function-call mutation.

The goal is to increase the supply of realistic call-site samples without
encouraging API invention.  A safe call edit keeps the receiver and callee
stable and mutates only existing arguments.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


CALL_PATTERNS = frozenset({"method_call", "function_call", "assign_method_call", "assign_function_call"})
METHOD_CALL_PATTERNS = frozenset({"method_call", "assign_method_call"})

DEFAULT_SAFE_CALL_BOOSTS: dict[str, float] = {
    "method_call": 1.15,
    "function_call": 1.10,
    "assign_method_call": 1.10,
    "assign_function_call": 1.08,
}

DEFAULT_SAFE_CALL_MIN_COUNTS: dict[str, int] = {
    "method_call": 120,
    "function_call": 60,
    "assign_method_call": 60,
    "assign_function_call": 30,
}

_LOW_VALUE_NO_ARG_METHODS = frozenset({
    "close", "start", "stop", "run", "wait", "notify", "notifyAll",
    "clear", "flush", "reset", "toString", "hashCode",
})


@dataclass(frozen=True)
class CallSignature:
    receiver: str
    method: str
    args_text: str
    args: tuple[str, ...]

    @property
    def has_args(self) -> bool:
        return bool(self.args_text.strip())

    @property
    def is_no_arg(self) -> bool:
        return not self.has_args


@dataclass(frozen=True)
class SafeCallInfo:
    pattern: str
    signature: CallSignature | None
    safety: str
    score_boost: float
    reason: str

    @property
    def is_boosted(self) -> bool:
        return self.score_boost > 1.0


def classify_safe_call(
    pattern: str,
    source_line: str,
    boosts: dict[str, float] | None = None,
) -> SafeCallInfo:
    """Classify whether a call-like line is safe for argument-only mutation."""
    boosts = boosts or DEFAULT_SAFE_CALL_BOOSTS
    if pattern not in CALL_PATTERNS:
        return SafeCallInfo(pattern, None, "not_call", 1.0, "not a call pattern")

    sig = extract_primary_call(source_line)
    if sig is None:
        return SafeCallInfo(pattern, None, "low", 1.0, "no stable call signature")

    if sig.is_no_arg:
        if sig.method in _LOW_VALUE_NO_ARG_METHODS:
            return SafeCallInfo(pattern, sig, "low", 1.0, "no-argument lifecycle/common call")
        return SafeCallInfo(pattern, sig, "medium", 1.0, "no safe argument slot")

    if _looks_like_nested_chain(sig.receiver):
        return SafeCallInfo(pattern, sig, "medium", 1.0, "receiver is a call chain")

    boost = boosts.get(pattern, 1.0)
    return SafeCallInfo(pattern, sig, "high", boost, "has mutable argument")


def extract_primary_call(line: str) -> CallSignature | None:
    """Extract the first stable call-like expression from one Java line.

    This is intentionally lightweight; it is used only for ranking and
    guardrails, not full Java parsing.
    """
    text = _strip_assignment_lhs(line.strip()).rstrip(";").strip()
    open_idx = text.find("(")
    close_idx = _matching_close_paren(text, open_idx)
    if open_idx < 1 or close_idx <= open_idx:
        return None

    callee = text[:open_idx].strip()
    if not callee:
        return None
    callee = callee.split()[-1]
    dot = callee.rfind(".")
    if dot >= 0:
        receiver = callee[:dot].strip()
        method = callee[dot + 1:].strip()
    else:
        receiver = ""
        method = callee.strip()

    if not re.fullmatch(r"[A-Za-z_$][A-Za-z0-9_$]*", method):
        return None
    args_text = text[open_idx + 1:close_idx].strip()
    return CallSignature(
        receiver=receiver,
        method=method,
        args_text=args_text,
        args=tuple(_split_args(args_text)),
    )


def call_identity_changed(original_line: str, edited_line: str) -> bool:
    """Return True when receiver or method name changes for the primary call."""
    orig = extract_primary_call(original_line)
    edit = extract_primary_call(edited_line)
    if orig is None or edit is None:
        return False
    return orig.receiver != edit.receiver or orig.method != edit.method


def call_method_changed(original_line: str, edited_line: str) -> bool:
    orig = extract_primary_call(original_line)
    edit = extract_primary_call(edited_line)
    if orig is None or edit is None:
        return False
    return orig.method != edit.method


def call_receiver_changed(original_line: str, edited_line: str) -> bool:
    orig = extract_primary_call(original_line)
    edit = extract_primary_call(edited_line)
    if orig is None or edit is None:
        return False
    return orig.receiver != edit.receiver


def no_arg_call_mutated(original_line: str, edited_line: str) -> bool:
    orig = extract_primary_call(original_line)
    edit = extract_primary_call(edited_line)
    if orig is None or edit is None:
        return False
    return orig.is_no_arg and (orig.receiver != edit.receiver or orig.method != edit.method or orig.args_text != edit.args_text)


def parse_pattern_float_map(raw: str | None, defaults: dict[str, float]) -> dict[str, float]:
    values = dict(defaults)
    if not raw:
        return values
    for part in raw.split(","):
        if not part.strip() or "=" not in part:
            continue
        key, value = part.split("=", 1)
        key = key.strip()
        try:
            values[key] = float(value.strip())
        except ValueError:
            continue
    return values


def parse_pattern_int_map(raw: str | None, defaults: dict[str, int]) -> dict[str, int]:
    values = dict(defaults)
    if not raw:
        return values
    for part in raw.split(","):
        if not part.strip() or "=" not in part:
            continue
        key, value = part.split("=", 1)
        key = key.strip()
        try:
            values[key] = int(value.strip())
        except ValueError:
            continue
    return values


def _strip_assignment_lhs(line: str) -> str:
    if "=" not in line:
        return line
    # Avoid comparisons.
    match = re.search(r"(?<![!<>=])=(?!=)", line)
    if not match:
        return line
    return line[match.end():].strip()


def _matching_close_paren(text: str, open_idx: int) -> int:
    if open_idx < 0:
        return -1
    depth = 0
    in_string: str | None = None
    escape = False
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if escape:
            escape = False
            continue
        if in_string:
            if ch == "\\":
                escape = True
            elif ch == in_string:
                in_string = None
            continue
        if ch in {'"', "'"}:
            in_string = ch
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return idx
    return -1


def _split_args(args_text: str) -> list[str]:
    if not args_text.strip():
        return []
    args: list[str] = []
    start = 0
    depth = 0
    in_string: str | None = None
    escape = False
    for idx, ch in enumerate(args_text):
        if escape:
            escape = False
            continue
        if in_string:
            if ch == "\\":
                escape = True
            elif ch == in_string:
                in_string = None
            continue
        if ch in {'"', "'"}:
            in_string = ch
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(depth - 1, 0)
        elif ch == "," and depth == 0:
            args.append(args_text[start:idx].strip())
            start = idx + 1
    args.append(args_text[start:].strip())
    return [arg for arg in args if arg]


def _looks_like_nested_chain(receiver: str) -> bool:
    return "(" in receiver or ")" in receiver
