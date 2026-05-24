"""Postprocessing for model completions."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field


class ParsedGeneration(BaseModel):
    metadata: dict[str, Any] = Field(default_factory=dict)
    edit_action: str = "replace_line"
    edited_function: str | None = None
    changed_lines: list[str] = Field(default_factory=list)
    edited_line: str | None = None
    success: bool = True
    failure_reason: str = ""
    cleaned_text: str = ""


def postprocess_completion(raw_completion: str) -> ParsedGeneration:
    """Clean fences, parse metadata, and extract edited code fields."""
    cleaned = strip_markdown_fence(raw_completion).strip()
    data = _parse_json_object(cleaned)
    if data is None:
        return ParsedGeneration(
            success=False,
            failure_reason="completion is not parseable JSON",
            cleaned_text=cleaned,
        )

    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    edit_action = str(data.get("edit_action") or metadata.get("edit_action") or "replace_line")
    metadata["edit_action"] = edit_action
    for key in ("pattern", "statement_pattern", "site_family", "edit_family", "operator", "operator_id", "target_token", "rationale", "reason"):
        if key in data and key not in metadata:
            metadata[key] = data[key]
    if edit_action == "cannot_generate":
        reason = str(data.get("reason") or metadata.get("rationale") or "cannot_generate")
        metadata.setdefault("reason", reason)
        return ParsedGeneration(
            metadata=metadata,
            edit_action=edit_action,
            success=False,
            failure_reason="cannot_generate",
            cleaned_text=cleaned,
        )
    edited_function = _normalize_code(data.get("edited_function"))
    changed_lines = data.get("changed_lines") or []
    changed_slot_ids = data.get("changed_slot_ids") or metadata.get("changed_slot_ids")
    if changed_slot_ids is not None:
        metadata.setdefault("changed_slot_ids", changed_slot_ids)
    if isinstance(changed_lines, str):
        changed_lines = [changed_lines]
    before = _normalize_code(data.get("before"))
    after = _normalize_code(data.get("after"))
    if edit_action == "delete_line":
        changed_lines = [_normalize_code(line) or "" for line in changed_lines]
        if not changed_lines:
            changed_lines = [""]
        edited_line = ""
    else:
        changed_lines = [_normalize_code(line) for line in changed_lines if str(line).strip()]
        edited_line = changed_lines[0] if changed_lines else None
        if after and not edited_line:
            edited_line = after
            changed_lines = [after]

    if not edited_function and data.get("edited_fragment"):
        edited_function = _normalize_code(data.get("edited_fragment"))
    if not edited_function and after is not None:
        # Compact prompts ask the LLM to output only the edited target line.
        # The runner rebuilds the full edited_function from the template.
        edited_function = after

    if before is not None:
        metadata.setdefault("before", before)
    if after is not None:
        metadata.setdefault("after", after)

    if not edited_function and edit_action != "delete_line":
        return ParsedGeneration(
            metadata=metadata,
            edit_action=edit_action,
            changed_lines=changed_lines,
            edited_line=edited_line,
            success=False,
            failure_reason="missing edited_function",
            cleaned_text=cleaned,
        )

    return ParsedGeneration(
        metadata=metadata,
        edit_action=edit_action,
        edited_function=edited_function,
        changed_lines=changed_lines,
        edited_line=edited_line,
        cleaned_text=cleaned,
    )


def strip_markdown_fence(text: str) -> str:
    stripped = text.strip()
    fence = re.fullmatch(r"```(?:json|java|text)?\s*(.*?)\s*```", stripped, flags=re.DOTALL | re.IGNORECASE)
    return fence.group(1) if fence else stripped


def _parse_json_object(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            value = json.loads(text[start : end + 1])
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            pass

    # --- Truncation repair: try to salvage incomplete JSON ---
    if start >= 0:
        repaired = _repair_truncated_json(text[start:])
        if repaired is not None:
            try:
                value = json.loads(repaired)
                return value if isinstance(value, dict) else None
            except json.JSONDecodeError:
                pass

    return None


def _repair_truncated_json(text: str) -> str | None:
    """Attempt to close a truncated JSON object.

    Most truncations happen because max_tokens is hit while the LLM is
    mid-way through a long ``edited_function`` string containing Java code.
    The JSON is structurally sound up to the cut point -- it just stops.

    Strategy: walk backwards from the end, trying progressively shorter
    prefixes.  At each candidate cut point, count open delimiters (respecting
    JSON string escaping), close any dangling string, then append the
    missing ``]`` and ``}`` characters.  Accept the first candidate that
    ``json.loads`` accepts *and* that contains at least one useful field
    (``metadata``, ``after``, or ``edited_function``).
    """
    # Don't attempt on very short fragments
    min_len = max(len(text) // 3, 50)

    for cut in range(len(text), min_len, -1):
        candidate = text[:cut]

        open_braces = 0
        open_brackets = 0
        in_string = False
        escape = False
        for ch in candidate:
            if escape:
                escape = False
                continue
            if ch == '\\' and in_string:
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == '{':
                open_braces += 1
            elif ch == '}':
                open_braces -= 1
            elif ch == '[':
                open_brackets += 1
            elif ch == ']':
                open_brackets -= 1

        if open_braces <= 0:
            continue

        suffix = '"' if in_string else ''
        suffix += ']' * max(open_brackets, 0)
        suffix += '}' * max(open_braces, 0)

        attempt = candidate + suffix
        try:
            value = json.loads(attempt)
            if isinstance(value, dict) and (
                value.get('metadata') or value.get('after') or value.get('edited_function')
            ):
                return attempt
        except json.JSONDecodeError:
            continue

    return None


def _normalize_code(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).replace("\r\n", "\n").replace("\r", "\n")
    return text.strip("\n")
