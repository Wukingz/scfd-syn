"""Static approximate semantic validation."""

from __future__ import annotations

import re

from scfd_syn.schemas.generation import GeneratedSample
from scfd_syn.schemas.template import StructuralTemplate
from scfd_syn.schemas.validation import ValidationPass
from scfd_syn.validation.common import fail_result, identifiers, pass_result


COMMON_TYPES = {"String", "Object", "Integer", "Long", "Boolean", "Double", "Float", "List", "Map", "Set"}
COMMON_METHODS = {
    # java.lang.Object
    "clone", "equals", "getClass", "hashCode", "notify", "notifyAll", "toString", "wait",
    # java.lang.String
    "charAt", "compareTo", "compareToIgnoreCase", "concat", "contains", "endsWith",
    "format", "getBytes", "indexOf", "intern", "isEmpty", "length", "matches",
    "replace", "replaceAll", "replaceFirst", "split", "startsWith", "substring",
    "toCharArray", "toLowerCase", "toUpperCase", "trim", "valueOf",
    # java.lang.Class
    "forName", "getCanonicalName", "getName", "getSimpleName", "isAssignableFrom",
    "isInstance", "newInstance",
    # java.util.Collection / List / Set / Map
    "add", "addAll", "clear", "containsKey", "containsValue", "entrySet", "get",
    "getOrDefault", "iterator", "keySet", "put", "putAll", "putIfAbsent", "remove",
    "removeAll", "set", "size", "sort", "stream", "subList", "toArray", "values",
    # java.util.Iterator / ListIterator
    "hasNext", "hasPrevious", "listIterator", "next", "previous",
    # java.util.Map.Entry
    "getKey", "getValue", "setValue",
    # java.io
    "close", "flush", "read", "readInt", "readLong", "readLine", "write",
    # java.lang.Number / Math
    "byteValue", "doubleValue", "floatValue", "intValue", "longValue",
    "abs", "max", "min", "round",
    # Common patterns
    "append", "delete", "insert",  # StringBuilder
    "filter", "map", "collect", "reduce", "forEach",  # Stream
    "start", "stop", "run", "execute", "init", "destroy",  # lifecycle
    "isNull", "nonNull", "requireNonNull",  # Objects
    # Logging
    "debug", "info", "warn", "error", "trace", "isDebugEnabled", "isTraceEnabled",
    # Common getters/setters pattern
    "getType", "setType", "getState", "setState", "getStatus", "setStatus",
    "getId", "setId", "getProperties", "setProperties",
    "getEndpoint", "getConnection", "getSession", "getDestination",
    "getAttribute", "setAttribute", "removeAttribute",
    "getReturnType", "getParameterTypes",
    # Common boolean checks
    "isStarted", "isClosed", "isOpen", "isRunning", "isEnabled", "isActive",
    "isValid", "isReady", "isEmpty", "isAlive",
    # DOM/XML
    "createDocumentBuilder", "createElement", "appendChild",
    # Common remaining
    "freeMemory", "currentTimeMillis", "nanoTime",
}
_DELETION_OPERATORS = frozenset({
    "M1.missing_extra_break",
    "M1.missing_extra_continue",
})


def validate_semantic(sample: GeneratedSample, template: StructuralTemplate):
    """Reject obvious undefined names and malformed receiver/selector edits."""
    changed_text = "\n".join(sample.changed_lines)
    if not changed_text:
        if _operator_id(sample) in _DELETION_OPERATORS:
            return pass_result(ValidationPass.SEMANTIC, "semantic approximation ok")
        return fail_result(ValidationPass.SEMANTIC, "no changed text for semantic check")

    visible = set(template.visible_symbols)
    original_ids = set(identifiers(template.target_line)) | {template.function_name}
    allowed = visible | original_ids | COMMON_TYPES

    new_ids = set(identifiers(changed_text))
    unknown = sorted(tok for tok in new_ids if tok not in allowed and not tok[:1].isupper())
    if template.constraints.require_existing_symbols and unknown:
        return fail_result(ValidationPass.SEMANTIC, "uses undefined variable", undefined_symbols=unknown)

    if ".." in changed_text or ".;" in changed_text or "()." in changed_text:
        return fail_result(ValidationPass.SEMANTIC, "malformed receiver or selector")

    obvious_error = _obvious_semantic_error(changed_text)
    if obvious_error:
        return fail_result(ValidationPass.SEMANTIC, obvious_error)

    for slot in template.editable_slots:
        if slot.slot_type in {"receiver_object", "identifier_ref"} and sample.edited_line:
            ids = identifiers(sample.edited_line)
            if ids and template.constraints.require_existing_symbols:
                missing = [tok for tok in ids if tok not in allowed and not tok[:1].isupper()]
                if missing:
                    return fail_result(ValidationPass.SEMANTIC, "replacement leaves visible symbol set", symbols=missing)

    warnings = _possible_invented_api_warnings(changed_text, template)
    if warnings:
        return pass_result(
            ValidationPass.SEMANTIC,
            "semantic approximation ok",
            warnings=warnings,
            risk_level="high",
        )

    return pass_result(ValidationPass.SEMANTIC, "semantic approximation ok")


def _possible_invented_api_warnings(changed_text: str, template: StructuralTemplate) -> list[str]:
    original_methods = set(_method_selectors(template.function_source)) | set(_method_selectors(template.target_line))
    suspicious: list[str] = []
    for method in _method_selectors(changed_text):
        if method in COMMON_METHODS or method in original_methods:
            continue
        suspicious.append(f"possible invented api: {method}")
    return sorted(set(suspicious))


def _method_selectors(text: str) -> list[str]:
    selectors = re.findall(r"\.\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*\(", text or "")
    return [name for name in selectors if name not in {"class"}]


def _obvious_semantic_error(changed_text: str) -> str | None:
    if re.search(r"\.\s*equals\s*\(\s*\)", changed_text):
        return "obvious semantic error: equals requires an argument"
    if re.search(r"\.\s*toLowerCase\s*\(\s*\d+\s*\)", changed_text):
        return "obvious semantic error: invalid toLowerCase argument"
    if _bare_method_reference_assignment(changed_text):
        return "obvious semantic error: bare method reference assignment"
    if _assigns_boolean_style_call_to_object(changed_text):
        return "obvious semantic error: boolean-style call assigned to object"
    return None


def _assigns_boolean_style_call_to_object(changed_text: str) -> bool:
    match = re.search(
        r"^\s*(?:(?P<type>[A-Za-z_$][A-Za-z0-9_$<>\[\], ?]*)\s+)?"
        r"(?P<lhs>[A-Za-z_$][A-Za-z0-9_$.\[\]]*)\s*=\s*"
        r".*\.\s*(?P<method>containsKey|contains|is[A-Z]\w*|has[A-Z]\w*)\s*\(",
        changed_text,
    )
    if not match:
        return False
    lhs_type = (match.group("type") or "").strip()
    lhs_name = (match.group("lhs") or "").split(".")[-1]
    if lhs_type in {"boolean", "Boolean"}:
        return False
    if lhs_name.startswith(("is", "has")):
        return False
    return True


def _bare_method_reference_assignment(changed_text: str) -> bool:
    match = re.search(r"=\s*(?P<rhs>[A-Za-z_$][A-Za-z0-9_$]*)\s*;", changed_text)
    if not match:
        return False
    rhs = match.group("rhs")
    return bool(re.match(r"^(create|get|set|remove|add|load|build|open|close|start|stop|run|parse|query|transform|filter)[A-Z_]", rhs))


def _operator_id(sample: GeneratedSample) -> str:
    return sample.operator_id or sample.metadata.get("operator_id") or sample.metadata.get("operator") or ""
