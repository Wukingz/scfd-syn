"""Pattern generation policy and lightweight statement classification."""

from __future__ import annotations

import json
import math
import re
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class PolicyTier(str, Enum):
    """Generation policy tier for a statement pattern."""

    PRIORITY = "priority"
    QUOTA_LIMITED = "quota_limited"
    ABLATION_ONLY = "ablation_only"
    DISABLED = "disabled"


class SiteFamily(str, Enum):
    """Where a synthetic defect is generated."""

    A = "A"  # call / interface interaction
    B = "B"  # state update / value flow
    C = "C"  # control flow
    D = "D"  # declaration / signature
    E = "E"  # file / type scaffolding
    OTHER = "OTHER"


class EditOperatorFamily(str, Enum):
    """How a synthetic defect is generated."""

    M1 = "M1"  # presence / omission
    M2 = "M2"  # value / literal
    M3 = "M3"  # reference / expression
    M4 = "M4"  # control / state-flow
    M5 = "M5"  # declaration / interface


class PatternPolicyEntry(BaseModel):
    pattern: str
    tier: PolicyTier
    site_family: SiteFamily = SiteFamily.OTHER
    defect_count: int = 0
    clean_count: int = 0
    defect_pct: float = 0.0
    clean_pct: float = 0.0
    discriminability: float = 0.0
    lift: float = 1.0
    budget: float = 0.0
    enabled_by_default: bool = True
    reason: str = ""

    @property
    def is_disabled(self) -> bool:
        return self.tier == PolicyTier.DISABLED or not self.enabled_by_default


class PatternGenerationPolicy(BaseModel):
    """Loaded policy for pattern selection and prior scoring."""

    entries: dict[str, PatternPolicyEntry] = Field(default_factory=dict)
    budget_source: str = "global"
    min_defect_count_for_priority: int = 100
    max_pattern_prior_score: float = 3.0
    default_entry: PatternPolicyEntry = Field(
        default_factory=lambda: PatternPolicyEntry(
            pattern="__default__",
            tier=PolicyTier.QUOTA_LIMITED,
            site_family=SiteFamily.OTHER,
            enabled_by_default=True,
            reason="fallback policy for unknown patterns",
        )
    )

    def entry_for(self, pattern: str) -> PatternPolicyEntry:
        return self.entries.get(pattern, self.default_entry.model_copy(update={"pattern": pattern}))

    def is_disabled(self, pattern: str) -> bool:
        return self.entry_for(pattern).is_disabled

    def pattern_prior_score(
        self,
        pattern: str,
        *,
        mutability_factor: float = 1.0,
        safety_factor: float | None = None,
    ) -> float:
        entry = self.entry_for(pattern)
        if entry.is_disabled:
            return 0.0
        safety = _default_safety(entry) if safety_factor is None else safety_factor
        lift = _coerce_lift(entry.lift)
        raw = (
            math.log1p(max(entry.defect_count, 0))
            * max(entry.discriminability, 0.0)
            * math.log1p(max(lift, 0.0))
            * max(mutability_factor, 0.0)
            * max(safety, 0.0)
        )
        if entry.tier == PolicyTier.PRIORITY and entry.defect_count < self.min_defect_count_for_priority:
            raw *= 0.35
        if entry.tier == PolicyTier.QUOTA_LIMITED:
            raw *= 0.65
        if entry.tier == PolicyTier.ABLATION_ONLY:
            raw *= 0.20
        return round(min(raw, self.max_pattern_prior_score), 4)

    def default_generation_patterns(self) -> set[str]:
        return {
            pattern
            for pattern, entry in self.entries.items()
            if entry.tier in {PolicyTier.PRIORITY, PolicyTier.QUOTA_LIMITED}
            and entry.enabled_by_default
        }


PRIORITY_PATTERNS = [
    "if_condition",
    "method_call",
    "assign_method_call",
    "assign_new_object",
    "return",
    "else_branch",
    "break",
    "switch",
    "other.counter_update",
    "other.condition_continuation",
    "other.field_or_property_line",
    "other.constant_or_enum_line",
]

QUOTA_LIMITED_PATTERNS = [
    "assign_numeric_literal",
    "for_loop",
    "assign_function_call",
    "assign_other",
    "function_call",
    "while_loop",
    "other.call_chain_continuation",
    "other.signature_continuation",
    "var_declaration",
]

ABLATION_ONLY_PATTERNS = [
    "other.call_close_continuation",
    "throw",
    "continue",
    "assign_null",
    "catch",
    "try",
]

DISABLED_PATTERNS = [
    "case_label",
    "assign_boolean_literal",
    "other.generated_artifact",
    "other.unknown",
    "other.var_declaration_loose",
    "other.throws_continuation",
    "other.anonymous_class_or_lambda_line",
    "package",
    "import",
    "annotation",
    "class_declaration",
    "method_signature",
    "assign_string_literal",
    "finally",
    "brace_only",
    "comment",
    "blank",
]

PATTERN_BUDGETS = {
    "if_condition": 0.16,
    "while_loop": 0.02,
    "for_loop": 0.03,
    "other.condition_continuation": 0.05,
    "method_call": 0.13,
    "assign_method_call": 0.07,
    "function_call": 0.02,
    "assign_function_call": 0.01,
    "other.call_chain_continuation": 0.02,
    "assign_new_object": 0.06,
    "assign_numeric_literal": 0.04,
    "assign_other": 0.03,
    "other.constant_or_enum_line": 0.02,
    "return": 0.06,
    "else_branch": 0.03,
    "case_label": 0.0,
    "break": 0.02,
    "switch": 0.01,
    "other.counter_update": 0.05,
    "other.field_or_property_line": 0.03,
    "other.signature_continuation": 0.03,
    "var_declaration": 0.02,
    "throw": 0.01,
    "continue": 0.01,
}


def default_pattern_generation_policy(
    profile_path: Path | str | None = None,
    *,
    project_profile_path: Path | str | None = None,
) -> PatternGenerationPolicy:
    """Build the default policy.

    Parameters
    ----------
    profile_path
        Legacy global defect profile (``defect_profile.json`` from
        ``tools/defect_profile_output/``).  Used for per-pattern statistics
        (``defect_count``, ``discriminability``, ``lift``).
    project_profile_path
        Per-project profile generated by ``tools/build_project_profiles.py``.
        When provided, its ``pattern_budgets`` **replace** the hardcoded
        global ``PATTERN_BUDGETS``, so that generation quotas match the
        target project's own defect distribution.  Tier classifications
        (PRIORITY / QUOTA_LIMITED / ABLATION_ONLY / DISABLED) are unchanged.
    """
    stats = _load_profile_stats(profile_path) if profile_path else {}
    budget_override = _load_project_budgets(project_profile_path)
    entries: dict[str, PatternPolicyEntry] = {}
    for tier, patterns in [
        (PolicyTier.PRIORITY, PRIORITY_PATTERNS),
        (PolicyTier.QUOTA_LIMITED, QUOTA_LIMITED_PATTERNS),
        (PolicyTier.ABLATION_ONLY, ABLATION_ONLY_PATTERNS),
        (PolicyTier.DISABLED, DISABLED_PATTERNS),
    ]:
        for pattern in patterns:
            entries[pattern] = _entry_from_stats(
                pattern, tier, stats.get(pattern, {}),
                budget_override=budget_override,
            )

    for pattern, stat in stats.items():
        if pattern not in entries:
            tier = PolicyTier.DISABLED if pattern.startswith("other.generated") else PolicyTier.QUOTA_LIMITED
            entries[pattern] = _entry_from_stats(
                pattern, tier, stat,
                budget_override=budget_override,
            )

    return PatternGenerationPolicy(
        entries=entries,
        budget_source="project" if budget_override is not None else "global",
    )


def load_pattern_generation_policy(
    policy_path: Path | str | None = None,
    *,
    profile_path: Path | str | None = None,
    project_profile_path: Path | str | None = None,
) -> PatternGenerationPolicy:
    policy = default_pattern_generation_policy(
        profile_path,
        project_profile_path=project_profile_path,
    )
    if policy_path is None:
        return policy
    path = Path(policy_path)
    if not path.exists():
        return policy
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = dict(policy.entries)
    for tier_name in ["priority", "quota_limited", "ablation_only", "disabled"]:
        for pattern in data.get(tier_name, []):
            tier = PolicyTier(tier_name)
            base = entries.get(pattern, _entry_from_stats(pattern, tier, {}))
            entries[pattern] = base.model_copy(update={"tier": tier, "enabled_by_default": tier != PolicyTier.DISABLED})
    return PatternGenerationPolicy(
        entries=entries,
        budget_source=policy.budget_source,
        min_defect_count_for_priority=data.get("min_defect_count_for_priority", policy.min_defect_count_for_priority),
        max_pattern_prior_score=data.get("max_pattern_prior_score", policy.max_pattern_prior_score),
    )


def classify_statement_pattern(line: str) -> str:
    """Lightweight Java statement classifier shared by policy-aware stages."""
    s = _strip_inline_comment(line).strip()
    if not s:
        return "blank"
    if s.startswith("//") or s.startswith("/*") or s.startswith("*"):
        return "comment"
    if s.startswith("import "):
        return "import"
    if s.startswith("package "):
        return "package"
    if _is_generated_artifact_line(s):
        return "other.generated_artifact"
    if re.match(r"^(if|else\s+if)\s*\(", s):
        return "if_condition"
    if s.startswith("} else"):
        return "else_branch"
    if re.match(r"^for\s*\(", s):
        return "for_loop"
    if re.match(r"^while\s*\(", s):
        return "while_loop"
    if re.match(r"^switch\s*\(", s):
        return "switch"
    if re.match(r"^case\s+", s) or s.startswith("default:"):
        return "case_label"
    if re.match(r"^try\s*\{?", s):
        return "try"
    if re.match(r"^}\s*catch\s*\(", s) or re.match(r"^catch\s*\(", s):
        return "catch"
    if re.match(r"^}\s*finally", s) or s.startswith("finally"):
        return "finally"
    if re.match(r"^return\b", s):
        return "return"
    if re.match(r"^throw\b", s):
        return "throw"
    if s.startswith("break"):
        return "break"
    if s.startswith("continue"):
        return "continue"
    if re.match(r"^(public|private|protected|static|abstract|final|synchronized|native)\s+.*\(.*\)", s):
        return "method_signature"
    if re.match(r"^(public|private|protected|abstract|final|static)?\s*(class|interface|enum)\s+", s):
        return "class_declaration"
    if re.match(r"^@\w+", s):
        return "annotation"
    if re.search(r"=\s*null\s*;", s):
        return "assign_null"
    if re.search(r"=\s*(true|false)\s*;", s):
        return "assign_boolean_literal"
    if re.search(r"=\s*new\s+", s):
        return "assign_new_object"
    if re.search(r"=\s*\"", s):
        return "assign_string_literal"
    if re.search(r"=\s*\d+", s):
        return "assign_numeric_literal"
    if re.search(r"=\s*\w+\.\w+\(", s):
        return "assign_method_call"
    if re.search(r"=\s*\w+\(", s):
        return "assign_function_call"
    if re.search(r"\w+\s*=\s*", s) and s.endswith(";"):
        return "assign_other"
    if re.search(r"\w+\.\w+\s*\(", s) and s.endswith(";"):
        return "method_call"
    if re.search(r"\w+\s*\(", s) and s.endswith(";"):
        return "function_call"
    if s in ("{", "}", "};", "});"):
        return "brace_only"
    if re.match(r"^(final\s+)?[A-Z]\w*(<.*>)?(\[\])?\s+\w+\s*;", s):
        return "var_declaration"
    return _classify_other_subpattern(s)


def _entry_from_stats(
    pattern: str,
    tier: PolicyTier,
    stat: dict[str, Any],
    *,
    budget_override: dict[str, float] | None = None,
) -> PatternPolicyEntry:
    # Use project-specific budget when available, otherwise fall back to global
    if budget_override is not None:
        budget = budget_override.get(pattern, 0.0)
    else:
        budget = PATTERN_BUDGETS.get(pattern, 0.0)
    return PatternPolicyEntry(
        pattern=pattern,
        tier=tier,
        site_family=site_family_for_pattern(pattern),
        defect_count=int(stat.get("defect_count", 0)),
        clean_count=int(stat.get("clean_count", 0)),
        defect_pct=float(stat.get("defect_pct", 0.0)),
        clean_pct=float(stat.get("clean_pct", 0.0)),
        discriminability=float(stat.get("discriminability", 0.0)),
        lift=_coerce_lift(stat.get("lift", 1.0)),
        budget=budget,
        enabled_by_default=tier not in {PolicyTier.DISABLED, PolicyTier.ABLATION_ONLY},
        reason=f"default {tier.value} policy",
    )


def site_family_for_pattern(pattern: str) -> SiteFamily:
    if pattern in {"method_call", "function_call", "assign_method_call", "assign_function_call", "other.call_chain_continuation"}:
        return SiteFamily.A
    if pattern.startswith("assign_") or pattern in {"return", "throw", "other.counter_update", "other.field_or_property_line", "other.constant_or_enum_line"}:
        return SiteFamily.B
    if pattern in {"if_condition", "while_loop", "for_loop", "switch", "case_label", "else_branch", "break", "continue", "try", "catch", "finally", "other.condition_continuation", "other.call_close_continuation"}:
        return SiteFamily.C
    if pattern in {"method_signature", "var_declaration", "other.signature_continuation", "other.var_declaration_loose", "other.throws_continuation"}:
        return SiteFamily.D
    if pattern in {"package", "import", "annotation", "class_declaration", "comment", "brace_only", "other.anonymous_class_or_lambda_line"}:
        return SiteFamily.E
    return SiteFamily.OTHER


def _load_project_budgets(project_profile_path: Path | str | None) -> dict[str, float] | None:
    """Load project-specific pattern_budgets from a project profile JSON.

    Returns ``None`` (not an empty dict) when no path is provided so
    that callers can distinguish "no override" from "override with no
    enabled patterns".
    """
    if not project_profile_path:
        return None
    path = Path(project_profile_path)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    budgets = data.get("pattern_budgets")
    if not budgets or not isinstance(budgets, dict):
        return None
    return {k: float(v) for k, v in budgets.items()}


def _load_profile_stats(profile_path: Path | str | None) -> dict[str, dict[str, Any]]:
    if not profile_path:
        return {}
    path = Path(profile_path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {row["pattern"]: row for row in data.get("statement_patterns", [])}


def _default_safety(entry: PatternPolicyEntry) -> float:
    if entry.tier == PolicyTier.DISABLED:
        return 0.0
    if entry.pattern.startswith("other.generated"):
        return 0.0
    if entry.site_family == SiteFamily.E:
        return 0.0
    if entry.defect_count and entry.defect_count < 100:
        return 0.35
    return 1.0


def _coerce_lift(value: Any) -> float:
    if value == "inf":
        return 10.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 1.0


def _classify_other_subpattern(s: str) -> str:
    if _is_generated_artifact_line(s):
        return "other.generated_artifact"
    if re.search(r"\b\w+(?:\.\w+)?\s*(\+\+|--)\s*;?$", s):
        return "other.counter_update"
    if re.search(r"\b\w+(?:\.\w+)?\s*(\+=|-=|\*=|/=|%=)\s*.+;?$", s):
        return "other.counter_update"
    if re.match(r"^throws\s+\w", s):
        return "other.throws_continuation"
    if re.match(r"^[}\])]+\s*,.+\)\s*;?$", s):
        return "other.call_close_continuation"
    if re.match(
        r"^,?\s*((public|private|protected|static|final|abstract|synchronized)\s+)*"
        r"[\w<>?,\s\[\].]+\s+\w+\s*(,|\(|\)|$)",
        s,
    ) and not s.endswith(";"):
        return "other.signature_continuation"
    if re.match(r"^(public|private|protected|static|final|transient|volatile|\s)+\s*[\w<>?,\s\[\].]+\s+\w+\s*;$", s):
        return "other.var_declaration_loose"
    if re.match(r"^(&&|\|\|)\s+", s) or re.search(r"(&&|\|\|)\s*$", s):
        return "other.condition_continuation"
    if re.match(r"^[()!]*\w+(?:\.\w+|\[[^\]]+\])*\s*(==|!=|<=|>=|<|>)", s):
        return "other.condition_continuation"
    if re.match(r"^\.\w+\s*\(", s) or re.match(r"^\)\s*\.\w+\s*\(", s):
        return "other.call_chain_continuation"
    if re.search(r"\.\w+\s*\([^;]*$", s) and not s.endswith(";"):
        return "other.call_chain_continuation"
    if re.search(r"\b(set|add|put|with|enable|disable|configure|register)\w*\s*\(", s) and s.endswith(";"):
        return "other.builder_or_config_line"
    if re.search(r"\b[A-Z][A-Za-z0-9_]*\.[A-Z0-9_]+\b", s):
        return "other.constant_or_enum_line"
    if "new " in s and "{" in s or "->" in s:
        return "other.anonymous_class_or_lambda_line"
    if re.search(r"\b(this|super)\.\w+", s) or re.search(r"\w+\.\w+", s):
        return "other.field_or_property_line"
    return "other.unknown"


def _is_generated_artifact_line(s: str) -> bool:
    markers = ("yyVal", "yyVals", "yyTop", "TProtocolUtil", "org.apache.thrift.protocol", "TType.", "bitField0_")
    return any(marker in s for marker in markers) or bool(re.search(r"^-?\d+\s*,\s*-?\d+\s*,", s))


def _strip_inline_comment(line: str) -> str:
    in_string = False
    in_char = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and (in_string or in_char):
            escaped = True
            continue
        if ch == '"' and not in_char:
            in_string = not in_string
            continue
        if ch == "'" and not in_string:
            in_char = not in_char
            continue
        if ch == "/" and not in_string and not in_char and idx + 1 < len(line) and line[idx + 1] == "/":
            return line[:idx]
    return line
