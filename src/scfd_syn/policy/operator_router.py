"""Pattern-compatible edit operator routing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from scfd_syn.policy.generation_policy import EditOperatorFamily, PatternGenerationPolicy


class EditOperator(BaseModel):
    operator_id: str
    edit_family: EditOperatorFamily
    allowed_patterns: list[str] = Field(default_factory=list)
    prior_weight: float = 1.0
    requires_ast: bool = False
    requires_context: bool = False
    enabled_by_default: bool = True
    description: str = ""
    forbidden_phrases: list[str] = Field(default_factory=list)

    def allows(self, pattern: str) -> bool:
        return self.enabled_by_default and pattern in self.allowed_patterns


@dataclass(frozen=True)
class RoutedOperator:
    operator: EditOperator
    score: float
    applicability_reason: str = ""


class OperatorRouter:
    """Select compatible operators for a statement pattern."""

    def __init__(
        self,
        operators: list[EditOperator] | None = None,
        *,
        policy: PatternGenerationPolicy | None = None,
        validation_success: dict[str, float] | None = None,
        reward_scores: dict[str, float] | None = None,
    ) -> None:
        self.operators = operators or default_operator_registry()
        self.policy = policy
        self.validation_success = validation_success or {}
        self.reward_scores = reward_scores or {}

    def compatible_operators(self, pattern: str, *, context: dict[str, Any] | None = None) -> list[RoutedOperator]:
        if self.policy and self.policy.is_disabled(pattern):
            return []
        context = context or {}
        routed: list[RoutedOperator] = []
        for op in self.operators:
            if not op.allows(pattern):
                continue
            applicable, reason = self._is_applicable(op, pattern, context)
            if not applicable:
                continue
            val_rate = self.validation_success.get(op.operator_id, 1.0)
            reward = self.reward_scores.get(op.operator_id, 0.0)
            score = op.prior_weight * max(val_rate, 0.0) * math.exp(reward)
            routed.append(RoutedOperator(op, round(score, 6), reason))
        routed.sort(key=lambda item: (-item.score, item.operator.operator_id))
        return routed

    def select_operator(self, pattern: str, *, context: dict[str, Any] | None = None) -> RoutedOperator | None:
        routed = self.compatible_operators(pattern, context=context)
        return routed[0] if routed else None

    def _is_applicable(self, op: EditOperator, pattern: str, context: dict[str, Any]) -> tuple[bool, str]:
        line = str(context.get("source_line", ""))
        if op.operator_id == "M1.condition_clause_drop" and "&&" not in line and "||" not in line:
            return False, "condition clause drop requires && or ||"
        if op.operator_id in {"M3.argument_substitution", "M1.argument_drop"} and "(" in line and ")" in line:
            return True, "call has argument parentheses"
        if op.operator_id == "M1.argument_drop" and "," not in line:
            return False, "argument drop requires at least two arguments"
        if op.operator_id == "M3.logical_operator_change" and "&&" not in line and "||" not in line:
            return False, "logical operator change requires && or ||"
        return True, "compatible"


def default_operator_registry() -> list[EditOperator]:
    return [
        EditOperator(
            operator_id="M3.predicate_operator_flip",
            edit_family=EditOperatorFamily.M3,
            allowed_patterns=["if_condition", "while_loop", "for_loop", "other.condition_continuation"],
            prior_weight=1.2,
            description="Flip or alter a predicate/comparison operator.",
        ),
        EditOperator(
            operator_id="M3.boundary_condition_change",
            edit_family=EditOperatorFamily.M3,
            allowed_patterns=["if_condition", "while_loop", "for_loop", "other.condition_continuation"],
            prior_weight=1.3,
            description="Change a boundary comparison while preserving local syntax.",
        ),
        EditOperator(
            operator_id="M3.logical_operator_change",
            edit_family=EditOperatorFamily.M3,
            allowed_patterns=["if_condition", "while_loop", "for_loop", "other.condition_continuation"],
            prior_weight=1.0,
            description="Change &&/|| in a predicate.",
        ),
        EditOperator(
            operator_id="M1.condition_clause_drop",
            edit_family=EditOperatorFamily.M1,
            allowed_patterns=["if_condition", "while_loop", "for_loop", "other.condition_continuation"],
            prior_weight=0.8,
            requires_context=True,
            description="Drop one predicate clause from a compound condition.",
        ),
        EditOperator(
            operator_id="M3.argument_substitution",
            edit_family=EditOperatorFamily.M3,
            allowed_patterns=["method_call", "function_call", "assign_method_call", "assign_function_call", "other.call_chain_continuation"],
            prior_weight=1.25,
            requires_ast=True,
            description="Substitute a call argument with a context-compatible expression.",
        ),
        EditOperator(
            operator_id="M3.receiver_confusion",
            edit_family=EditOperatorFamily.M3,
            allowed_patterns=["method_call", "assign_method_call", "other.call_chain_continuation"],
            prior_weight=1.0,
            requires_ast=True,
            description="Change the receiver object of a method call.",
        ),
        EditOperator(
            operator_id="M1.argument_drop",
            edit_family=EditOperatorFamily.M1,
            allowed_patterns=["method_call", "function_call", "assign_method_call", "assign_function_call"],
            prior_weight=0.75,
            requires_context=True,
            description="Drop an argument from a multi-argument call.",
        ),
        EditOperator(
            operator_id="M1.missing_call",
            edit_family=EditOperatorFamily.M1,
            allowed_patterns=["method_call", "function_call"],
            prior_weight=0.6,
            description="Remove or omit a local call effect.",
        ),
        EditOperator(
            operator_id="M2.rhs_value_mutation",
            edit_family=EditOperatorFamily.M2,
            allowed_patterns=["assign_method_call", "assign_other", "assign_numeric_literal", "assign_boolean_literal", "assign_new_object"],
            prior_weight=0.8,
            forbidden_phrases=["= null", "= true", "= false", "= 0", '""'],
            description="Mutate a right-hand value with context constraints.",
        ),
        EditOperator(
            operator_id="M4.early_return_change",
            edit_family=EditOperatorFamily.M4,
            allowed_patterns=["return"],
            prior_weight=1.0,
            description="Alter a local return path or returned expression.",
        ),
        EditOperator(
            operator_id="M3.return_expression_substitution",
            edit_family=EditOperatorFamily.M3,
            allowed_patterns=["return"],
            prior_weight=1.1,
            description="Substitute the returned expression.",
        ),
        EditOperator(
            operator_id="M2.boundary_return_value",
            edit_family=EditOperatorFamily.M2,
            allowed_patterns=["return"],
            prior_weight=0.6,
            description="Change a literal or boundary-like returned value.",
        ),
        EditOperator(
            operator_id="M1.missing_extra_break",
            edit_family=EditOperatorFamily.M1,
            allowed_patterns=["break", "switch", "case_label", "else_branch"],
            prior_weight=1.0,
            description="Remove, add, or alter break-like branch transfer.",
        ),
        EditOperator(
            operator_id="M3.case_constant_mutation",
            edit_family=EditOperatorFamily.M3,
            allowed_patterns=["switch", "case_label", "other.constant_or_enum_line"],
            prior_weight=1.1,
            description="Mutate a case/enum/constant selector.",
        ),
        EditOperator(
            operator_id="M4.fallthrough_path_change",
            edit_family=EditOperatorFamily.M4,
            allowed_patterns=["switch", "case_label", "break", "else_branch"],
            prior_weight=0.9,
            requires_context=True,
            description="Change branch/fallthrough behavior.",
        ),
        EditOperator(
            operator_id="M3.increment_operator_flip",
            edit_family=EditOperatorFamily.M3,
            allowed_patterns=["other.counter_update"],
            prior_weight=1.2,
            description="Flip increment/decrement or compound update direction.",
        ),
        EditOperator(
            operator_id="M4.stale_counter_update",
            edit_family=EditOperatorFamily.M4,
            allowed_patterns=["other.counter_update"],
            prior_weight=1.0,
            description="Create a stale or misplaced state update.",
        ),
        EditOperator(
            operator_id="M2.step_value_mutation",
            edit_family=EditOperatorFamily.M2,
            allowed_patterns=["other.counter_update", "assign_numeric_literal"],
            prior_weight=0.8,
            description="Change the step or numeric boundary value.",
        ),
    ]
