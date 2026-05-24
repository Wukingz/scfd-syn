"""Directive construction for controlled local generation.

The directive tells the LLM *what kind of realistic programmer mistake* to
produce, rather than simply asking for "a defect-like edit".  Each statement
pattern is mapped to a set of plausible **fault mechanisms** that reflect
common real-world developer errors.
"""

from __future__ import annotations

import random
from typing import Sequence

from pydantic import BaseModel, Field

from scfd_syn.candidate.weights import WeightTable
from scfd_syn.schemas.template import StructuralTemplate


class GenerationDirective(BaseModel):
    """Compact instruction block derived from template, weights, and strategy."""

    strategy: str = "slot_local_defect"
    family_weight: float = 1.0
    subtype_weight: float = 1.0
    allowed_slot_types: list[str] = Field(default_factory=list)
    max_changed_lines: int = 1
    max_changed_slots: int = 1
    fault_mechanism: str = Field(default="", description="Selected realistic fault mechanism")
    text: str


# ---------------------------------------------------------------------------
# Fault mechanism catalog — maps statement_pattern → plausible mechanisms
# ---------------------------------------------------------------------------

_FAULT_MECHANISMS: dict[str, list[str]] = {
    "if_condition": [
        "boundary_mistake: change a comparison operator (< vs <= vs == vs >) to create an off-by-one or wrong-boundary error",
        "null_check_flip: invert a null/non-null check (== null vs != null) — a common copy-paste or logic error",
        "flag_confusion: confuse two boolean flags or config options that look similar (e.g. isQueue vs isTopic, isEnabled vs isStarted)",
        "variable_confusion: swap a variable with a nearby same-type variable that serves a different purpose",
        "predicate_weakening: remove or weaken part of a compound condition so the guard becomes too permissive",
    ],
    "return": [
        "wrong_return_variable: return a nearby variable of the same type instead of the correct one — a classic confusion error",
        "wrong_default_value: return the wrong fallback value (e.g. return 0 instead of -1, return empty list instead of null)",
        "expression_substitution: return a similar but semantically wrong expression (e.g. size() instead of length, getX() instead of getY())",
    ],
    "method_call": [
        "wrong_argument: pass the wrong variable as an argument — confuse two same-type variables visible nearby",
        "argument_swap: swap the order of two arguments that have compatible types",
        "wrong_literal: pass the wrong literal constant (e.g. wrong enum value, wrong string key, wrong numeric bound)",
    ],
    "assign_method_call": [
        "wrong_argument: pass the wrong variable to the method call on the right-hand side",
        "wrong_literal: change a literal argument in the method call to a nearby but incorrect value",
    ],
    "function_call": [
        "wrong_argument: pass a wrong variable or literal as an argument to the function call",
        "argument_swap: swap two arguments of compatible types in the function call",
        "wrong_literal: change a literal constant in the function arguments",
    ],
    "assign_other": [
        "wrong_rhs_variable: assign the wrong nearby variable to the left-hand side — a same-type confusion",
        "wrong_arithmetic: introduce an off-by-one or wrong operator in the right-hand side expression",
    ],
    "assign_new_object": [
        "wrong_constructor_arg: pass a wrong argument to the constructor — confuse a nearby variable or literal",
        "wrong_literal: use the wrong capacity, size, or configuration value in the constructor",
    ],
    "assign_numeric_literal": [
        "off_by_one: change a numeric literal by +1 or -1 — classic boundary error",
        "wrong_constant: use a wrong named or numeric constant from the same domain",
    ],
    "for_loop": [
        "boundary_mistake: change the loop bound operator (< vs <= vs !=) or adjust the bound value by 1",
        "wrong_bound_variable: use a wrong variable as the loop bound — confuse length vs size vs count",
        "wrong_init_or_step: start from the wrong index or step by the wrong amount",
    ],
    "while_loop": [
        "boundary_mistake: change the termination condition operator or bound value",
        "variable_confusion: use the wrong variable in the loop condition",
    ],
    "assign_function_call": [
        "wrong_argument: pass a wrong variable to the function call on the right-hand side",
    ],
    "else_branch": [
        "wrong_action: perform the wrong action in the else branch — confuse with the if-branch logic",
    ],
    "break": [
        "missing_break: a break statement that should not be here — removing it causes fall-through",
    ],
    "continue": [
        "missing_continue: a continue statement that should not be here — removing it changes iteration logic",
    ],
    "other.condition_continuation": [
        "boundary_mistake: change a comparison in the continued condition",
        "variable_confusion: swap a variable in the continued condition with a nearby one",
    ],
    "other.counter_update": [
        "wrong_arithmetic: use wrong increment/decrement operator or value (++ vs --, +=1 vs +=2)",
    ],
}

_DEFAULT_MECHANISMS = [
    "variable_confusion: swap a variable with a nearby same-type variable that serves a different purpose",
    "wrong_literal: change a literal value to a nearby but incorrect one from the same domain",
]


def _select_fault_mechanism(pattern: str) -> str:
    """Pick a random fault mechanism appropriate for the statement pattern."""
    candidates = _FAULT_MECHANISMS.get(pattern, _DEFAULT_MECHANISMS)
    return random.choice(candidates)


def build_directive(
    template: StructuralTemplate,
    *,
    weight_table: WeightTable | None = None,
    strategy: str = "slot_local_defect",
) -> GenerationDirective:
    """Build a concise directive for one template.

    The directive now includes a *fault mechanism* that tells the LLM to
    simulate a specific kind of realistic programmer mistake, rather than
    producing a generic mutation.
    """
    family_weight = weight_table.family_weight(template.family_id) if weight_table else 1.0
    subtype_weight = weight_table.subtype_weight(template.subtype_id) if weight_table else 1.0
    slot_types = [slot.slot_type for slot in template.editable_slots]
    constraints = template.constraints

    priority = "normal"
    if family_weight > 1.2 or subtype_weight > 1.2:
        priority = "high"
    elif family_weight < 0.8 or subtype_weight < 0.8:
        priority = "low"

    pattern = template.statement_pattern or ""
    mechanism = _select_fault_mechanism(pattern)

    text = (
        f"Simulate a realistic programmer mistake in this {pattern or 'code'} statement. "
        f"Fault mechanism: {mechanism}. "
        f"Think about why a developer working on this function would make this specific error — "
        f"perhaps they confused two similar variables, misunderstood a boundary, or copied from a nearby block incorrectly. "
        f"The edit must look like a plausible human mistake, NOT a random mutation. "
        f"Family: {template.family_id}, subtype: {template.subtype_id}. "
        f"Sampling priority: {priority}. "
        f"Modify only the listed editable slots ({', '.join(slot_types) if slot_types else 'none'}), "
        f"change at most {constraints.max_changed_lines} source line(s) and {constraints.max_changed_slots} slot(s), "
        f"and preserve all forbidden regions."
    )
    if constraints.require_existing_symbols:
        text += " You MUST use only variables and symbols already visible in the function or template — do not invent identifiers."
    if constraints.require_type_compatible_substitution:
        text += " Keep substitutions type-compatible."

    return GenerationDirective(
        strategy=strategy,
        family_weight=family_weight,
        subtype_weight=subtype_weight,
        allowed_slot_types=slot_types,
        max_changed_lines=constraints.max_changed_lines,
        max_changed_slots=constraints.max_changed_slots,
        fault_mechanism=mechanism,
        text=text,
    )
