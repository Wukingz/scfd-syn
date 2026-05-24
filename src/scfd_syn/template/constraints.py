"""Default constraint profiles per family/subtype.

Each subtype can define its own constraint profile.  These are read
by the generator and validation layers to enforce structural invariants.
"""

from __future__ import annotations

from scfd_syn.schemas.template import TemplateConstraints

CALL_INTERFACE_CONSTRAINTS = TemplateConstraints(
    max_changed_lines=1,
    max_changed_slots=2,
    preserve_statement_kind=True,
    preserve_control_flow_topology=True,
    preserve_signature_by_default=True,
    require_existing_symbols=False,
    require_type_compatible_substitution=True,
)

STATE_VALUE_CONSTRAINTS = TemplateConstraints(
    max_changed_lines=1,
    max_changed_slots=2,
    preserve_statement_kind=True,
    preserve_control_flow_topology=True,
    preserve_signature_by_default=True,
    require_existing_symbols=False,
    require_type_compatible_substitution=True,
)

CONTROL_FLOW_CONSTRAINTS = TemplateConstraints(
    max_changed_lines=1,
    max_changed_slots=2,
    preserve_statement_kind=True,
    preserve_control_flow_topology=True,
    preserve_signature_by_default=True,
    require_existing_symbols=False,
    require_type_compatible_substitution=True,
)

DECLARATION_CONSTRAINTS = TemplateConstraints(
    max_changed_lines=1,
    max_changed_slots=1,
    preserve_statement_kind=True,
    preserve_control_flow_topology=True,
    preserve_signature_by_default=True,
    require_existing_symbols=False,
    require_type_compatible_substitution=True,
)

SCAFFOLD_CONSTRAINTS = TemplateConstraints(
    max_changed_lines=1,
    max_changed_slots=1,
    preserve_statement_kind=True,
    preserve_control_flow_topology=True,
    preserve_signature_by_default=True,
    require_existing_symbols=False,
    require_type_compatible_substitution=False,
)

FAMILY_CONSTRAINTS: dict[str, TemplateConstraints] = {
    "A": CALL_INTERFACE_CONSTRAINTS,
    "B": STATE_VALUE_CONSTRAINTS,
    "C": CONTROL_FLOW_CONSTRAINTS,
    "D": DECLARATION_CONSTRAINTS,
    "E": SCAFFOLD_CONSTRAINTS,
}


def get_constraints(family_id: str) -> TemplateConstraints:
    """Return the constraint profile for a family, or a safe default."""
    return FAMILY_CONSTRAINTS.get(family_id, TemplateConstraints())
