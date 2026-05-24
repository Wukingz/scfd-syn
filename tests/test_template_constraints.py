"""Tests for structural template constraint profiles."""

from scfd_syn.schemas.template import TemplateConstraints
from scfd_syn.template.constraints import get_constraints


class TestTemplateConstraints:
    def test_required_field_names_exist(self):
        constraints = TemplateConstraints()

        assert constraints.max_changed_lines == 1
        assert constraints.max_changed_slots == 3
        assert constraints.preserve_statement_kind is True
        assert constraints.preserve_control_flow_topology is True
        assert constraints.preserve_signature_by_default is True
        assert constraints.require_existing_symbols is False
        assert constraints.require_type_compatible_substitution is True

    def test_backward_compatible_aliases(self):
        constraints = TemplateConstraints(
            preserve_signature=False,
            require_type_compatible=False,
        )

        assert constraints.preserve_signature_by_default is False
        assert constraints.require_type_compatible_substitution is False
        assert constraints.preserve_signature is False
        assert constraints.require_type_compatible is False

    def test_family_profiles_are_structure_preserving(self):
        call_constraints = get_constraints("A")
        scaffold_constraints = get_constraints("E")

        assert call_constraints.preserve_statement_kind is True
        assert call_constraints.preserve_control_flow_topology is True
        assert call_constraints.max_changed_slots == 2
        assert scaffold_constraints.require_type_compatible_substitution is False

    def test_unknown_family_gets_safe_default(self):
        constraints = get_constraints("Z")

        assert constraints.preserve_statement_kind is True
        assert constraints.max_changed_lines == 1
