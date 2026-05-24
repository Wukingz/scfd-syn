"""Tests for generation directive construction."""

from scfd_syn.candidate.weights import WeightTable
from scfd_syn.generation.directive_builder import build_directive

from tests.test_generation_helpers import make_template


class TestDirectiveBuilder:
    def test_builds_slot_local_directive(self):
        template = make_template()
        directive = build_directive(template, strategy="slot_local_defect")

        assert directive.strategy == "slot_local_defect"
        assert directive.allowed_slot_types == ["rhs_expr"]
        assert directive.max_changed_lines == 1
        assert "Family: B" in directive.text
        assert "subtype: B1" in directive.text
        assert "Fault mechanism:" in directive.text

    def test_uses_weight_priority(self):
        template = make_template()
        weights = WeightTable({"B": 1.5}, {"B1": 1.0})
        directive = build_directive(template, weight_table=weights)

        assert directive.family_weight == 1.5
        assert "Sampling priority: high" in directive.text
