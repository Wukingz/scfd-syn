"""Test structural constraints of the two-level family/subtype hierarchy."""

import pytest
from pathlib import Path

from scfd_syn.catalog.loader import load_catalog
from scfd_syn.catalog.schema import TargetCatalog


CATALOG_PATH = Path("configs/target_types/catalog.yaml")


@pytest.fixture
def catalog() -> TargetCatalog:
    return load_catalog(CATALOG_PATH)


class TestHierarchyStructure:
    def test_every_subtype_belongs_to_exactly_one_family(self, catalog):
        seen: dict[str, str] = {}
        for fam in catalog.families:
            for sub in fam.subtypes:
                assert sub.subtype_id not in seen, (
                    f"{sub.subtype_id} appears in both {seen[sub.subtype_id]} and {fam.family_id}"
                )
                seen[sub.subtype_id] = fam.family_id

    def test_no_empty_families(self, catalog):
        for fam in catalog.families:
            assert len(fam.subtypes) >= 1, f"Family {fam.family_id} has no subtypes"

    def test_family_ids_are_single_letters(self, catalog):
        for fam in catalog.families:
            assert len(fam.family_id) == 1 and fam.family_id.isalpha()

    def test_subtype_ids_follow_convention(self, catalog):
        for fam in catalog.families:
            for sub in fam.subtypes:
                assert len(sub.subtype_id) >= 2
                assert sub.subtype_id[0] == fam.family_id
                assert sub.subtype_id[1:].isdigit()


class TestSubtypeRules:
    def test_every_enabled_subtype_has_at_least_one_rule(self, catalog):
        for fam in catalog.families:
            for sub in fam.enabled_subtypes():
                has_rule = (
                    sub.eligible_statement_kinds
                    or sub.eligible_parent_types
                    or sub.eligible_roles
                    or sub.eligible_node_patterns
                )
                assert has_rule, (
                    f"{sub.subtype_id} ({sub.name}) has no matching rules"
                )

    def test_statement_kinds_are_valid_tree_sitter_types(self, catalog):
        valid_stmt_kinds = {
            "expression_statement", "local_variable_declaration",
            "return_statement", "throw_statement",
            "if_statement", "while_statement", "for_statement",
            "enhanced_for_statement", "do_statement",
            "break_statement", "continue_statement",
            "switch_expression", "switch_statement",
            "try_statement", "try_with_resources_statement",
            "synchronized_statement", "assert_statement",
            "block",
        }
        for fam in catalog.families:
            for sub in fam.subtypes:
                for kind in sub.eligible_statement_kinds:
                    assert kind in valid_stmt_kinds, (
                        f"{sub.subtype_id} has unknown statement kind: {kind}"
                    )


class TestFamilyCoverage:
    def test_call_interface_covers_method_invocation(self, catalog):
        fam_a = catalog.get_family("A")
        all_patterns = []
        for sub in fam_a.subtypes:
            all_patterns.extend(sub.eligible_node_patterns)
        assert "method_invocation" in all_patterns

    def test_state_value_flow_covers_assignment(self, catalog):
        fam_b = catalog.get_family("B")
        all_patterns = []
        for sub in fam_b.subtypes:
            all_patterns.extend(sub.eligible_node_patterns)
        assert "assignment_expression" in all_patterns

    def test_control_flow_covers_if(self, catalog):
        fam_c = catalog.get_family("C")
        all_stmt_kinds = []
        for sub in fam_c.subtypes:
            all_stmt_kinds.extend(sub.eligible_statement_kinds)
        assert "if_statement" in all_stmt_kinds

    def test_declaration_covers_method_declaration(self, catalog):
        fam_d = catalog.get_family("D")
        all_patterns = []
        for sub in fam_d.subtypes:
            all_patterns.extend(sub.eligible_node_patterns)
        assert "method_declaration" in all_patterns

    def test_scaffold_covers_import(self, catalog):
        fam_e = catalog.get_family("E")
        all_patterns = []
        for sub in fam_e.subtypes:
            all_patterns.extend(sub.eligible_node_patterns)
        assert "import_declaration" in all_patterns
