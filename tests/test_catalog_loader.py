"""Test catalog loading from YAML."""

import pytest
from pathlib import Path

from scfd_syn.catalog.loader import load_catalog
from scfd_syn.catalog.schema import TargetCatalog, CoarseFamilyDef, SubtypeDef


CATALOG_PATH = Path("configs/target_types/catalog.yaml")


@pytest.fixture
def catalog() -> TargetCatalog:
    return load_catalog(CATALOG_PATH)


class TestLoadCatalog:
    def test_loads_five_families(self, catalog):
        assert len(catalog.families) == 5

    def test_family_ids(self, catalog):
        ids = [f.family_id for f in catalog.families]
        assert ids == ["A", "B", "C", "D", "E"]

    def test_family_names(self, catalog):
        names = [f.name for f in catalog.families]
        assert "call_interface" in names
        assert "state_value_flow" in names
        assert "control_flow" in names
        assert "declaration_signature" in names
        assert "file_type_scaffold" in names

    def test_total_subtypes(self, catalog):
        assert catalog.subtype_count() == 13

    def test_all_families_enabled(self, catalog):
        assert all(f.enabled for f in catalog.families)

    def test_all_subtypes_enabled(self, catalog):
        for fam in catalog.families:
            for sub in fam.subtypes:
                assert sub.enabled, f"{sub.subtype_id} should be enabled"

    def test_subtype_ids_start_with_family(self, catalog):
        for fam in catalog.families:
            for sub in fam.subtypes:
                assert sub.subtype_id.startswith(fam.family_id), (
                    f"{sub.subtype_id} should start with {fam.family_id}"
                )

    def test_family_a_has_two_subtypes(self, catalog):
        fam_a = catalog.get_family("A")
        assert fam_a is not None
        assert len(fam_a.subtypes) == 2

    def test_family_b_has_three_subtypes(self, catalog):
        fam_b = catalog.get_family("B")
        assert fam_b is not None
        assert len(fam_b.subtypes) == 3

    def test_family_c_has_four_subtypes(self, catalog):
        fam_c = catalog.get_family("C")
        assert fam_c is not None
        assert len(fam_c.subtypes) == 4

    def test_family_d_has_two_subtypes(self, catalog):
        fam_d = catalog.get_family("D")
        assert fam_d is not None
        assert len(fam_d.subtypes) == 2

    def test_family_e_has_two_subtypes(self, catalog):
        fam_e = catalog.get_family("E")
        assert fam_e is not None
        assert len(fam_e.subtypes) == 2

    def test_get_subtype_by_id(self, catalog):
        result = catalog.get_subtype("A1")
        assert result is not None
        fam, sub = result
        assert fam.family_id == "A"
        assert sub.name == "call_statement"

    def test_get_nonexistent_family(self, catalog):
        assert catalog.get_family("Z") is None

    def test_get_nonexistent_subtype(self, catalog):
        assert catalog.get_subtype("Z99") is None

    def test_subtype_has_description(self, catalog):
        for fam in catalog.families:
            for sub in fam.subtypes:
                assert sub.description, f"{sub.subtype_id} missing description"


class TestCatalogValidation:
    def test_duplicate_family_id_raises(self, tmp_path):
        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text(
            "families:\n"
            "  - family_id: A\n    name: a\n    subtypes: []\n"
            "  - family_id: A\n    name: a2\n    subtypes: []\n"
        )
        with pytest.raises(ValueError, match="Duplicate family_id"):
            load_catalog(bad_yaml)

    def test_duplicate_subtype_id_raises(self, tmp_path):
        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text(
            "families:\n"
            "  - family_id: A\n    name: a\n    subtypes:\n"
            "      - subtype_id: A1\n        name: s1\n"
            "      - subtype_id: A1\n        name: s2\n"
        )
        with pytest.raises(ValueError, match="Duplicate subtype_id"):
            load_catalog(bad_yaml)

    def test_mismatched_prefix_raises(self, tmp_path):
        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text(
            "families:\n"
            "  - family_id: A\n    name: a\n    subtypes:\n"
            "      - subtype_id: B1\n        name: wrong\n"
        )
        with pytest.raises(ValueError, match="does not start with family prefix"):
            load_catalog(bad_yaml)
