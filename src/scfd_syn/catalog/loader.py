"""Load the target type catalog from YAML into typed objects."""

from __future__ import annotations

import logging
from pathlib import Path

from scfd_syn.catalog.schema import CoarseFamilyDef, SubtypeDef, TargetCatalog
from scfd_syn.utils.io import read_yaml

logger = logging.getLogger("scfd_syn.catalog")

DEFAULT_CATALOG_PATH = Path("configs/target_types/catalog.yaml")


def load_catalog(path: Path | None = None) -> TargetCatalog:
    """Load and validate the target type catalog from a YAML file."""
    path = path or DEFAULT_CATALOG_PATH
    raw = read_yaml(path)

    families_raw = raw.get("families", [])
    families: list[CoarseFamilyDef] = []

    for fam_raw in families_raw:
        subtypes_raw = fam_raw.get("subtypes", [])
        subtypes = [SubtypeDef(**s) for s in subtypes_raw]
        fam = CoarseFamilyDef(
            family_id=fam_raw["family_id"],
            name=fam_raw["name"],
            description=fam_raw.get("description", ""),
            enabled=fam_raw.get("enabled", True),
            subtypes=subtypes,
        )
        families.append(fam)

    catalog = TargetCatalog(families=families)
    _validate_catalog(catalog)
    logger.info(
        "Loaded catalog: %d families, %d subtypes (%d enabled)",
        len(catalog.families),
        catalog.subtype_count(),
        catalog.enabled_subtype_count(),
    )
    return catalog


def _validate_catalog(catalog: TargetCatalog) -> None:
    """Check for duplicate IDs and other structural issues."""
    family_ids: set[str] = set()
    subtype_ids: set[str] = set()

    for fam in catalog.families:
        if fam.family_id in family_ids:
            raise ValueError(f"Duplicate family_id: {fam.family_id}")
        family_ids.add(fam.family_id)

        for sub in fam.subtypes:
            if sub.subtype_id in subtype_ids:
                raise ValueError(f"Duplicate subtype_id: {sub.subtype_id}")
            subtype_ids.add(sub.subtype_id)

            if not sub.subtype_id.startswith(fam.family_id):
                raise ValueError(
                    f"Subtype {sub.subtype_id} does not start with family prefix {fam.family_id}"
                )
