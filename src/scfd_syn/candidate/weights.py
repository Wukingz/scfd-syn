"""Family and subtype weight management for candidate scoring.

Weights are read from a YAML file or defaulted to 1.0.  This module
only *reads* weights — feedback-driven updates are a later stage.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from scfd_syn.catalog.schema import TargetCatalog
from scfd_syn.utils.io import read_yaml, write_yaml

logger = logging.getLogger("scfd_syn.candidate")

DEFAULT_FAMILY_WEIGHT = 1.0
DEFAULT_SUBTYPE_WEIGHT = 1.0


class WeightTable:
    """Two-level weight lookup for families and subtypes."""

    def __init__(
        self,
        family_weights: dict[str, float] | None = None,
        subtype_weights: dict[str, float] | None = None,
    ) -> None:
        self._family: dict[str, float] = dict(family_weights or {})
        self._subtype: dict[str, float] = dict(subtype_weights or {})

    def family_weight(self, family_id: str) -> float:
        return self._family.get(family_id, DEFAULT_FAMILY_WEIGHT)

    def subtype_weight(self, subtype_id: str) -> float:
        return self._subtype.get(subtype_id, DEFAULT_SUBTYPE_WEIGHT)

    def set_family_weight(self, family_id: str, w: float) -> None:
        self._family[family_id] = w

    def set_subtype_weight(self, subtype_id: str, w: float) -> None:
        self._subtype[subtype_id] = w

    @property
    def family_ids(self) -> list[str]:
        return sorted(self._family.keys())

    @property
    def subtype_ids(self) -> list[str]:
        return sorted(self._subtype.keys())

    def to_dict(self) -> dict[str, Any]:
        return {
            "family_weights": dict(self._family),
            "subtype_weights": dict(self._subtype),
        }


def default_weights(catalog: TargetCatalog) -> WeightTable:
    """Build a WeightTable with 1.0 for every enabled family/subtype."""
    fw: dict[str, float] = {}
    sw: dict[str, float] = {}
    for fam in catalog.enabled_families():
        fw[fam.family_id] = DEFAULT_FAMILY_WEIGHT
        for sub in fam.enabled_subtypes():
            sw[sub.subtype_id] = DEFAULT_SUBTYPE_WEIGHT
    return WeightTable(fw, sw)


def load_weights(path: Path, catalog: TargetCatalog) -> WeightTable:
    """Load weights from YAML, falling back to defaults for missing entries."""
    table = default_weights(catalog)
    if not path.exists():
        logger.info("No weight file at %s, using defaults", path)
        return table
    raw = read_yaml(path)
    if not isinstance(raw, dict):
        return table
    for fid, w in raw.get("family_weights", {}).items():
        table.set_family_weight(fid, float(w))
    for sid, w in raw.get("subtype_weights", {}).items():
        table.set_subtype_weight(sid, float(w))
    logger.info("Loaded weights from %s", path)
    return table


def save_weights(table: WeightTable, path: Path) -> Path:
    """Persist a WeightTable to YAML."""
    return write_yaml(path, table.to_dict())
