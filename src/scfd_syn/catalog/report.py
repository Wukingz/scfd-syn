"""Coverage reporting for catalog matching results."""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from pathlib import Path

from scfd_syn.catalog.schema import LineMatchResult, TargetCatalog
from scfd_syn.utils.io import write_json

logger = logging.getLogger("scfd_syn.catalog")


class CoverageReport:
    """Aggregated coverage statistics from matching a set of lines."""

    def __init__(self, catalog: TargetCatalog) -> None:
        self.catalog = catalog
        self.total_lines = 0
        self.matched_lines = 0
        self.unmatched_lines = 0

        self.family_counts: Counter[str] = Counter()
        self.subtype_counts: Counter[str] = Counter()
        self.unmatched_stmt_kinds: Counter[str] = Counter()
        self.unmatched_parent_types: Counter[str] = Counter()
        self.unmatched_examples: list[dict] = []

        self._family_names: dict[str, str] = {}
        self._subtype_names: dict[str, str] = {}
        for fam in catalog.families:
            self._family_names[fam.family_id] = fam.name
            for sub in fam.subtypes:
                self._subtype_names[sub.subtype_id] = sub.name

    def add_result(self, result: LineMatchResult) -> None:
        self.total_lines += 1
        if result.is_matched:
            self.matched_lines += 1
            for m in result.matched_subtypes():
                self.family_counts[m.family_id] += 1
                self.subtype_counts[m.subtype_id] += 1
        else:
            self.unmatched_lines += 1
            if result.statement_kind:
                self.unmatched_stmt_kinds[result.statement_kind] += 1
            if result.parent_node_type:
                self.unmatched_parent_types[result.parent_node_type] += 1
            if len(self.unmatched_examples) < 200:
                self.unmatched_examples.append({
                    "file_path": result.file_path,
                    "line": result.original_line_number,
                    "statement_kind": result.statement_kind,
                    "parent_node_type": result.parent_node_type,
                    "role_in_parent": result.role_in_parent,
                    "covering_node_type": result.covering_node_type,
                })

    def add_results(self, results: list[LineMatchResult]) -> None:
        for r in results:
            self.add_result(r)

    def coverage_rate(self) -> float:
        if self.total_lines == 0:
            return 0.0
        return self.matched_lines / self.total_lines

    def to_coverage_dict(self) -> dict:
        per_family = []
        for fam in self.catalog.families:
            count = self.family_counts.get(fam.family_id, 0)
            per_family.append({
                "family_id": fam.family_id,
                "name": fam.name,
                "matched_lines": count,
                "subtypes": [
                    {
                        "subtype_id": sub.subtype_id,
                        "name": sub.name,
                        "matched_lines": self.subtype_counts.get(sub.subtype_id, 0),
                    }
                    for sub in fam.subtypes
                ],
            })

        return {
            "total_lines": self.total_lines,
            "matched_lines": self.matched_lines,
            "unmatched_lines": self.unmatched_lines,
            "coverage_rate": round(self.coverage_rate(), 4),
            "per_family": per_family,
        }

    def to_unmatched_dict(self) -> dict:
        return {
            "unmatched_lines": self.unmatched_lines,
            "by_statement_kind": dict(self.unmatched_stmt_kinds.most_common()),
            "by_parent_type": dict(self.unmatched_parent_types.most_common()),
            "examples": self.unmatched_examples[:50],
        }

    def export(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json(output_dir / "catalog_coverage.json", self.to_coverage_dict())
        write_json(output_dir / "unmatched_structures.json", self.to_unmatched_dict())
        logger.info(
            "Coverage report: %d/%d lines matched (%.1f%%), exported to %s",
            self.matched_lines,
            self.total_lines,
            self.coverage_rate() * 100,
            output_dir,
        )

    def summary_text(self) -> str:
        lines = [
            f"Coverage: {self.matched_lines}/{self.total_lines} ({self.coverage_rate()*100:.1f}%)",
            "",
            "Per family:",
        ]
        for fam in self.catalog.families:
            c = self.family_counts.get(fam.family_id, 0)
            lines.append(f"  {fam.family_id} {fam.name}: {c}")
            for sub in fam.subtypes:
                sc = self.subtype_counts.get(sub.subtype_id, 0)
                lines.append(f"    {sub.subtype_id} {sub.name}: {sc}")
        if self.unmatched_stmt_kinds:
            lines.append("")
            lines.append("Top unmatched statement kinds:")
            for kind, cnt in self.unmatched_stmt_kinds.most_common(10):
                lines.append(f"  {kind}: {cnt}")
        return "\n".join(lines)
