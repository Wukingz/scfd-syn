"""Stage 6 public API for structural template extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from scfd_syn.schemas.candidate import CandidateLocation
from scfd_syn.schemas.template import StructuralTemplate
from scfd_syn.template.extractor import extract_templates, extraction_summary
from scfd_syn.utils.io import read_jsonl, write_json, write_jsonl


def load_candidates(path: Path) -> list[CandidateLocation]:
    """Load CandidateLocation records from a JSONL artifact."""
    return [CandidateLocation(**record) for record in read_jsonl(path)]


def build_templates_from_candidates(candidates: list[CandidateLocation]) -> list[StructuralTemplate]:
    """Convert selected candidates into StructuralTemplate records."""
    return extract_templates(candidates)


def export_templates(
    templates: list[StructuralTemplate],
    output_dir: Path,
) -> dict[str, Path]:
    """Write template artifacts for one round."""
    output_dir.mkdir(parents=True, exist_ok=True)

    template_records = [_dump_model(t) for t in templates]
    failed_records = [_dump_model(t) for t in templates if not t.extraction_success]
    summary = extraction_summary(templates)

    paths = {
        "templates": write_jsonl(output_dir / "templates.jsonl", template_records),
        "summary": write_json(output_dir / "template_summary.json", summary),
        "failures": write_jsonl(output_dir / "template_failures.jsonl", failed_records),
    }
    return paths


def build_and_export_templates(
    candidates_path: Path,
    output_dir: Path,
    *,
    limit: int | None = None,
) -> tuple[list[StructuralTemplate], dict[str, Any], dict[str, Path]]:
    """Load candidate artifacts, extract templates, and export stage outputs."""
    candidates = load_candidates(candidates_path)
    if limit is not None:
        candidates = candidates[:limit]
    templates = build_templates_from_candidates(candidates)
    paths = export_templates(templates, output_dir)
    return templates, extraction_summary(templates), paths


def _dump_model(model: Any) -> dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump(mode="json", by_alias=False)
    return model.dict()
