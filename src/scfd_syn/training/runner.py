"""Training integration runner for augmented line-level predictor data."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from scfd_syn.schemas.validation import AcceptedSample
from scfd_syn.schemas.project_context import BuildStatus
from scfd_syn.training.cropper import WindowCropConfig, crop_windows
from scfd_syn.training.exporters import export_augmented_release_csv, normalized_file_to_reference_rows
from scfd_syn.training.placement import PlacementConfig, build_placed_release_csv, write_add_only_placement_artifacts
from scfd_syn.training.predictor_adapter import PredictorAdapter, PredictorAdapterConfig, PredictorRunResult
from scfd_syn.utils.io import read_jsonl, write_json


class TrainingRunConfig(BaseModel):
    release: str
    project: str
    normalized_release_dir: Path
    accepted_samples_path: Path
    output_dir: Path
    reference_root: Path | None = None
    window: WindowCropConfig = Field(default_factory=WindowCropConfig)
    invoke_predictor: bool = False
    max_synthetic_files: int | None = Field(
        default=None,
        description="Cap on synthetic files injected into training. "
        "None = inject all accepted samples. Set to e.g. 50 or 80 to "
        "control injection ratio.",
    )
    placement_mode: str = Field(default="add_only")
    inplace_target: int | None = None
    add_target: int | None = None
    max_inplace_per_file: int = 1
    max_add_per_file: int = 1
    min_realism_score: int = 4
    max_risk: str | None = "low"
    require_effective_change: bool = True
    allow_uncompiled: bool = False


def build_augmented_release(config: TrainingRunConfig) -> tuple[Path, list, dict[str, Any]]:
    accepted = [AcceptedSample(**rec) for rec in read_jsonl(config.accepted_samples_path)]
    if not config.allow_uncompiled:
        unqualified = [
            sample.sample_id for sample in accepted
            if sample.build_evidence is None or sample.build_evidence.status != BuildStatus.BUILD_PASS
        ]
        if unqualified:
            raise ValueError(
                "formal training integration requires BUILD_PASS evidence for every sample; "
                f"unqualified={len(unqualified)} first={unqualified[:5]}"
            )
    file_records = {rec["file_path"]: rec for rec in read_jsonl(config.normalized_release_dir / "files.jsonl")}
    windows = crop_windows(accepted, file_records, config=config.window)

    baseline_rows: list[dict] = []
    for rec in file_records.values():
        baseline_rows.extend(normalized_file_to_reference_rows(rec))

    csv_path = config.output_dir / "augmented_release" / f"{config.release}.csv"
    if config.placement_mode == "add_only":
        export_augmented_release_csv(
            windows, csv_path,
            baseline_rows=baseline_rows,
            max_synthetic_files=config.max_synthetic_files,
        )
        placement_summary = write_add_only_placement_artifacts(
            windows,
            baseline_rows,
            config.output_dir,
            selected_count=config.max_synthetic_files,
        )
        placement_summary["csv_path"] = str(csv_path)
    else:
        placement = build_placed_release_csv(
            windows,
            baseline_rows,
            csv_path,
            config.output_dir,
            config=PlacementConfig(
                mode=config.placement_mode,  # type: ignore[arg-type]
                inplace_target=config.inplace_target,
                add_target=config.add_target,
                max_inplace_per_file=config.max_inplace_per_file,
                max_add_per_file=config.max_add_per_file,
                min_realism_score=config.min_realism_score,
                max_risk=config.max_risk,
                require_effective_change=config.require_effective_change,
            ),
        )
        placement_summary = placement.summary
    summary = {
        "release": config.release,
        "project": config.project,
        "accepted_samples": len(accepted),
        "training_windows": len(windows),
        "baseline_rows": len(baseline_rows),
        "csv_path": str(csv_path),
        "placement": placement_summary,
        "project_context_build_gate": not config.allow_uncompiled,
        "non_formal_legacy_mode": config.allow_uncompiled,
    }
    write_json(config.output_dir / "training_summary.json", summary)
    return csv_path, windows, summary


def run_training(config: TrainingRunConfig) -> dict[str, Any]:
    csv_path, windows, summary = build_augmented_release(config)
    result: PredictorRunResult | None = None
    if config.invoke_predictor:
        if config.reference_root is None:
            raise ValueError("reference_root is required when invoke_predictor=True")
        adapter_cfg = PredictorAdapterConfig(
            reference_root=config.reference_root,
            dataset_name=config.project,
            augmented_data_dir=csv_path.parent,
            output_dir=config.output_dir / "predictor",
        )
        result = PredictorAdapter(adapter_cfg).train()
        summary["predictor"] = result.model_dump(mode="json")
        write_json(config.output_dir / "training_summary.json", summary)
    return summary
