"""Tests for single-round orchestration and cached artifacts."""

import json
from pathlib import Path

from scfd_syn.orchestration.round_runner import RoundRunnerConfig, run_round


def test_round_runner_resumes_cached_stages_and_runs_feedback():
    root = Path("artifacts/test_stage10_round")
    config_dir = root / "configs"
    catalog_file = config_dir / "target_types" / "catalog.yaml"
    catalog_file.parent.mkdir(parents=True, exist_ok=True)
    catalog_file.write_text(
        """
families:
  - family_id: "A"
    name: "call_interface"
    subtypes:
      - subtype_id: "A1"
        name: "call_statement"
        eligible_statement_kinds: ["expression_statement"]
        eligible_node_patterns: ["method_invocation"]
""",
        encoding="utf-8",
    )

    artifacts = root / "artifacts"
    for stage, filename in [
        ("candidates", "candidates.jsonl"),
        ("templates", "templates.jsonl"),
        ("generation", "generated_samples.jsonl"),
    ]:
        path = artifacts / stage / "round_910" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")

    validation_dir = artifacts / "validation" / "round_910"
    validation_dir.mkdir(parents=True, exist_ok=True)
    (validation_dir / "validation_reports.jsonl").write_text("{}\n", encoding="utf-8")
    (validation_dir / "accepted_samples.jsonl").write_text("{}\n", encoding="utf-8")
    (validation_dir / "rejected_samples.jsonl").write_text("", encoding="utf-8")

    training_dir = artifacts / "training" / "round_910"
    training_dir.mkdir(parents=True, exist_ok=True)
    (training_dir / "training_summary.json").write_text(json.dumps({"training_windows": 1}), encoding="utf-8")
    pred_dir = training_dir / "predictor"
    pred_dir.mkdir(parents=True, exist_ok=True)
    (pred_dir / "validation_predictions.jsonl").write_text(
        json.dumps({"file_path": "A.java", "line_number": 1, "true_label": 1, "score": 0.2, "family_id": "A", "subtype_id": "A1"}) + "\n",
        encoding="utf-8",
    )

    summary = run_round(
        RoundRunnerConfig(
            round_index=910,
            artifacts_root=artifacts,
            output_dir=artifacts / "rounds",
            config_dir=config_dir,
            catalog_file=catalog_file,
            normalized_dir=root / "normalized",
            ast_cache_dir=root / "ast",
            resume=True,
        )
    )

    assert summary.candidates_selected == 1
    assert summary.samples_generated == 1
    assert summary.samples_accepted == 1
    assert (artifacts / "feedback" / "round_910" / "next_round_weights.yaml").exists()
    assert (artifacts / "rounds" / "round_910" / "round_summary.json").exists()
