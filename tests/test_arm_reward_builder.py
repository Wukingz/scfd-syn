"""Tests for arm reward artifact construction."""

import json
from pathlib import Path

from scfd_syn.feedback.arm_reward_builder import build_arm_rewards_from_artifacts
from scfd_syn.schemas.catalog import CatalogRef
from scfd_syn.schemas.validation import AcceptedSample


def test_build_arm_rewards_from_metrics():
    root = Path("artifacts/test_arm_reward_builder")
    root.mkdir(parents=True, exist_ok=True)
    accepted = AcceptedSample(
        sample_id="s1",
        catalog_ref=CatalogRef(family="A", subtype="A1"),
        original_file="Foo.java",
        original_line_number=1,
        edited_line="x();",
        edited_function="void f(){x();}",
        statement_pattern="method_call",
        site_family="A",
        edit_family="M3",
        operator_id="M3.argument_substitution",
    )
    accepted_path = root / "accepted.jsonl"
    reports_path = root / "reports.jsonl"
    baseline_path = root / "baseline.json"
    full_path = root / "full.json"
    output_path = root / "arm_rewards.jsonl"
    accepted_path.write_text(json.dumps(accepted.model_dump(mode="json")) + "\n", encoding="utf-8")
    reports_path.write_text(json.dumps({
        "accepted": True,
        "statement_pattern": "method_call",
        "edit_family": "M3",
        "operator_id": "M3.argument_substitution",
    }) + "\n", encoding="utf-8")
    baseline_path.write_text(json.dumps({"valid_auc": 0.7, "pr_auc": 0.2}), encoding="utf-8")
    full_path.write_text(json.dumps({"valid_auc": 0.8, "pr_auc": 0.25, "cross_release_auc": 0.6}), encoding="utf-8")

    records, status = build_arm_rewards_from_artifacts(
        accepted_samples_path=accepted_path,
        validation_reports_path=reports_path,
        baseline_metrics_path=baseline_path,
        full_metrics_path=full_path,
        output_path=output_path,
    )

    assert status == "ok"
    assert records[0]["arm"] == "method_call|M3|M3.argument_substitution"
    assert records[0]["delta_valid_auc"] > 0
    assert output_path.exists()


def test_build_arm_rewards_missing_metrics_fallback():
    root = Path("artifacts/test_arm_reward_builder_missing")
    root.mkdir(parents=True, exist_ok=True)
    accepted_path = root / "accepted.jsonl"
    output_path = root / "arm_rewards.jsonl"
    accepted_path.write_text("", encoding="utf-8")

    records, status = build_arm_rewards_from_artifacts(
        accepted_samples_path=accepted_path,
        output_path=output_path,
    )

    assert records == []
    assert status == "missing_or_failed"
    assert output_path.exists()
