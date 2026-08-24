"""Tests for final profile-aware sampling after validation quality filtering."""

from scfd_syn.policy import default_pattern_generation_policy
from scfd_syn.schemas.catalog import CatalogRef
from scfd_syn.schemas.validation import AcceptedSample
from scfd_syn.utils.io import write_jsonl
from scfd_syn.validation.finalize import finalize_samples


def test_finalize_samples_uses_profile_budgets_and_prefers_low_risk(tmp_path):
    quality_path = tmp_path / "quality_passed_samples.jsonl"
    output_dir = tmp_path / "validation"
    samples = [
        _accepted("method-high", "method_call", risk_level="high", warnings=["possible invented api: madeUp"]),
        _accepted("method-1", "method_call"),
        _accepted("method-2", "method_call"),
        _accepted("method-3", "method_call"),
        _accepted("method-4", "method_call"),
        _accepted("return-1", "return"),
        _accepted("return-2", "return"),
        _accepted("return-3", "return"),
    ]
    write_jsonl(quality_path, [sample.model_dump(mode="json") for sample in samples])
    policy = default_pattern_generation_policy()
    for pattern, entry in list(policy.entries.items()):
        policy.entries[pattern] = entry.model_copy(update={"budget": 0.0})
    policy.entries["method_call"] = policy.entry_for("method_call").model_copy(update={"budget": 0.8})
    policy.entries["return"] = policy.entry_for("return").model_copy(update={"budget": 0.2})

    selected, summary, paths = finalize_samples(
        quality_path,
        output_dir,
        pattern_policy=policy,
        target_count=5,
        allow_uncompiled=True,
    )

    selected_ids = {sample.sample_id for sample in selected}
    assert len(selected) == 5
    assert summary["distribution_finalized"] is True
    assert summary["final_pattern_distribution"] == {"method_call": 4, "return": 1}
    assert "method-high" not in selected_ids
    assert paths["accepted"].exists()
    assert paths["summary"].exists()


def test_finalize_samples_max_risk_excludes_high_risk_and_reports_shortage(tmp_path):
    quality_path = tmp_path / "quality_passed_samples.jsonl"
    output_dir = tmp_path / "validation"
    samples = [
        _accepted("method-high-1", "method_call", risk_level="high", warnings=["possible invented api: madeUp"]),
        _accepted("method-high-2", "method_call", risk_level="high", warnings=["possible invented api: madeUp2"]),
        _accepted("method-low-1", "method_call"),
        _accepted("return-low-1", "return"),
    ]
    write_jsonl(quality_path, [sample.model_dump(mode="json") for sample in samples])
    policy = default_pattern_generation_policy()
    for pattern, entry in list(policy.entries.items()):
        policy.entries[pattern] = entry.model_copy(update={"budget": 0.0})
    policy.entries["method_call"] = policy.entry_for("method_call").model_copy(update={"budget": 0.8})
    policy.entries["return"] = policy.entry_for("return").model_copy(update={"budget": 0.2})

    selected, summary, _paths = finalize_samples(
        quality_path,
        output_dir,
        pattern_policy=policy,
        target_count=4,
        max_risk="low",
        allow_uncompiled=True,
    )

    assert len(selected) == 2
    assert {sample.risk_level for sample in selected} == {"low"}
    assert summary["max_risk"] == "low"
    assert summary["risk_filter_shortage"] == 2
    assert summary["pattern_shortage"]["method_call"]["available"] == 1
    assert summary["pattern_shortage"]["method_call"]["shortage"] > 0


def test_finalize_samples_reports_pattern_shortage(tmp_path):
    quality_path = tmp_path / "quality_passed_samples.jsonl"
    output_dir = tmp_path / "validation"
    samples = [
        _accepted("method-1", "method_call"),
        _accepted("return-1", "return"),
        _accepted("return-2", "return"),
    ]
    write_jsonl(quality_path, [sample.model_dump(mode="json") for sample in samples])
    policy = default_pattern_generation_policy()
    for pattern, entry in list(policy.entries.items()):
        policy.entries[pattern] = entry.model_copy(update={"budget": 0.0})
    policy.entries["method_call"] = policy.entry_for("method_call").model_copy(update={"budget": 0.8})
    policy.entries["return"] = policy.entry_for("return").model_copy(update={"budget": 0.2})

    _selected, summary, _paths = finalize_samples(
        quality_path,
        output_dir,
        pattern_policy=policy,
        target_count=5,
        allow_uncompiled=True,
    )

    shortage = summary["pattern_shortage"]["method_call"]
    assert shortage["target"] >= 3
    assert shortage["available"] == 1
    assert shortage["shortage"] >= 2


def _accepted(
    sample_id: str,
    pattern: str,
    *,
    risk_level: str = "low",
    warnings: list[str] | None = None,
) -> AcceptedSample:
    return AcceptedSample(
        sample_id=sample_id,
        catalog_ref=CatalogRef(family="B", subtype="B1"),
        original_file="Foo.java",
        original_line_number=10,
        edited_line="x = z;",
        edited_function="void f() {\n  x = z;\n}",
        statement_pattern=pattern,
        risk_level=risk_level,
        validation_warnings=warnings or [],
    )
