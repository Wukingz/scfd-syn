"""Tests for the validation orchestrator."""

import json
from pathlib import Path

from scfd_syn.validation.orchestrator import validate_from_artifacts, validate_sample, validate_samples
from scfd_syn.validation.dedup import DedupState
from scfd_syn.validation.distribution import DistributionController, validate_distributional_plausibility
from scfd_syn.policy import default_pattern_generation_policy

from tests.test_validation_helpers import make_generated_sample, make_mapping, make_validation_template


class TestValidationPipeline:
    def test_accepts_sample_and_builds_training_ready_record(self):
        template = make_validation_template()
        report, accepted = validate_sample(make_generated_sample(), template, make_mapping(), DedupState())

        assert report.accepted is True
        assert report.failed_stage is None
        assert accepted is not None
        assert accepted.original_line_number == 10
        assert accepted.filtered_line_number == 7
        assert accepted.aligned_line_labels == [1]

    def test_rejects_with_failed_stage(self):
        template = make_validation_template()
        sample = make_generated_sample(edited_function=None)
        report, accepted = validate_sample(sample, template, make_mapping(), DedupState())

        assert report.accepted is False
        assert report.failed_stage == "syntax"
        assert report.rejection_reason == "missing edited_function"
        assert accepted is None

    def test_validate_samples_rejects_missing_template(self):
        reports, accepted, summary = validate_samples([make_generated_sample()], {}, make_mapping())

        assert accepted == []
        assert reports[0].rejection_reason == "template not found"
        assert summary["rejected"] == 1

    def test_distribution_gate_rejects_artifact_pattern(self):
        template = make_validation_template()
        template.statement_pattern = "other.generated_artifact"
        sample = make_generated_sample()
        sample.statement_pattern = "other.generated_artifact"

        report, accepted = validate_sample(
            sample,
            template,
            make_mapping(),
            DedupState(),
            pattern_policy=default_pattern_generation_policy(),
        )

        assert accepted is None
        assert report.failed_stage == "plausibility"
        assert "artifact" in report.rejection_reason

    def test_validate_from_artifacts_enables_distribution_gate(self):
        template = make_validation_template()
        template.statement_pattern = "other.generated_artifact"
        sample = make_generated_sample(statement_pattern="other.generated_artifact")

        root = Path("artifacts/test_v2_validation_from_artifacts")
        root.mkdir(parents=True, exist_ok=True)
        samples_path = root / "samples.jsonl"
        templates_path = root / "templates.jsonl"
        output_dir = root / "validation"
        samples_path.write_text(json.dumps(sample.model_dump(mode="json")) + "\n", encoding="utf-8")
        templates_path.write_text(json.dumps(template.model_dump(mode="json")) + "\n", encoding="utf-8")

        _reports, accepted, summary, _paths = validate_from_artifacts(
            samples_path,
            templates_path,
            output_dir,
            make_mapping(),
            pattern_policy=default_pattern_generation_policy(),
        )

        assert accepted == []
        assert summary["rejected"] == 1
        assert "policy_tier_distribution" in summary
        assert (output_dir / "quality_passed_samples.jsonl").exists()
        assert (output_dir / "quality_failed_samples.jsonl").exists()

    def test_distribution_quota_is_warning_not_hard_reject(self):
        template = make_validation_template()
        template.statement_pattern = "if_condition"
        sample = make_generated_sample(statement_pattern="if_condition")
        policy = default_pattern_generation_policy()
        controller = DistributionController(policy)
        controller.total_seen = 10
        controller.counts["if_condition"] = 10

        result = validate_distributional_plausibility(sample, template, policy, controller)

        assert result.passed is True
        assert result.details["quota_reason"] == "pattern quota exceeded"
        assert result.details["warnings"] == ["pattern quota exceeded"]

    def test_validation_report_and_accepted_sample_keep_v2_metadata(self):
        template = make_validation_template()
        template.statement_pattern = "method_call"
        template.policy_tier = "priority"
        template.site_family = "A"
        template.edit_family = "M3"
        template.operator_id = "M3.argument_substitution"
        sample = make_generated_sample(
            statement_pattern="method_call",
            site_family="A",
            edit_family="M3",
            operator_id="M3.argument_substitution",
        )

        report, accepted = validate_sample(sample, template, make_mapping(), DedupState())

        assert report.statement_pattern == "method_call"
        assert report.site_family == "A"
        assert report.operator_id == "M3.argument_substitution"
        assert accepted is not None
        assert accepted.site_family == "A"
        assert accepted.edit_family == "M3"
