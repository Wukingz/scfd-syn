"""Test that all core schemas can be instantiated with minimal and full arguments."""

from datetime import datetime, timezone
from pathlib import Path

import pytest

from scfd_syn.schemas.base import ProjectPaths, RunConfig, StageName, StageResult
from scfd_syn.schemas.catalog import CatalogRef, SubtypeRef
from scfd_syn.schemas.candidate import CandidateLocation
from scfd_syn.schemas.template import EditableSlot, ForbiddenRegion, StructuralTemplate
from scfd_syn.schemas.generation import GenerationRequest, GeneratedSample
from scfd_syn.schemas.validation import AcceptedSample, ValidationPass, ValidationPassResult, ValidationReport
from scfd_syn.schemas.training import PredictorResult, TrainingWindowSample
from scfd_syn.schemas.feedback import FamilyWeight, FeedbackDirective, SubtypeWeight
from scfd_syn.schemas.orchestration import RoundSummary


class TestProjectPaths:
    def test_minimal(self):
        pp = ProjectPaths(project_root=Path("/repo"), raw_data_dir=Path("/data"))
        assert pp.project_root == Path("/repo")
        assert pp.normalized_data_dir == Path("artifacts/normalized")

    def test_resolve(self):
        pp = ProjectPaths(project_root=Path("/repo"), raw_data_dir=Path("/data"))
        resolved = pp.resolve()
        assert resolved.normalized_data_dir == Path("/repo/artifacts/normalized")
        assert resolved.raw_data_dir == Path("/data")


class TestRunConfig:
    def test_defaults(self):
        rc = RunConfig(run_id="test-001")
        assert rc.max_rounds == 5
        assert rc.seed == 42
        assert rc.dry_run is False

    def test_full(self):
        rc = RunConfig(run_id="exp-1", experiment_name="ablation", max_rounds=10, seed=123, dry_run=True)
        assert rc.experiment_name == "ablation"


class TestCatalogRef:
    def test_qualified_name(self):
        ref = CatalogRef(family="conditional_logic", subtype="missing_null_check")
        assert ref.qualified_name == "conditional_logic/missing_null_check"
        assert ref.weight == 1.0

    def test_disabled(self):
        ref = CatalogRef(family="f", subtype="s", enabled=False)
        assert ref.enabled is False


class TestSubtypeRef:
    def test_minimal(self):
        sr = SubtypeRef(family="exception_handling", subtype="empty_catch_block")
        assert sr.description == ""


class TestCandidateLocation:
    def test_creation(self):
        cl = CandidateLocation(
            candidate_id="rel::src/Main.java::42",
            file_path="src/Main.java",
            function_name="processItem",
            original_line_number=42,
            source_line="if (i <= arr.length) {",
            primary_family_id="C",
            primary_subtype_id="C1",
        )
        assert cl.filtered_line_number is None
        assert cl.release == ""


class TestStructuralTemplate:
    def test_with_slots(self):
        ref = CatalogRef(family="conditional_logic", subtype="missing_null_check")
        slot = EditableSlot(slot_id="s1", slot_type="comparator", start_offset=10, end_offset=30, original_text="if (x != null)")
        forbidden = ForbiddenRegion(start_offset=0, end_offset=5, reason="method signature")
        tpl = StructuralTemplate(
            template_id="tpl-001",
            catalog_ref=ref,
            function_source="void foo() { if (x != null) { ... } }",
            target_line_offset=13,
            editable_slots=[slot],
            forbidden_regions=[forbidden],
        )
        assert len(tpl.editable_slots) == 1
        assert tpl.forbidden_regions[0].reason == "method signature"


class TestGenerationSchemas:
    def test_request(self):
        ref = CatalogRef(family="f", subtype="s")
        req = GenerationRequest(
            request_id="req-1", template_id="tpl-1", catalog_ref=ref, prompt_text="Edit this line..."
        )
        assert req.temperature == 0.8

    def test_sample(self):
        ref = CatalogRef(family="f", subtype="s")
        gs = GeneratedSample(
            sample_id="smp-1", request_id="req-1", catalog_ref=ref, raw_completion="if (x == null) return;"
        )
        assert gs.edited_line is None


class TestValidationSchemas:
    def test_pass_result(self):
        vp = ValidationPassResult(pass_name=ValidationPass.SYNTAX, passed=True)
        assert vp.message == ""

    def test_report_rejected(self):
        vr = ValidationReport(
            sample_id="s1",
            catalog_ref=CatalogRef(family="f", subtype="s"),
            pass_results=[
                ValidationPassResult(pass_name=ValidationPass.SYNTAX, passed=True),
                ValidationPassResult(pass_name=ValidationPass.STRUCTURE, passed=False, message="changed signature"),
            ],
            accepted=False,
            rejection_reason="structure",
        )
        assert not vr.accepted

    def test_accepted_sample(self):
        a = AcceptedSample(
            sample_id="s1",
            catalog_ref=CatalogRef(family="f", subtype="s"),
            original_file="Foo.java",
            original_line_number=10,
            edited_line="if (x == null) return;",
            edited_function="void foo() { if (x == null) return; }",
        )
        assert a.round_index == 0


class TestTrainingSchemas:
    def test_window(self):
        tw = TrainingWindowSample(
            window_id="w1",
            file_path="Foo.java",
            lines=["line1", "line2"],
            labels=[0, 1],
            is_synthetic=True,
            source_sample_id="s1",
        )
        assert len(tw.lines) == len(tw.labels)

    def test_predictor_result(self):
        pr = PredictorResult(run_id="r1", f1=0.75, top_k_accuracy={5: 0.6, 10: 0.8})
        assert pr.top_k_accuracy[5] == 0.6


class TestFeedbackDirective:
    def test_creation(self):
        fd = FeedbackDirective(
            round_index=1,
            family_weights=[FamilyWeight(family="conditional_logic", old_weight=1.0, new_weight=1.5)],
            subtype_weights=[SubtypeWeight(family="f", subtype="s", old_weight=1.0, new_weight=0.5)],
        )
        assert fd.round_index == 1
        assert len(fd.family_weights) == 1


class TestRoundSummary:
    def test_minimal(self):
        now = datetime.now(timezone.utc)
        rs = RoundSummary(round_index=0, started_at=now, finished_at=now)
        assert rs.samples_generated == 0

    def test_with_stage_results(self):
        now = datetime.now(timezone.utc)
        sr = StageResult(stage=StageName.GENERATION, success=True, started_at=now, finished_at=now, record_count=50)
        rs = RoundSummary(round_index=1, started_at=now, finished_at=now, stage_results=[sr], samples_generated=50)
        assert rs.stage_results[0].record_count == 50
