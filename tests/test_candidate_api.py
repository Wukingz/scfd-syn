"""Tests for candidate selection public API wiring."""

from pathlib import Path

from scfd_syn.candidate.api import _build_summary, select_and_sample
from scfd_syn.catalog.schema import TargetCatalog
from scfd_syn.policy import default_pattern_generation_policy
from scfd_syn.policy.operator_router import OperatorRouter
from scfd_syn.schemas.candidate import CandidateLocation


def test_select_and_sample_passes_v2_policy_and_router(monkeypatch):
    policy = default_pattern_generation_policy()
    router = OperatorRouter(policy=policy)
    seen = {}

    def fake_select_candidates_for_release(**kwargs):
        seen["pattern_policy"] = kwargs.get("pattern_policy")
        seen["operator_router"] = kwargs.get("operator_router")
        return []

    monkeypatch.setattr(
        "scfd_syn.candidate.api.select_candidates_for_release",
        fake_select_candidates_for_release,
    )

    select_and_sample(
        normalized_dir=Path("normalized"),
        cache_dir=Path("cache"),
        catalog=TargetCatalog(),
        releases=["rel-1.0"],
        pattern_policy=policy,
        operator_router=router,
    )

    assert seen["pattern_policy"] is policy
    assert seen["operator_router"] is router


def test_candidate_summary_reports_v2_distribution_fields():
    candidate = CandidateLocation(
        candidate_id="rel::Foo.java::1",
        file_path="Foo.java",
        original_line_number=1,
        primary_family_id="C",
        primary_subtype_id="C1",
        project="p",
        statement_pattern="if_condition",
        policy_tier="priority",
        site_family="C",
        operator_id="M3.boundary_condition_change",
    )

    summary = _build_summary([candidate], report=type("R", (), {
        "input_count": 1,
        "dropped_total_budget": 0,
        "dropped_family_cap": 0,
        "dropped_subtype_cap": 0,
        "dropped_file_cap": 0,
        "dropped_function_cap": 0,
    })())

    assert summary["per_statement_pattern"] == {"if_condition": 1}
    assert summary["per_policy_tier"] == {"priority": 1}
    assert summary["per_site_family"] == {"C": 1}
    assert summary["per_operator"] == {"M3.boundary_condition_change": 1}
