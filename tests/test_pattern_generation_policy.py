from scfd_syn.policy import (
    EditOperatorFamily,
    PolicyTier,
    SiteFamily,
    classify_statement_pattern,
    default_pattern_generation_policy,
)
from scfd_syn.candidate.sampler import BudgetConfig, sample_candidates
from scfd_syn.schemas.candidate import CandidateLocation


def test_default_policy_disables_artifacts_and_site_e():
    policy = default_pattern_generation_policy()

    artifact = policy.entry_for("other.generated_artifact")
    imp = policy.entry_for("import")

    assert artifact.tier == PolicyTier.DISABLED
    assert policy.is_disabled("other.generated_artifact")
    assert imp.site_family == SiteFamily.E
    assert policy.is_disabled("import")


def test_policy_maps_default_generation_patterns():
    policy = default_pattern_generation_policy()

    assert "method_call" in policy.default_generation_patterns()
    assert "if_condition" in policy.default_generation_patterns()
    assert "other.generated_artifact" not in policy.default_generation_patterns()


def test_edit_operator_family_names_are_m_taxonomy():
    assert EditOperatorFamily.M1.value == "M1"
    assert EditOperatorFamily.M5.value == "M5"


def test_classifier_strips_inline_comments_and_artifacts():
    assert classify_statement_pattern("CLOCK_DAEMON.purge();//remove") == "method_call"
    assert classify_statement_pattern("this.store = store; // may be null") == "assign_other"
    assert classify_statement_pattern("yyVal = yyVals[yyTop];") == "other.generated_artifact"


def test_project_profile_replaces_global_pattern_budgets():
    profile_path = "configs/project_profiles/activemq.json"
    global_policy = default_pattern_generation_policy()
    project_policy = default_pattern_generation_policy(project_profile_path=profile_path)

    assert global_policy.budget_source == "global"
    assert project_policy.budget_source == "project"
    assert global_policy.entry_for("method_call").budget == 0.13
    assert project_policy.entry_for("method_call").budget == 0.289
    assert project_policy.entry_for("other.field_or_property_line").budget == 0.0


def test_sampler_uses_project_policy_for_pattern_reserve():
    policy = default_pattern_generation_policy()
    policy.budget_source = "project"
    policy.entries["method_call"].budget = 1.0
    policy.entries["if_condition"].budget = 0.0
    candidates = [
        _candidate(f"m{i}", "method_call", score=2.0)
        for i in range(10)
    ] + [
        _candidate(f"i{i}", "if_condition", score=1.0)
        for i in range(10)
    ]

    _sampled, report = sample_candidates(
        candidates,
        BudgetConfig(total_budget=8, per_family=20, per_subtype=20, per_file=20, per_function=20),
        pattern_policy=policy,
    )

    assert report.reserved_count == 5


def _candidate(candidate_id: str, pattern: str, *, score: float) -> CandidateLocation:
    return CandidateLocation(
        candidate_id=candidate_id,
        file_path=f"{candidate_id}.java",
        original_line_number=1,
        primary_family_id="F",
        primary_subtype_id="S",
        statement_pattern=pattern,
        policy_tier="priority",
        score=score,
    )
