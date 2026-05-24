"""Tests for shallow top-K candidate scanning."""

from scfd_syn.candidate.selector import _scan_shallow_candidates
from scfd_syn.policy import default_pattern_generation_policy
from scfd_syn.policy.operator_router import OperatorRouter


def test_shallow_scan_filters_disabled_and_routes_operator():
    policy = default_pattern_generation_policy()
    router = OperatorRouter(policy=policy)
    files = [
        {
            "file_path": "Foo.java",
            "lines": [
                {"original_line_number": 1, "source_text": "import java.util.List;", "is_comment": False, "is_blank": False},
                {"original_line_number": 2, "source_text": "if (a > b) {", "is_comment": False, "is_blank": False},
                {"original_line_number": 3, "source_text": "call(x, y);", "is_comment": False, "is_blank": False},
            ],
        }
    ]

    candidates, scanned, skip_stats = _scan_shallow_candidates(files, policy, router, top_k=10, per_file_cap=10)

    assert scanned == 3
    assert skip_stats == {"generated": 0, "large": 0}
    assert {c.statement_pattern for c in candidates} == {"if_condition", "function_call"}
    assert all(c.operator_id for c in candidates)


def test_shallow_scan_applies_top_k():
    policy = default_pattern_generation_policy()
    router = OperatorRouter(policy=policy)
    files = [{
        "file_path": "Foo.java",
        "lines": [
            {"original_line_number": i, "source_text": f"if (a > {i}) {{", "is_comment": False, "is_blank": False}
            for i in range(1, 8)
        ],
    }]

    candidates, _scanned, _skip_stats = _scan_shallow_candidates(files, policy, router, top_k=3, per_file_cap=10)

    assert len(candidates) == 3
