"""Tests for predictor failure mining."""

from scfd_syn.feedback.failure_mining import mine_failures


def test_mines_false_negative_false_positive_and_boundary():
    records = [
        {"file_path": "A.java", "line_number": 1, "true_label": 1, "score": 0.2},
        {"file_path": "B.java", "line_number": 2, "true_label": 0, "score": 0.95},
        {"file_path": "C.java", "line_number": 3, "true_label": 0, "score": 0.52},
        {"file_path": "D.java", "line_number": 4, "true_label": 0, "score": 0.1},
    ]

    failures = mine_failures(records)

    assert [f.failure_type for f in failures] == [
        "false_negative",
        "high_confidence_false_positive",
        "boundary_case",
    ]
    assert failures[0].line_number == 1
