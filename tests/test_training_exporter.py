"""Tests for augmented release CSV exporter."""

import csv
from pathlib import Path

from scfd_syn.training.cropper import WindowCropConfig, crop_training_window
from scfd_syn.training.exporters import REFERENCE_COLUMNS, export_augmented_release_csv, normalized_file_to_reference_rows, window_to_reference_rows

from tests.test_training_helpers import make_accepted_sample, make_file_record


class TestTrainingExporter:
    def test_window_to_reference_rows_uses_reference_contract(self):
        window = crop_training_window(
            make_accepted_sample(),
            make_file_record(),
            config=WindowCropConfig(window_before=0, window_after=0, include_function_header=False),
        )
        rows = window_to_reference_rows(window)

        assert set(rows[0]) == set(REFERENCE_COLUMNS)
        assert rows[0]["filename"].startswith("synthetic/")
        assert rows[0]["line_number"] == 1
        assert rows[0]["file-label"] == 1
        assert rows[0]["line-label"] == 1
        # After backbone-compatible preprocessing: = and ; are replaced with spaces
        assert rows[0]["code_line"] == "x   z"
        assert rows[0]["is_comment"] is False
        assert rows[0]["is_blank"] is False

    def test_normalized_file_to_reference_rows_emits_all_lines(self):
        rows = normalized_file_to_reference_rows(make_file_record())

        # Now emits ALL lines (including blank line #3) with original_line_number
        assert [row["line_number"] for row in rows] == [1, 2, 3, 4, 5, 6]
        assert all("is_comment" in row for row in rows)
        assert all("is_blank" in row for row in rows)
        # Line 3 is the blank line
        assert rows[2]["is_blank"] is True
        assert rows[2]["code_line"] == ""

    def test_exports_csv(self):
        out = Path("artifacts/test_stage9/exporter/augmented.csv")
        window = crop_training_window(
            make_accepted_sample(),
            make_file_record(),
            config=WindowCropConfig(window_before=0, window_after=0, include_function_header=False),
        )

        export_augmented_release_csv([window], out, baseline_rows=[])

        with open(out, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert rows[0]["filename"].startswith("synthetic/")
        assert rows[0]["line-label"] == "1"

    def test_baseline_rows_are_label_normalised(self):
        out = Path("artifacts/test_stage9/exporter/baseline_only.csv")
        export_augmented_release_csv(
            [],
            out,
            baseline_rows=[
                {
                    "filename": "A.java",
                    "is_test_file": False,
                    "code_line": "return x",
                    "line_number": 1,
                    "is_comment": False,
                    "is_blank": False,
                    "file-label": True,
                    "line-label": "False",
                }
            ],
        )

        with open(out, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert rows[0]["file-label"] == "1"
        assert rows[0]["line-label"] == "0"
