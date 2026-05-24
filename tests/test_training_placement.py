import csv
import json

from scfd_syn.training.cropper import WindowCropConfig, crop_training_window
from scfd_syn.training.placement import PlacementConfig, build_placed_release_csv
from scfd_syn.training.exporters import normalized_file_to_reference_rows

from tests.test_training_helpers import make_accepted_sample, make_file_record


def _window(sample_id: str, line: int = 4, edited_line: str = "x = z;", source_file: str = "src/Foo.java"):
    accepted = make_accepted_sample().model_copy(
        update={
            "sample_id": sample_id,
            "original_file": source_file,
            "original_line_number": line,
            "edited_line": edited_line,
            "statement_pattern": "if_condition",
            "risk_level": "low",
            "realism_score": 4,
        }
    )
    record = make_file_record()
    record["file_path"] = source_file
    for row in record["lines"]:
        if int(row["original_line_number"]) == line:
            row["source_text"] = "x = y;"
            row["line_label"] = False
    return crop_training_window(
        accepted,
        record,
        config=WindowCropConfig(window_before=0, window_after=0, include_function_header=False),
    )


def _baseline_rows():
    return normalized_file_to_reference_rows(make_file_record())


def test_hybrid_never_reuses_sample_id(tmp_path):
    rows = _baseline_rows()
    windows = [_window("gen::1"), _window("gen::2")]

    result = build_placed_release_csv(
        windows,
        rows,
        tmp_path / "out.csv",
        tmp_path,
        config=PlacementConfig(mode="hybrid", min_realism_score=0, inplace_target=1, add_target=1),
    )

    assert len(result.inplace_windows) == 1
    assert len(result.add_windows) == 1
    assert {w.sample_id for w in result.inplace_windows}.isdisjoint({w.sample_id for w in result.add_windows})


def test_no_effective_change_is_discarded_by_default(tmp_path):
    rows = _baseline_rows()
    window = _window("gen::same", edited_line="x = y;")

    result = build_placed_release_csv(
        [window],
        rows,
        tmp_path / "out.csv",
        tmp_path,
        config=PlacementConfig(mode="hybrid", min_realism_score=0),
    )

    assert result.summary["eligible_candidates"] == 0
    assert result.summary["skip_reasons"]["no_effective_code_change"] == 1


def test_inplace_only_changes_baseline_without_synthetic_rows(tmp_path):
    rows = _baseline_rows()
    window = _window("gen::1")

    result = build_placed_release_csv(
        [window],
        rows,
        tmp_path / "out.csv",
        tmp_path,
        config=PlacementConfig(mode="inplace_only", min_realism_score=0),
    )

    with (tmp_path / "out.csv").open("r", encoding="utf-8", newline="") as f:
        out_rows = list(csv.DictReader(f))
    assert len(out_rows) == len(rows)
    assert not any(row["filename"].startswith("synthetic/") for row in out_rows)
    assert result.summary["inplace_samples"] == 1


def test_paired_hybrid_prioritizes_inplace_source_file_for_add(tmp_path):
    rows = _baseline_rows()
    windows = [
        _window("gen::inplace", line=4, edited_line="x = z;"),
        _window("gen::paired", line=5, edited_line="return z;", source_file="src/Foo.java"),
        _window("gen::other", line=4, edited_line="x = z;", source_file="src/Bar.java"),
    ]
    other_record = make_file_record()
    other_record["file_path"] = "src/Bar.java"
    rows = rows + normalized_file_to_reference_rows(other_record)

    result = build_placed_release_csv(
        windows,
        rows,
        tmp_path / "out.csv",
        tmp_path,
        config=PlacementConfig(mode="paired_hybrid", min_realism_score=0, inplace_target=1, add_target=1),
    )

    assert result.add_windows[0].source_file == result.inplace_windows[0].source_file


def test_writes_placement_artifacts(tmp_path):
    rows = _baseline_rows()
    build_placed_release_csv(
        [_window("gen::1")],
        rows,
        tmp_path / "out.csv",
        tmp_path,
        config=PlacementConfig(mode="hybrid", min_realism_score=0),
    )

    assert (tmp_path / "placement_manifest.csv").exists()
    assert (tmp_path / "placement_summary.json").exists()
    assert (tmp_path / "skipped_placement_samples.csv").exists()
    summary = json.loads((tmp_path / "placement_summary.json").read_text(encoding="utf-8"))
    assert summary["placement_mode"] == "hybrid"
