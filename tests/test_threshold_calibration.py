import csv
import json
from pathlib import Path

from click.testing import CliRunner

from scfd_syn.cli.main import cli
from scfd_syn.evaluation.threshold_calibration import calibrate_threshold_from_prediction_dir


FIELDS = [
    "project",
    "train",
    "test",
    "filename",
    "file-level-ground-truth",
    "prediction-prob",
    "prediction-label",
    "line-number",
    "line-level-ground-truth",
    "is-comment-line",
    "code-line",
    "line-attention-score",
]


def _write_prediction(path: Path, release: str, files: list[tuple[str, int, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for idx, (filename, file_label, prob) in enumerate(files, start=1):
        for line in range(1, 4):
            rows.append({
                "project": "toy",
                "train": "toy-1",
                "test": release,
                "filename": filename,
                "file-level-ground-truth": bool(file_label),
                "prediction-prob": prob,
                "prediction-label": prob >= 0.5,
                "line-number": line,
                "line-level-ground-truth": 1 if file_label and line == 1 else 0,
                "is-comment-line": False,
                "code-line": f"line {idx}-{line}",
                "line-attention-score": 1.0 if line == 1 else 0.1,
            })
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_threshold_calibration_selects_validation_threshold_and_writes_outputs(tmp_path):
    pred_dir = tmp_path / "pred"
    _write_prediction(pred_dir / "toy-valid.csv", "toy-valid", [
        ("a.java", 1, 0.40),
        ("b.java", 1, 0.35),
        ("c.java", 0, 0.20),
        ("d.java", 0, 0.10),
    ])
    _write_prediction(pred_dir / "toy-test.csv", "toy-test", [
        ("e.java", 1, 0.40),
        ("f.java", 0, 0.20),
    ])

    report = calibrate_threshold_from_prediction_dir(
        pred_dir,
        "toy-valid",
        ["toy-test"],
        tmp_path / "out",
        optimize="BA",
        threshold_start=0.30,
        threshold_end=0.50,
        threshold_step=0.10,
    )

    assert report["selected_threshold"] == 0.3
    assert report["test_macro_after"]["BA"] == 1.0
    assert report["test_macro_before"]["BA"] == 0.5
    assert (tmp_path / "out" / "threshold_search.csv").exists()
    assert (tmp_path / "out" / "calibrated_metrics_by_release.csv").exists()
    assert (tmp_path / "out" / "calibrated_macro_metrics.json").exists()
    saved = json.loads((tmp_path / "out" / "threshold_calibration_report.json").read_text(encoding="utf-8"))
    assert saved["selected_threshold"] == 0.3


def test_calibrate_threshold_cli(tmp_path):
    pred_dir = tmp_path / "pred"
    _write_prediction(pred_dir / "toy-valid.csv", "toy-valid", [
        ("a.java", 1, 0.40),
        ("b.java", 0, 0.20),
    ])
    _write_prediction(pred_dir / "toy-test.csv", "toy-test", [
        ("c.java", 1, 0.40),
        ("d.java", 0, 0.20),
    ])

    result = CliRunner().invoke(cli, [
        "calibrate-threshold",
        "--prediction-dir", str(pred_dir),
        "--validation-release", "toy-valid",
        "--test-releases", "toy-test",
        "--optimize", "BA",
        "--threshold-start", "0.30",
        "--threshold-end", "0.50",
        "--threshold-step", "0.10",
        "--output-dir", str(tmp_path / "out"),
    ])

    assert result.exit_code == 0, result.output
    assert "Selected threshold" in result.output
    assert (tmp_path / "out" / "threshold_calibration_report.json").exists()
