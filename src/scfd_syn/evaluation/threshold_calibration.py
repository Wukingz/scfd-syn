"""Threshold calibration for BAFLineDP prediction CSVs.

The model probabilities are fixed. This module only chooses a file-level
classification threshold on a validation release and reapplies it to test
releases when recomputing metrics.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


METRIC_FIELDS = ["AUC", "BA", "MCC", "Recall20LOC", "Effort20Recall"]


def calibrate_threshold_from_prediction_dir(
    prediction_dir: Path,
    validation_release: str,
    test_releases: list[str],
    output_dir: Path,
    *,
    optimize: str = "BA",
    threshold_start: float = 0.05,
    threshold_end: float = 0.95,
    threshold_step: float = 0.01,
) -> dict[str, Any]:
    """Search a validation threshold and evaluate test releases with it."""
    optimize = optimize.upper()
    if optimize not in {"BA", "MCC"}:
        raise ValueError(f"Unsupported optimize metric: {optimize}")

    validation_path = prediction_dir / f"{validation_release}.csv"
    if not validation_path.exists():
        raise FileNotFoundError(f"Validation prediction CSV not found: {validation_path}")

    missing_tests = [rel for rel in test_releases if not (prediction_dir / f"{rel}.csv").exists()]
    if missing_tests:
        raise FileNotFoundError(f"Missing test prediction CSVs for releases: {', '.join(missing_tests)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    validation_rows = read_prediction_rows(validation_path)
    thresholds = build_thresholds(threshold_start, threshold_end, threshold_step)
    search_rows = []
    for threshold in thresholds:
        row = {"threshold": threshold, **file_metrics(validation_rows, threshold)}
        search_rows.append(row)

    best = select_best_threshold(search_rows, optimize)
    selected_threshold = float(best["threshold"])

    test_before = evaluate_prediction_releases(prediction_dir, test_releases, threshold=0.5)
    test_after = evaluate_prediction_releases(prediction_dir, test_releases, threshold=selected_threshold)
    macro_before = macro_metrics(test_before)
    macro_after = macro_metrics(test_after)
    macro_delta = {
        field: float(macro_after.get(field, 0.0)) - float(macro_before.get(field, 0.0))
        for field in METRIC_FIELDS
    }

    report = {
        "prediction_dir": str(prediction_dir),
        "optimize": optimize,
        "selected_threshold": selected_threshold,
        "validation_release": validation_release,
        "test_releases": test_releases,
        "validation_best": best,
        "test_metrics_before": test_before,
        "test_metrics_after": test_after,
        "test_macro_before": macro_before,
        "test_macro_after": macro_after,
        "test_macro_delta": macro_delta,
        "threshold_start": threshold_start,
        "threshold_end": threshold_end,
        "threshold_step": threshold_step,
    }

    write_csv(output_dir / "threshold_search.csv", search_rows)
    write_csv(output_dir / "calibrated_metrics_by_release.csv", test_after)
    write_json(output_dir / "calibrated_macro_metrics.json", macro_after)
    write_json(output_dir / "threshold_calibration_report.json", report)
    write_markdown_report(output_dir / "threshold_calibration_report.md", report)
    return report


def build_thresholds(start: float, end: float, step: float) -> list[float]:
    if step <= 0:
        raise ValueError("threshold_step must be > 0")
    if start > end:
        raise ValueError("threshold_start must be <= threshold_end")
    values = []
    current = start
    while current <= end + (step / 2):
        values.append(round(current, 10))
        current += step
    return values


def select_best_threshold(search_rows: list[dict[str, Any]], optimize: str) -> dict[str, Any]:
    secondary = "MCC" if optimize == "BA" else "BA"
    return max(
        search_rows,
        key=lambda row: (
            float(row.get(optimize, 0.0)),
            float(row.get(secondary, 0.0)),
            -abs(float(row["threshold"]) - 0.5),
        ),
    )


def evaluate_prediction_releases(
    prediction_dir: Path,
    releases: list[str],
    *,
    threshold: float,
) -> list[dict[str, Any]]:
    rows = []
    for release in releases:
        pred_rows = read_prediction_rows(prediction_dir / f"{release}.csv")
        rows.append({
            "release": release,
            "threshold": threshold,
            **file_metrics(pred_rows, threshold),
            **line_metrics(pred_rows, threshold),
            "status": "ok",
        })
    return rows


def file_metrics(rows: list[dict[str, Any]], threshold: float) -> dict[str, float | int]:
    by_file: dict[str, dict[str, Any]] = {}
    for row in rows:
        by_file.setdefault(row["filename"], row)

    y_true = [to_int_bool(row["file-level-ground-truth"]) for row in by_file.values()]
    y_score = [float(row["prediction-prob"]) for row in by_file.values()]
    y_pred = [1 if score >= threshold else 0 for score in y_score]
    tp, fp, tn, fn = confusion(y_true, y_pred)
    tpr = tp / (tp + fn) if tp + fn else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    return {
        "AUC": auc_score(y_true, y_score),
        "BA": (tpr + tnr) / 2.0,
        "MCC": mcc_score(tp, fp, tn, fn),
        "TPR": tpr,
        "TNR": tnr,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "files": len(by_file),
        "defective_files": sum(y_true),
        "predicted_positive_files": sum(y_pred),
    }


def line_metrics(rows: list[dict[str, Any]], threshold: float) -> dict[str, float | int]:
    file_pred: dict[str, int] = {}
    for row in rows:
        file_pred.setdefault(row["filename"], 1 if float(row["prediction-prob"]) >= threshold else 0)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        cur = dict(row)
        if to_int_bool(cur["is-comment-line"]):
            cur["line-attention-score"] = "0"
        if to_int_bool(cur["file-level-ground-truth"]) and file_pred.get(cur["filename"], 0):
            grouped[cur["filename"]].append(cur)

    recall_values: list[float] = []
    effort_values: list[float] = []
    for file_rows in grouped.values():
        ordered = sorted(file_rows, key=lambda r: float(r["line-attention-score"]), reverse=True)
        n = len(ordered)
        if n == 0:
            continue
        total_true = sum(to_int_bool(row["line-level-ground-truth"]) for row in ordered)
        if total_true == 0:
            continue

        top_correct = 0
        cumulative = 0
        effort_count = 0
        for idx, row in enumerate(ordered, start=1):
            is_true = to_int_bool(row["line-level-ground-truth"])
            effort = round(idx / n, 2)
            if effort <= 0.2 and is_true:
                top_correct += 1
            cumulative += is_true
            recall = round(cumulative / total_true, 2)
            if recall <= 0.2:
                effort_count += 1
        recall_values.append(top_correct / total_true)
        effort_values.append(effort_count / n)

    return {
        "Recall20LOC": mean(recall_values),
        "Effort20Recall": mean(effort_values),
        "line_eval_files": len(recall_values),
    }


def macro_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        field: mean([float(row.get(field, 0.0)) for row in rows])
        for field in METRIC_FIELDS
    }


def read_prediction_rows(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def write_markdown_report(path: Path, report: dict[str, Any]) -> None:
    before = report["test_macro_before"]
    after = report["test_macro_after"]
    delta = report["test_macro_delta"]
    lines = [
        "# Threshold Calibration Report",
        "",
        f"- Validation release: `{report['validation_release']}`",
        f"- Test releases: `{', '.join(report['test_releases'])}`",
        f"- Optimize: `{report['optimize']}`",
        f"- Selected threshold: `{report['selected_threshold']:.4f}`",
        "",
        "## Test Macro Metrics",
        "",
        "| Metric | Before 0.5 | Calibrated | Delta |",
        "|---|---:|---:|---:|",
    ]
    for field in METRIC_FIELDS:
        lines.append(
            f"| {field} | {before.get(field, 0.0):.6f} | "
            f"{after.get(field, 0.0):.6f} | {delta.get(field, 0.0):+.6f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def confusion(y_true: list[int], y_pred: list[int]) -> tuple[int, int, int, int]:
    tp = sum(1 for y, p in zip(y_true, y_pred) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(y_true, y_pred) if y == 0 and p == 1)
    tn = sum(1 for y, p in zip(y_true, y_pred) if y == 0 and p == 0)
    fn = sum(1 for y, p in zip(y_true, y_pred) if y == 1 and p == 0)
    return tp, fp, tn, fn


def mcc_score(tp: int, fp: int, tn: int, fn: int) -> float:
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return ((tp * tn) - (fp * fn)) / denom if denom else 0.0


def auc_score(y_true: list[int], y_score: list[float]) -> float:
    pos = sum(y_true)
    neg = len(y_true) - pos
    if pos == 0 or neg == 0:
        return 0.0
    pairs = sorted(zip(y_score, y_true), key=lambda item: item[0])
    rank_sum = 0.0
    idx = 0
    while idx < len(pairs):
        end = idx + 1
        while end < len(pairs) and pairs[end][0] == pairs[idx][0]:
            end += 1
        avg_rank = (idx + 1 + end) / 2.0
        rank_sum += avg_rank * sum(label for _score, label in pairs[idx:end])
        idx = end
    return (rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)


def to_int_bool(value: Any) -> int:
    if isinstance(value, bool):
        return 1 if value else 0
    if value is None:
        return 0
    text = str(value).strip().lower()
    return 1 if text in {"1", "true", "t", "yes", "y"} else 0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
