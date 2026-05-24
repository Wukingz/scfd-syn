"""Metric helpers for predictor outputs and feedback signals."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable


def binary_metrics(y_true: list[int], y_score: list[float], *, threshold: float = 0.5) -> dict[str, float]:
    y_pred = [1 if score >= threshold else 0 for score in y_score]
    tp = sum(1 for y, p in zip(y_true, y_pred) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(y_true, y_pred) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(y_true, y_pred) if y == 1 and p == 0)
    tn = sum(1 for y, p in zip(y_true, y_pred) if y == 0 and p == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc_score(y_true, y_score),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
    }


def auc_score(y_true: list[int], y_score: list[float]) -> float:
    pairs = sorted(zip(y_score, y_true), key=lambda item: item[0])
    pos = sum(y_true)
    neg = len(y_true) - pos
    if pos == 0 or neg == 0:
        return 0.0
    rank_sum = 0.0
    for rank, (_score, label) in enumerate(pairs, start=1):
        if label == 1:
            rank_sum += rank
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def summarize_by_group(records: list[dict], group_key: str, *, threshold: float = 0.5) -> dict[str, dict[str, float]]:
    grouped: dict[str, dict[str, list]] = defaultdict(lambda: {"y": [], "s": []})
    for rec in records:
        grouped[str(rec.get(group_key, ""))]["y"].append(int(rec["label"]))
        grouped[str(rec.get(group_key, ""))]["s"].append(float(rec["score"]))
    return {group: binary_metrics(vals["y"], vals["s"], threshold=threshold) for group, vals in grouped.items()}


def compare_baseline_enhanced(baseline: dict[str, float], enhanced: dict[str, float]) -> dict[str, float]:
    keys = sorted(set(baseline) | set(enhanced))
    return {f"delta_{key}": enhanced.get(key, 0.0) - baseline.get(key, 0.0) for key in keys}
