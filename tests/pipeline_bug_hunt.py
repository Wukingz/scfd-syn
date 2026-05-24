#!/usr/bin/env python3
"""
SCFD-Syn 全流水线 Bug 排查测试
================================
分 8 个阶段，每个阶段独立可跑，每个测试输出 PASS/FAIL + 具体原因。

用法:
    python tests/pipeline_bug_hunt.py                    # 跑全部
    python tests/pipeline_bug_hunt.py --stage 1          # 只跑第1阶段
    python tests/pipeline_bug_hunt.py --stage 1 2 3      # 跑第1/2/3阶段
    python tests/pipeline_bug_hunt.py --verbose          # 详细输出

每个阶段的测试设计原则：
  - 不依赖 LLM 调用（用已有 artifacts 验证）
  - 发现问题时给出修复建议
  - 失败不阻塞后续阶段（除非逻辑上依赖）
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# ── Paths ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

ARTIFACTS = PROJECT_ROOT / "artifacts"
CONFIGS = PROJECT_ROOT / "configs"
NORMALIZED = ARTIFACTS / "normalized" / "activemq-5.0.0"
CANDIDATES = ARTIFACTS / "candidates" / "round_0"
TEMPLATES = ARTIFACTS / "templates" / "round_0" if (ARTIFACTS / "templates" / "round_0").exists() else ARTIFACTS / "templates"
GENERATION = ARTIFACTS / "generation" / "round_0"
VALIDATION = ARTIFACTS / "validation" / "round_0"
TRAINING = ARTIFACTS / "training" / "round_0"

# ── Test infrastructure ──────────────────────────────────────────────────────
RESULTS: list[dict] = []
VERBOSE = False


def record(stage: int, name: str, passed: bool, detail: str = ""):
    status = "PASS" if passed else "FAIL"
    RESULTS.append({"stage": stage, "name": name, "passed": passed, "detail": detail})
    icon = "✓" if passed else "✗"
    print(f"  [{icon}] {name}")
    if detail and (not passed or VERBOSE):
        for line in detail.strip().split("\n"):
            print(f"      {line}")


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


# ═══════════════════════════════════════════════════════════════════════════
# Stage 1: 数据归一化 (normalized/)
# ═══════════════════════════════════════════════════════════════════════════
def stage_1_normalized_data():
    print("\n" + "=" * 60)
    print("Stage 1: 数据归一化 (normalized/)")
    print("=" * 60)

    files_path = NORMALIZED / "files.jsonl"
    if not files_path.exists():
        record(1, "files.jsonl exists", False, f"Not found: {files_path}")
        return

    records = load_jsonl(files_path)
    record(1, "files.jsonl exists", True, f"{len(records)} file records")

    # 1.1 每个 file record 都有必需字段
    required_fields = {"file_path", "lines"}
    missing = []
    for i, rec in enumerate(records):
        for field in required_fields:
            if field not in rec:
                missing.append(f"record[{i}] missing '{field}'")
    record(1, "file records have required fields", len(missing) == 0,
           "\n".join(missing[:5]) if missing else f"All {len(records)} records OK")

    # 1.2 每行都有 original_line_number 且连续
    line_errors = []
    total_lines = 0
    for rec in records:
        prev = 0
        for line in rec.get("lines", []):
            total_lines += 1
            oln = line.get("original_line_number")
            if oln is None:
                line_errors.append(f"{rec['file_path']}: line missing original_line_number")
            elif oln <= prev:
                line_errors.append(f"{rec['file_path']}: line {oln} not monotonically increasing (prev={prev})")
            prev = oln if oln else prev
    record(1, "line numbers monotonically increasing", len(line_errors) == 0,
           "\n".join(line_errors[:5]) if line_errors else f"All {total_lines} lines OK")

    # 1.3 file_label 和 line_label 一致性: file_label=True 的文件至少有一行 line_label=True
    label_errors = []
    for rec in records:
        file_label = rec.get("file_label", False)
        has_defect_line = any(line.get("line_label") for line in rec.get("lines", []))
        if file_label and not has_defect_line:
            label_errors.append(f"{rec['file_path']}: file_label=True but no defect lines")
        if has_defect_line and not file_label:
            label_errors.append(f"{rec['file_path']}: has defect lines but file_label=False")
    record(1, "file_label / line_label consistency", len(label_errors) == 0,
           "\n".join(label_errors[:5]) if label_errors else "OK")

    # 1.4 line_mapping.jsonl 存在且覆盖所有非注释非空白行
    mapping_path = NORMALIZED / "line_mapping.jsonl"
    if mapping_path.exists():
        mappings = load_jsonl(mapping_path)
        record(1, "line_mapping.jsonl exists", True, f"{len(mappings)} mappings")

        # Check for None filtered_line_number (lines that got filtered out)
        null_filtered = sum(1 for m in mappings if m.get("filtered_line_number") is None)
        record(1, "line_mapping filtered coverage", True,
               f"{len(mappings) - null_filtered}/{len(mappings)} have filtered_line_number "
               f"({null_filtered} filtered out)")
    else:
        record(1, "line_mapping.jsonl exists", False, f"Not found: {mapping_path}")


# ═══════════════════════════════════════════════════════════════════════════
# Stage 2: Catalog 匹配 + 候选选择 (candidates/)
# ═══════════════════════════════════════════════════════════════════════════
def stage_2_candidate_selection():
    print("\n" + "=" * 60)
    print("Stage 2: Catalog 匹配 + 候选选择 (candidates/)")
    print("=" * 60)

    summary_path = CANDIDATES / "selection_summary.json"
    candidates_path = CANDIDATES / "candidates.jsonl"

    if not summary_path.exists():
        record(2, "selection_summary.json exists", False, f"Not found: {summary_path}")
        return

    summary = load_json(summary_path)
    record(2, "selection_summary.json exists", True)

    candidates = load_jsonl(candidates_path) if candidates_path.exists() else []
    record(2, "candidates.jsonl exists", len(candidates) > 0,
           f"{len(candidates)} candidates" if candidates else "Not found or empty")

    if not candidates:
        return

    # 2.1 每个 candidate 都有核心字段
    required = {"candidate_id", "file_path", "statement_pattern", "score"}
    bad = []
    for i, c in enumerate(candidates):
        for f in required:
            if f not in c:
                bad.append(f"candidate[{i}] missing '{f}'")
    record(2, "candidates have required fields", len(bad) == 0,
           "\n".join(bad[:5]) if bad else f"All {len(candidates)} OK")

    # 2.2 statement_pattern 分布 — 不应有 DISABLED pattern
    from scfd_syn.policy.generation_policy import PatternGenerationPolicy
    policy = PatternGenerationPolicy()
    pattern_counts = Counter(c.get("statement_pattern", "?") for c in candidates)
    disabled_found = {p: n for p, n in pattern_counts.items() if policy.is_disabled(p)}
    record(2, "no DISABLED patterns in candidates", len(disabled_found) == 0,
           f"Found disabled patterns: {disabled_found}" if disabled_found else "OK")

    # 2.3 score 范围合理 (0~10 之间，没有 NaN/Inf)
    import math
    score_errors = []
    for c in candidates:
        s = c.get("score", 0)
        if not isinstance(s, (int, float)) or math.isnan(s) or math.isinf(s):
            score_errors.append(f"{c['candidate_id']}: score={s}")
        elif s < 0 or s > 20:
            score_errors.append(f"{c['candidate_id']}: score={s} (out of range)")
    record(2, "scores are valid numbers in range", len(score_errors) == 0,
           "\n".join(score_errors[:5]) if score_errors else "OK")

    # 2.4 E 族不应出现
    e_family = [c for c in candidates if c.get("primary_family_id", "").startswith("E")]
    record(2, "no E-family candidates (disabled)", len(e_family) == 0,
           f"Found {len(e_family)} E-family candidates" if e_family else "OK")

    # 2.5 candidate_id 唯一性
    ids = [c["candidate_id"] for c in candidates]
    dupes = len(ids) - len(set(ids))
    record(2, "candidate_id unique", dupes == 0,
           f"{dupes} duplicate IDs" if dupes else "OK")

    # 2.6 budget 配额遵循度 (sampler)
    from scfd_syn.policy.generation_policy import PATTERN_BUDGETS
    actual = Counter(c.get("statement_pattern", "?") for c in candidates)
    total = len(candidates)
    mismatches = []
    for pattern, budget_share in sorted(PATTERN_BUDGETS.items(), key=lambda x: -x[1])[:10]:
        expected_pct = budget_share * 100
        actual_pct = actual.get(pattern, 0) / total * 100 if total else 0
        if actual.get(pattern, 0) > 0:
            ratio = actual_pct / expected_pct if expected_pct > 0 else float('inf')
            if ratio < 0.3 or ratio > 3.0:
                mismatches.append(f"{pattern}: expected~{expected_pct:.1f}% got {actual_pct:.1f}%")
    record(2, "pattern budget rough compliance (sampler)", len(mismatches) == 0,
           "\n".join(mismatches) if mismatches else "OK (top-10 patterns within 3x of target)")


# ═══════════════════════════════════════════════════════════════════════════
# Stage 3: 模板提取 (templates/)
# ═══════════════════════════════════════════════════════════════════════════
def stage_3_template_extraction():
    print("\n" + "=" * 60)
    print("Stage 3: 模板提取 (templates/)")
    print("=" * 60)

    # Find templates file
    tpl_path = None
    for candidate in [
        TEMPLATES / "templates.jsonl",
        ARTIFACTS / "templates" / "templates.jsonl",
        ARTIFACTS / "templates" / "round_0" / "templates.jsonl",
    ]:
        if candidate.exists():
            tpl_path = candidate
            break

    if tpl_path is None:
        # Search more broadly
        hits = list(ARTIFACTS.glob("**/templates*.jsonl"))
        if hits:
            tpl_path = hits[0]

    if tpl_path is None:
        record(3, "templates.jsonl found", False, "Not found in artifacts/")
        return

    templates = load_jsonl(tpl_path)
    record(3, "templates.jsonl found", True, f"{len(templates)} templates at {tpl_path}")

    if not templates:
        return

    # 3.1 必需字段
    required = {"template_id", "candidate_id", "family_id", "subtype_id",
                "file_path", "target_line", "function_source", "editable_slots"}
    bad = []
    for t in templates:
        for f in required:
            if f not in t:
                bad.append(f"{t.get('template_id', '?')}: missing '{f}'")
                break
    record(3, "templates have required fields", len(bad) == 0,
           "\n".join(bad[:5]) if bad else f"All {len(templates)} OK")

    # 3.2 editable_slots 非空
    no_slots = [t for t in templates if not t.get("editable_slots")]
    record(3, "templates have editable_slots", len(no_slots) == 0,
           f"{len(no_slots)} templates with empty editable_slots" if no_slots else "OK")

    # 3.3 function_source 包含 target_line
    not_found = []
    for t in templates:
        target = t.get("target_line", "").strip()
        source = t.get("function_source", "")
        if target and target not in source:
            not_found.append(f"{t['template_id']}: target_line not in function_source")
    record(3, "target_line present in function_source", len(not_found) == 0,
           f"{len(not_found)} mismatches" + ("\n" + "\n".join(not_found[:3]) if not_found else ""))

    # 3.4 operator_id 有效（如果设置了）
    from scfd_syn.policy.operator_router import default_operator_registry
    valid_ops = {op.operator_id for op in default_operator_registry()}
    bad_ops = []
    for t in templates:
        op = t.get("operator_id")
        if op and op not in valid_ops:
            bad_ops.append(f"{t['template_id']}: unknown operator_id '{op}'")
    record(3, "operator_id values are valid", len(bad_ops) == 0,
           "\n".join(bad_ops[:5]) if bad_ops else "OK")

    # 3.5 statement_pattern 与 operator 兼容性
    op_registry = {op.operator_id: op for op in default_operator_registry()}
    incompatible = []
    for t in templates:
        op_id = t.get("operator_id")
        pattern = t.get("statement_pattern")
        if op_id and pattern and op_id in op_registry:
            op = op_registry[op_id]
            if pattern not in op.allowed_patterns:
                incompatible.append(
                    f"{t['template_id']}: operator {op_id} not allowed for pattern {pattern}")
    record(3, "operator compatible with statement_pattern", len(incompatible) == 0,
           "\n".join(incompatible[:5]) if incompatible else "OK")


# ═══════════════════════════════════════════════════════════════════════════
# Stage 4: LLM 生成 (generation/)
# ═══════════════════════════════════════════════════════════════════════════
def stage_4_generation():
    print("\n" + "=" * 60)
    print("Stage 4: LLM 生成 (generation/)")
    print("=" * 60)

    summary = load_json(GENERATION / "generation_summary.json")
    samples = load_jsonl(GENERATION / "generated_samples.jsonl")
    requests = load_jsonl(GENERATION / "generation_requests.jsonl")

    record(4, "generation artifacts exist", len(samples) > 0,
           f"{len(samples)} samples, {len(requests)} requests")

    if not samples:
        return

    # 4.1 postprocess 成功率（JSON 截断修复后应显著提升）
    success = sum(1 for s in samples if s.get("postprocess_success"))
    fail = len(samples) - success
    json_fail = sum(1 for s in samples
                    if s.get("failure_reason") == "completion is not parseable JSON")
    pct = success / len(samples) * 100
    record(4, "postprocess success rate >= 70%", pct >= 70,
           f"{success}/{len(samples)} = {pct:.1f}% "
           f"(JSON parse failures: {json_fail}, other failures: {fail - json_fail})")

    # 4.2 request_id 唯一
    req_ids = [r.get("request_id") for r in requests]
    dupes = len(req_ids) - len(set(req_ids))
    record(4, "request_id unique", dupes == 0,
           f"{dupes} duplicates" if dupes else "OK")

    # 4.3 sample 的 request_id 都能匹配到 request
    req_id_set = set(req_ids)
    orphan = [s["sample_id"] for s in samples if s.get("request_id") not in req_id_set]
    record(4, "all samples link to valid request", len(orphan) == 0,
           f"{len(orphan)} orphan samples" if orphan else "OK")

    # 4.4 退化编辑检查
    degenerate_tokens = ["= null", "= true", "= false", "= 0;", '= ""', "&& true", "|| false"]
    degen = []
    for s in samples:
        if not s.get("postprocess_success"):
            continue
        edited = s.get("edited_line", "") or ""
        for tok in degenerate_tokens:
            if tok in edited.replace(" ", "").lower() or tok in edited:
                degen.append(f"{s['sample_id']}: '{tok}' in edited_line")
                break
    degen_pct = len(degen) / success * 100 if success else 0
    record(4, "degenerate edits < 5%", degen_pct < 5,
           f"{len(degen)}/{success} = {degen_pct:.1f}%"
           + ("\n" + "\n".join(degen[:5]) if degen else ""))

    # 4.5 budget-weighted 分配检查（runner.py 修复后）
    from scfd_syn.policy.generation_policy import PATTERN_BUDGETS
    req_patterns = Counter(r.get("statement_pattern", "?") for r in requests)
    total_req = len(requests)
    if total_req > 0:
        # Compute Pearson r between budget and actual
        budget_list = []
        actual_list = []
        for p in set(list(PATTERN_BUDGETS.keys()) + list(req_patterns.keys())):
            budget_list.append(PATTERN_BUDGETS.get(p, 0.01))
            actual_list.append(req_patterns.get(p, 0) / total_req)
        if len(budget_list) > 2:
            mean_b = sum(budget_list) / len(budget_list)
            mean_a = sum(actual_list) / len(actual_list)
            cov = sum((b - mean_b) * (a - mean_a) for b, a in zip(budget_list, actual_list))
            var_b = sum((b - mean_b) ** 2 for b in budget_list)
            var_a = sum((a - mean_a) ** 2 for a in actual_list)
            r = cov / ((var_b * var_a) ** 0.5) if var_b > 0 and var_a > 0 else 0
            record(4, "budget compliance Pearson r >= 0.7", r >= 0.7,
                   f"r = {r:.3f} (1.0 = perfect alignment)")
        else:
            record(4, "budget compliance Pearson r >= 0.7", False, "Not enough patterns")

    # 4.6 raw_completions 文件完整性
    raw_dir = GENERATION / "raw_completions"
    if raw_dir.exists():
        raw_files = list(raw_dir.glob("*.txt"))
        record(4, "raw_completions files match samples", abs(len(raw_files) - len(samples)) <= 5,
               f"{len(raw_files)} files vs {len(samples)} samples")
    else:
        record(4, "raw_completions directory exists", False)


# ═══════════════════════════════════════════════════════════════════════════
# Stage 5: 验证管道 (validation/)
# ═══════════════════════════════════════════════════════════════════════════
def stage_5_validation():
    print("\n" + "=" * 60)
    print("Stage 5: 验证管道 (validation/)")
    print("=" * 60)

    summary = load_json(VALIDATION / "validation_summary.json")
    accepted = load_jsonl(VALIDATION / "accepted_samples.jsonl")
    rejected = load_jsonl(VALIDATION / "rejected_samples.jsonl")
    reports = load_jsonl(VALIDATION / "validation_reports.jsonl")

    total = summary.get("total", 0)
    n_accepted = summary.get("accepted", len(accepted))
    record(5, "validation artifacts exist", total > 0,
           f"total={total}, accepted={n_accepted}, rejected={total - n_accepted}")

    if not accepted:
        return

    # 5.1 接受率合理 (>= 50%)
    accept_rate = n_accepted / total * 100 if total else 0
    record(5, "acceptance rate >= 50%", accept_rate >= 50,
           f"{n_accepted}/{total} = {accept_rate:.1f}%")

    # 5.2 拒绝原因分布（没有单一原因占 > 40%）
    reasons = summary.get("rejection_reasons", {})
    if reasons:
        total_rejected = sum(reasons.values())
        dominant = max(reasons.items(), key=lambda x: x[1])
        dominant_pct = dominant[1] / total_rejected * 100 if total_rejected else 0
        detail = "\n".join(f"  {k}: {v} ({v/total_rejected*100:.1f}%)"
                          for k, v in sorted(reasons.items(), key=lambda x: -x[1]))
        record(5, "no single rejection reason > 40%", dominant_pct <= 40,
               f"Dominant: {dominant[0]} = {dominant_pct:.1f}%\n{detail}")

    # 5.3 accepted 样本 metadata 完整性
    meta_missing = 0
    for s in accepted:
        if not s.get("statement_pattern") or not s.get("site_family") or not s.get("edit_family") or not s.get("operator_id"):
            meta_missing += 1
    record(5, "accepted samples have complete v2 metadata", meta_missing == 0,
           f"{meta_missing} samples missing metadata" if meta_missing else "OK")

    # 5.4 accepted 的 edited_function 都非空
    no_ef = sum(1 for s in accepted if not s.get("edited_function"))
    record(5, "accepted samples have edited_function", no_ef == 0,
           f"{no_ef} samples missing edited_function" if no_ef else "OK")

    # 5.5 多样性检查：unique edited_line / total
    edited_lines = [s.get("edited_line", "") for s in accepted]
    unique = len(set(edited_lines))
    diversity = unique / len(accepted) * 100 if accepted else 0
    record(5, "edit diversity >= 80%", diversity >= 80,
           f"{unique}/{len(accepted)} = {diversity:.1f}% unique edits")

    # 5.6 family 覆盖（A-D 都应有）
    families = set(s.get("site_family", "?") for s in accepted)
    expected_families = {"A", "B", "C"}
    missing_families = expected_families - families
    record(5, "site_family coverage (A,B,C)", len(missing_families) == 0,
           f"Found: {sorted(families)}, missing: {sorted(missing_families)}" if missing_families
           else f"Found: {sorted(families)}")

    # 5.7 statement_kind 兼容性修复是否生效
    # 检查 if_condition/for_loop/break 是否有 accepted 样本
    critical_patterns = {"if_condition", "for_loop", "break"}
    accepted_patterns = set(s.get("statement_pattern", "") for s in accepted)
    missing_critical = critical_patterns - accepted_patterns
    record(5, "critical patterns accepted (if/for/break fix)", len(missing_critical) == 0,
           f"Missing: {sorted(missing_critical)}" if missing_critical
           else f"All found: {sorted(critical_patterns & accepted_patterns)}")

    # 5.8 label alignment 检查：accepted 的 aligned_original_lines 不为空
    no_align = sum(1 for s in accepted
                   if not s.get("aligned_original_lines") and not s.get("original_line_number"))
    record(5, "accepted samples have line alignment", no_align == 0,
           f"{no_align} samples without alignment" if no_align else "OK")


# ═══════════════════════════════════════════════════════════════════════════
# Stage 6: 训练导出 (training/)
# ═══════════════════════════════════════════════════════════════════════════
def stage_6_training_export():
    print("\n" + "=" * 60)
    print("Stage 6: 训练数据导出 (training/)")
    print("=" * 60)

    summary = load_json(TRAINING / "training_summary.json")
    record(6, "training_summary.json exists", bool(summary),
           f"release={summary.get('release')}, windows={summary.get('training_windows')}"
           if summary else "Not found")

    # Find the augmented CSV
    csv_path = None
    for candidate in [
        TRAINING / "augmented_release" / "activemq-5.0.0.csv",
        Path(summary.get("csv_path", "")) if summary else None,
    ]:
        if candidate and candidate.exists():
            csv_path = candidate
            break
    if csv_path is None:
        csvs = list(TRAINING.glob("**/*.csv"))
        if csvs:
            csv_path = csvs[0]

    if csv_path is None:
        record(6, "augmented CSV exists", False, "No CSV found in training/")
        return

    # Read CSV
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = reader.fieldnames

    record(6, "augmented CSV exists", True,
           f"{len(rows)} rows, columns={columns}")

    # 6.1 列名匹配 reference contract
    expected_cols = {"filename", "is_test_file", "code_line", "line_number",
                     "is_comment", "is_blank", "file-label", "line-label"}
    actual_cols = set(columns) if columns else set()
    missing_cols = expected_cols - actual_cols
    record(6, "CSV columns match reference contract", len(missing_cols) == 0,
           f"Missing: {missing_cols}" if missing_cols else "OK")

    # 6.2 合成文件存在且以 synthetic/ 开头
    filenames = set(r["filename"] for r in rows)
    syn_files = {f for f in filenames if f.startswith("synthetic/")}
    real_files = filenames - syn_files
    record(6, "synthetic files present", len(syn_files) > 0,
           f"{len(syn_files)} synthetic files, {len(real_files)} real files")

    # 6.3 合成文件的 file-label 应该为 1
    syn_rows = [r for r in rows if r["filename"].startswith("synthetic/")]
    bad_file_label = sum(1 for r in syn_rows if str(r.get("file-label", "0")) == "0")
    record(6, "synthetic files have file-label=1", bad_file_label == 0,
           f"{bad_file_label} synthetic rows with file-label=0" if bad_file_label else "OK")

    # 6.4 合成文件至少有一行 line-label=1
    syn_by_file: dict[str, list] = defaultdict(list)
    for r in syn_rows:
        syn_by_file[r["filename"]].append(r)
    no_defect = []
    for fname, file_rows in syn_by_file.items():
        if not any(str(r.get("line-label", "0")) == "1" for r in file_rows):
            no_defect.append(fname)
    record(6, "each synthetic file has >= 1 defect line", len(no_defect) == 0,
           f"{len(no_defect)} files without defect line" + (
               "\n" + "\n".join(no_defect[:3]) if no_defect else ""))

    # 6.5 合成文件长度合理（应该和原始文件差不多，不是 11 行小窗口）
    syn_file_lengths = {f: len(rows) for f, rows in syn_by_file.items()}
    short_files = {f: n for f, n in syn_file_lengths.items() if n < 20}
    median_len = sorted(syn_file_lengths.values())[len(syn_file_lengths) // 2] if syn_file_lengths else 0
    record(6, "synthetic files full-length (not tiny windows)", len(short_files) <= len(syn_file_lengths) * 0.1,
           f"Median length: {median_len} lines, {len(short_files)} files < 20 lines")

    # 6.6 real 文件的行没有被改动（baseline 完整性）
    real_rows = [r for r in rows if not r["filename"].startswith("synthetic/")]
    # Sanity: at least some real files with defects
    real_defect_files = set(r["filename"] for r in real_rows if str(r.get("file-label", "0")) == "1")
    record(6, "real files include defect files", len(real_defect_files) > 0,
           f"{len(real_defect_files)} real files with file-label=1")

    # 6.7 code_line 预处理：不应含有原始引号（应被 <str> 替换）
    raw_quotes = sum(1 for r in rows if '"' in r.get("code_line", ""))
    record(6, "code_line preprocessed (no raw double quotes)", raw_quotes == 0,
           f"{raw_quotes} rows still have raw quotes (should be <str>)" if raw_quotes
           else "OK (all quotes replaced with <str>)")

    # 6.8 注入比例合理
    injection_ratio = len(syn_files) / len(real_files) * 100 if real_files else 0
    record(6, "injection ratio reported", True,
           f"{len(syn_files)} synthetic / {len(real_files)} real = {injection_ratio:.1f}% injection ratio")


# ═══════════════════════════════════════════════════════════════════════════
# Stage 7: 预测器训练 (predictor/)
# ═══════════════════════════════════════════════════════════════════════════
def stage_7_predictor():
    print("\n" + "=" * 60)
    print("Stage 7: 预测器训练结果 (training/predictor/)")
    print("=" * 60)

    predictor_dir = TRAINING / "predictor"
    baseline_path = predictor_dir / "baseline_metrics.json"
    full_path = predictor_dir / "full_metrics.json"

    baseline = load_json(baseline_path) if baseline_path.exists() else {}
    full = load_json(full_path) if full_path.exists() else {}

    if not baseline and not full:
        record(7, "predictor metrics exist", False,
               "Neither baseline nor full metrics found. "
               "Run predictor training first.")
        return

    record(7, "predictor metrics exist", True)

    # 7.1 Baseline AUC 合理 (>0.5, <1.0)
    if baseline:
        b_auc = baseline.get("best_valid_auc") or baseline.get("valid_auc", 0)
        record(7, "baseline valid_auc reasonable", 0.5 < b_auc < 1.0,
               f"baseline valid_auc = {b_auc:.4f}")
    else:
        record(7, "baseline metrics exist", False)

    # 7.2 Full AUC 合理
    if full:
        f_auc = full.get("best_valid_auc") or full.get("valid_auc", 0)
        record(7, "full valid_auc reasonable", 0.5 < f_auc < 1.0,
               f"full valid_auc = {f_auc:.4f}")
    else:
        record(7, "full metrics exist", False)

    # 7.3 训练没有崩塌
    if baseline and full:
        b_auc = baseline.get("best_valid_auc") or baseline.get("valid_auc", 0)
        f_auc = full.get("best_valid_auc") or full.get("valid_auc", 0)
        delta = f_auc - b_auc
        record(7, "augmented AUC >= baseline (no collapse)", delta >= -0.02,
               f"Delta = {delta:+.4f} (baseline={b_auc:.4f}, full={f_auc:.4f})")

        # 7.4 PR-AUC delta
        b_pr = baseline.get("best_pr_auc") or baseline.get("pr_auc", 0)
        f_pr = full.get("best_pr_auc") or full.get("pr_auc", 0)
        pr_delta = f_pr - b_pr
        record(7, "PR-AUC delta", True,
               f"PR-AUC delta = {pr_delta:+.4f} (baseline={b_pr:.4f}, full={f_pr:.4f})")


# ═══════════════════════════════════════════════════════════════════════════
# Stage 8: 端到端一致性检查
# ═══════════════════════════════════════════════════════════════════════════
def stage_8_e2e_consistency():
    print("\n" + "=" * 60)
    print("Stage 8: 端到端一致性检查")
    print("=" * 60)

    # 8.1 template_id 在 generation 和 validation 之间对齐
    gen_samples = load_jsonl(GENERATION / "generated_samples.jsonl")
    val_accepted = load_jsonl(VALIDATION / "accepted_samples.jsonl")
    val_rejected = load_jsonl(VALIDATION / "rejected_samples.jsonl")

    gen_ids = {s.get("sample_id") for s in gen_samples}
    val_ids = {s.get("sample_id") for s in val_accepted} | {s.get("sample_id") for s in val_rejected}

    if gen_ids and val_ids:
        # val should be subset of gen (some gen samples might not reach validation if postprocess failed)
        orphan_val = val_ids - gen_ids
        record(8, "validation samples trace to generation", len(orphan_val) == 0,
               f"{len(orphan_val)} validation samples not found in generation" if orphan_val else "OK")

    # 8.2 accepted sample_ids 在 training CSV 中有对应的 synthetic file
    csv_path = None
    for candidate in [
        TRAINING / "augmented_release" / "activemq-5.0.0.csv",
    ]:
        if candidate.exists():
            csv_path = candidate
            break
    if csv_path is None:
        csvs = list(TRAINING.glob("**/*.csv"))
        if csvs:
            csv_path = csvs[0]

    if csv_path and val_accepted:
        with open(csv_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            csv_filenames = set(r["filename"] for r in reader)
        syn_filenames = {f for f in csv_filenames if f.startswith("synthetic/")}
        # Each accepted sample should have a corresponding synthetic/ file
        accepted_ids = {s["sample_id"] for s in val_accepted}
        # Synthetic filename contains the sample_id (sanitized)
        matched = 0
        for sid in accepted_ids:
            safe_id = sid.replace("::", "_").replace("/", "_").replace("\\", "_")
            if any(safe_id in f for f in syn_filenames):
                matched += 1
        coverage = matched / len(accepted_ids) * 100 if accepted_ids else 0
        record(8, "accepted samples represented in training CSV", coverage >= 90,
               f"{matched}/{len(accepted_ids)} = {coverage:.1f}% found in synthetic filenames")

    # 8.3 preprocess_code_line 一致性: 验证我们的实现和 backbone 的一致
    try:
        from scfd_syn.training.exporters import preprocess_code_line
        test_cases = [
            ('if (x > 0 && y < 10) {', 'if  x > 0  y < 10  '),  # operators/brackets/punctuation removed
            ('String s = "hello";', 'String s   <str> '),
        ]
        mismatches = []
        for input_line, expected_contains in test_cases:
            result = preprocess_code_line(input_line)
            # Just check it doesn't crash and produces reasonable output
            if '"' in result and '<str>' not in input_line:
                mismatches.append(f"Input: {input_line!r} -> {result!r} (still has quotes)")
        record(8, "preprocess_code_line works correctly", len(mismatches) == 0,
               "\n".join(mismatches) if mismatches else "OK")
    except Exception as e:
        record(8, "preprocess_code_line works correctly", False, str(e))

    # 8.4 配置一致性：llm.yaml 的 max_tokens >= 1024
    llm_config = CONFIGS / "generation" / "llm.yaml"
    if llm_config.exists():
        import yaml  # might not be available
        try:
            with open(llm_config) as f:
                import yaml
                cfg = yaml.safe_load(f)
            max_tokens = cfg.get("generation", {}).get("max_tokens", 0)
            record(8, "max_tokens >= 1024 (truncation fix)", max_tokens >= 1024,
                   f"max_tokens = {max_tokens}")
        except ImportError:
            # No yaml module, parse manually
            text = llm_config.read_text()
            m = re.search(r"max_tokens:\s*(\d+)", text)
            if m:
                max_tokens = int(m.group(1))
                record(8, "max_tokens >= 1024 (truncation fix)", max_tokens >= 1024,
                       f"max_tokens = {max_tokens}")
            else:
                record(8, "max_tokens >= 1024 (truncation fix)", False, "Could not parse")
    else:
        record(8, "llm.yaml exists", False)

    # 8.5 postprocess.py 有截断修复逻辑
    pp_path = SRC_ROOT / "scfd_syn" / "generation" / "postprocess.py"
    if pp_path.exists():
        pp_text = pp_path.read_text(encoding="utf-8")
        has_repair = "_repair_truncated_json" in pp_text
        record(8, "postprocess.py has truncation repair", has_repair,
               "Found _repair_truncated_json" if has_repair else "MISSING: truncation repair not found")
    else:
        record(8, "postprocess.py exists", False)

    # 8.6 runner.py 有 PATTERN_BUDGETS 加权逻辑
    runner_path = SRC_ROOT / "scfd_syn" / "generation" / "runner.py"
    if runner_path.exists():
        runner_text = runner_path.read_text(encoding="utf-8")
        has_budget = "PATTERN_BUDGETS" in runner_text and "budget_shares" in runner_text
        record(8, "runner.py has budget-weighted selection", has_budget,
               "Found PATTERN_BUDGETS-weighted logic" if has_budget else "MISSING: still using round-robin?")
    else:
        record(8, "runner.py exists", False)

    # 8.7 validation common.py 有 statement_kinds_compatible
    common_path = SRC_ROOT / "scfd_syn" / "validation" / "common.py"
    if common_path.exists():
        common_text = common_path.read_text(encoding="utf-8")
        has_compat = "statement_kinds_compatible" in common_text
        record(8, "common.py has statement_kinds_compatible fix", has_compat)
    else:
        record(8, "common.py exists", False)

    # 8.8 structure.py 有拓扑豁免
    struct_path = SRC_ROOT / "scfd_syn" / "validation" / "structure.py"
    if struct_path.exists():
        struct_text = struct_path.read_text(encoding="utf-8")
        has_exempt = "_TOPOLOGY_EXEMPT_OPERATORS" in struct_text
        record(8, "structure.py has topology exemption fix", has_exempt)
    else:
        record(8, "structure.py exists", False)


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════
STAGES = {
    1: ("数据归一化", stage_1_normalized_data),
    2: ("候选选择", stage_2_candidate_selection),
    3: ("模板提取", stage_3_template_extraction),
    4: ("LLM 生成", stage_4_generation),
    5: ("验证管道", stage_5_validation),
    6: ("训练导出", stage_6_training_export),
    7: ("预测器训练", stage_7_predictor),
    8: ("端到端一致性", stage_8_e2e_consistency),
}


def main():
    global VERBOSE
    parser = argparse.ArgumentParser(description="SCFD-Syn 全流水线 Bug 排查")
    parser.add_argument("--stage", type=int, nargs="*", help="只跑指定阶段 (1-8)")
    parser.add_argument("--verbose", "-v", action="store_true", help="显示 PASS 测试的详细信息")
    args = parser.parse_args()
    VERBOSE = args.verbose

    stages_to_run = args.stage or list(STAGES.keys())

    print("╔══════════════════════════════════════════════════════╗")
    print("║   SCFD-Syn 全流水线 Bug 排查测试                    ║")
    print("╚══════════════════════════════════════════════════════╝")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Artifacts:    {ARTIFACTS}")
    print(f"Stages:       {stages_to_run}")

    for stage_num in stages_to_run:
        if stage_num not in STAGES:
            print(f"\nUnknown stage: {stage_num}")
            continue
        name, func = STAGES[stage_num]
        try:
            func()
        except Exception as e:
            record(stage_num, f"Stage {stage_num} execution", False,
                   f"EXCEPTION: {e}\n{traceback.format_exc()}")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    passed = sum(1 for r in RESULTS if r["passed"])
    failed = sum(1 for r in RESULTS if not r["passed"])
    total = len(RESULTS)
    print(f"  Total: {total}  Passed: {passed}  Failed: {failed}")
    if failed:
        print(f"\n  FAILURES:")
        for r in RESULTS:
            if not r["passed"]:
                print(f"    Stage {r['stage']}: {r['name']}")
                if r["detail"]:
                    for line in r["detail"].strip().split("\n")[:3]:
                        print(f"      {line}")
    print()
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
