"""Select candidate locations from AST-cached line structures.

Reads normalized data + AST cache, matches against the catalog,
scores each matched line, and emits CandidateLocation records.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from scfd_syn.ast.api import build_file_ast_summary
from scfd_syn.ast.cache import ASTCache
from scfd_syn.ast.schemas import FileASTSummary, LineStructureRecord
from scfd_syn.candidate.scorer import CandidateScorer, ScoringConfig
from scfd_syn.candidate.weights import WeightTable
from scfd_syn.catalog.matcher import match_line
from scfd_syn.catalog.schema import LineMatchResult, TargetCatalog
from scfd_syn.policy.generation_policy import PATTERN_BUDGETS, PatternGenerationPolicy, SiteFamily, classify_statement_pattern
from scfd_syn.policy.operator_router import OperatorRouter
from scfd_syn.safe_call import (
    DEFAULT_SAFE_CALL_BOOSTS,
    DEFAULT_SAFE_CALL_MIN_COUNTS,
    classify_safe_call,
)
from scfd_syn.schemas.candidate import CandidateLocation, EligibleSubtype
from scfd_syn.utils.hash import hash_string
from scfd_syn.utils.io import read_jsonl

logger = logging.getLogger("scfd_syn.candidate")

MAX_AST_SOURCE_LINES = 3000
SELECT_PROGRESS_FILE_INTERVAL = 25
SHALLOW_PROGRESS_LINE_INTERVAL = 50000

GENERATED_PATH_MARKERS = (
    "/gen/",
    "/generated/",
    "/gen-javabean/",
    "/target/generated-sources/",
    "/build/generated/",
)

COMPLEX_GENERATED_FILE_MARKERS = (
    "YyTables.java",
    "thrift_grammar.java",
)


@dataclass(frozen=True)
class ShallowCandidate:
    file_path: str
    original_line_number: int
    source_text: str
    statement_pattern: str
    policy_tier: str
    site_family: str
    edit_family: str
    operator_id: str
    pattern_prior_score: float
    safe_call_safety: str = ""
    safe_call_has_args: bool = False
    safe_call_boost: float = 1.0


def _release_to_project(release: str) -> str:
    parts = release.rsplit("-", 1)
    return parts[0] if len(parts) == 2 else release


def _make_candidate_id(release: str, file_path: str, line: int) -> str:
    return f"{release}::{file_path}::{line}"


def _pick_primary_subtype(
    eligible: list[EligibleSubtype],
    weight_table: WeightTable,
) -> tuple[str, str]:
    """Pick the primary (family_id, subtype_id) for budgeting.

    Chooses the subtype with the highest combined weight.
    """
    if not eligible:
        return "", ""
    best = eligible[0]
    best_score = (
        weight_table.family_weight(best.family_id)
        + weight_table.subtype_weight(best.subtype_id)
    )
    for es in eligible[1:]:
        s = (
            weight_table.family_weight(es.family_id)
            + weight_table.subtype_weight(es.subtype_id)
        )
        if s > best_score:
            best = es
            best_score = s
    return best.family_id, best.subtype_id


def _build_eligible_list(match_result: LineMatchResult) -> list[EligibleSubtype]:
    return [
        EligibleSubtype(
            family_id=m.family_id,
            family_name=m.family_name,
            subtype_id=m.subtype_id,
            subtype_name=m.subtype_name,
            match_reasons=list(m.match_reasons),
        )
        for m in match_result.matched_subtypes()
    ]


def _get_context_lines(
    all_structures: list[LineStructureRecord],
    target_line: int,
    before: int,
    after: int,
) -> tuple[list[str], list[str]]:
    """Extract context lines around target_line from the structure list."""
    by_line: dict[int, str] = {
        ls.original_line_number: ls.source_text
        for ls in all_structures
    }
    ctx_before = [
        by_line.get(target_line - i, "")
        for i in range(before, 0, -1)
    ]
    ctx_after = [
        by_line.get(target_line + i, "")
        for i in range(1, after + 1)
    ]
    return ctx_before, ctx_after


def select_candidates_for_release(
    normalized_dir: Path,
    release: str,
    cache_dir: Path,
    catalog: TargetCatalog,
    weight_table: WeightTable,
    scoring_config: ScoringConfig | None = None,
    pattern_policy: PatternGenerationPolicy | None = None,
    operator_router: OperatorRouter | None = None,
    context_before: int = 5,
    context_after: int = 5,
    limit: int | None = None,
    allow_on_demand_ast: bool = True,
    selection_mode: str = "topk_ast",
    shallow_top_k: int | None = None,
    selection_stats: dict[str, int | str] | None = None,
    enable_safe_call_supply: bool = True,
    safe_call_boosts: dict[str, float] | None = None,
    safe_call_min_counts: dict[str, int] | None = None,
) -> list[CandidateLocation]:
    """Select all eligible candidate locations for one release.

    Steps:
      1. Read normalized files.jsonl to reconstruct source hashes
      2. Load AST cache for each file
      3. Match each code line against catalog
      4. Score matched lines
      5. Build CandidateLocation records
    """
    rel_dir = normalized_dir / release
    files_path = rel_dir / "files.jsonl"
    if not files_path.exists():
        logger.warning("No files.jsonl for release %s", release)
        return []

    project = _release_to_project(release)
    scorer = CandidateScorer(weight_table, scoring_config, pattern_policy=pattern_policy)
    router = operator_router or (OperatorRouter(policy=pattern_policy) if pattern_policy else None)
    ast_cache = ASTCache(cache_dir)
    file_records = read_jsonl(files_path)
    candidates: list[CandidateLocation] = []
    ast_cache_hits = 0
    ast_on_demand = 0
    ast_skipped = 0
    ast_resolution_failed = 0
    shallow_scanned_lines = 0
    shallow_viable_candidates = 0
    skipped_generated_files = 0
    skipped_large_files = 0
    ast_files_parsed: set[str] = set()
    safe_call_boosted = 0
    safe_call_high = 0
    safe_call_medium = 0
    safe_call_low = 0
    safe_call_boosts = safe_call_boosts or DEFAULT_SAFE_CALL_BOOSTS
    safe_call_min_counts = safe_call_min_counts or DEFAULT_SAFE_CALL_MIN_COUNTS

    shallow_allowed: dict[str, set[int]] | None = None
    if selection_mode == "topk_ast":
        top_k = shallow_top_k or 3000
        shallow, shallow_scanned_lines, shallow_skip_stats = _scan_shallow_candidates(
            file_records,
            pattern_policy,
            router,
            top_k=top_k,
            per_file_cap=30,
            enable_safe_call_supply=enable_safe_call_supply,
            safe_call_boosts=safe_call_boosts,
            safe_call_min_counts=safe_call_min_counts,
        )
        skipped_generated_files += shallow_skip_stats["generated"]
        skipped_large_files += shallow_skip_stats["large"]
        shallow_viable_candidates = len(shallow)
        shallow_allowed = {}
        for item in shallow:
            shallow_allowed.setdefault(item.file_path, set()).add(item.original_line_number)
        logger.info(
            "[select:shallow] release=%s scanned_lines=%d viable=%d top_k=%d skipped_generated=%d skipped_large=%d",
            release,
            shallow_scanned_lines,
            shallow_viable_candidates,
            top_k,
            shallow_skip_stats["generated"],
            shallow_skip_stats["large"],
        )
    elif selection_mode not in {"file_on_demand", "cache_only"}:
        raise ValueError(f"Unsupported selection_mode: {selection_mode}")

    count = 0
    for fr in file_records:
        if limit and count >= limit:
            break

        source_lines = fr.get("lines", [])
        total_lines = fr.get("total_lines", 0)
        file_path = fr.get("file_path", "")
        skip_reason = _skip_file_reason(file_path, total_lines)
        if skip_reason:
            if skip_reason == "generated":
                skipped_generated_files += 1 if selection_mode != "topk_ast" else 0
            elif skip_reason == "large":
                skipped_large_files += 1 if selection_mode != "topk_ast" else 0
            ast_skipped += 1
            count += 1
            if count % SELECT_PROGRESS_FILE_INTERVAL == 0:
                logger.info(
                    "[select:progress] release=%s files=%d candidates=%d cache_hits=%d ast_on_demand=%d skipped=%d",
                    release,
                    count,
                    len(candidates),
                    ast_cache_hits,
                    ast_on_demand,
                    ast_skipped,
                )
            continue
        full_source_lines = [""] * total_lines
        for ln in source_lines:
            idx = ln["original_line_number"] - 1
            if idx < len(full_source_lines):
                full_source_lines[idx] = ln["source_text"]
        full_source = "\n".join(full_source_lines)
        source_hash = hash_string(full_source)
        allowed_lines = shallow_allowed.get(fr["file_path"], set()) if shallow_allowed is not None else None
        if shallow_allowed is not None and not allowed_lines:
            count += 1
            continue

        summary = ast_cache.get(source_hash)
        if summary is not None:
            ast_cache_hits += 1
        elif allow_on_demand_ast and selection_mode != "cache_only" and (
            allowed_lines is not None or _file_has_viable_policy_line(source_lines, pattern_policy, router)
        ):
            summary = _build_on_demand_summary(fr, full_source, release)
            ast_cache.put(summary)
            ast_on_demand += 1
            ast_files_parsed.add(fr["file_path"])
        else:
            ast_skipped += 1
            count += 1
            continue

        if not summary.line_structures:
            count += 1
            continue

        for ls in summary.line_structures:
            if allowed_lines is not None and ls.original_line_number not in allowed_lines:
                continue
            if ls.is_comment or ls.is_blank:
                continue
            statement_pattern = classify_statement_pattern(ls.source_text)
            safe_call_info = classify_safe_call(statement_pattern, ls.source_text, safe_call_boosts)
            policy_entry = pattern_policy.entry_for(statement_pattern) if pattern_policy else None
            if policy_entry and policy_entry.is_disabled:
                continue
            if policy_entry and policy_entry.site_family == SiteFamily.E:
                continue

            match_result = match_line(ls, catalog)
            if not match_result.is_matched:
                if allowed_lines is not None:
                    ast_resolution_failed += 1
                continue

            eligible = _build_eligible_list(match_result)
            primary_fam, primary_sub = _pick_primary_subtype(eligible, weight_table)

            total_reasons = sum(len(e.match_reasons) for e in eligible)
            breakdown = scorer.score(
                primary_family_id=primary_fam,
                primary_subtype_id=primary_sub,
                n_match_reasons=total_reasons,
                n_eligible_subtypes=len(eligible),
                file_path=ls.file_path,
                function_id=ls.function_ctx.function_id if ls.function_ctx else "",
                statement_pattern=statement_pattern,
            )
            score = breakdown.total
            if enable_safe_call_supply and safe_call_info.is_boosted:
                score = round(score * safe_call_info.score_boost, 4)
                safe_call_boosted += 1
            if safe_call_info.safety == "high":
                safe_call_high += 1
            elif safe_call_info.safety == "medium":
                safe_call_medium += 1
            elif safe_call_info.safety == "low":
                safe_call_low += 1
            scorer.update_counts(
                primary_sub,
                ls.file_path,
                ls.function_ctx.function_id if ls.function_ctx else "",
            )

            ctx_before_lines, ctx_after_lines = _get_context_lines(
                summary.line_structures,
                ls.original_line_number,
                context_before,
                context_after,
            )
            routed = router.select_operator(statement_pattern, context={"source_line": ls.source_text}) if router else None
            if router and routed is None:
                if allowed_lines is not None:
                    ast_resolution_failed += 1
                continue

            cand = CandidateLocation(
                candidate_id=_make_candidate_id(release, ls.file_path, ls.original_line_number),
                project=project,
                release=release,
                file_path=ls.file_path,
                original_line_number=ls.original_line_number,
                filtered_line_number=ls.filtered_line_number,
                function_id=ls.function_ctx.function_id if ls.function_ctx else "",
                function_name=ls.function_ctx.function_name if ls.function_ctx else "",
                function_source=ls.function_ctx.function_source if ls.function_ctx else "",
                source_line=ls.source_text,
                statement_kind=ls.statement_kind,
                node_type=ls.covering_node.node_type if ls.covering_node else "",
                parent_type=ls.parent_node_type,
                role_in_parent=ls.role_in_parent,
                eligible_families=sorted({e.family_id for e in eligible}),
                eligible_subtypes=eligible,
                primary_family_id=primary_fam,
                primary_subtype_id=primary_sub,
                statement_pattern=statement_pattern,
                site_family=policy_entry.site_family.value if policy_entry else "",
                policy_tier=policy_entry.tier.value if policy_entry else "",
                defect_count=policy_entry.defect_count if policy_entry else 0,
                clean_count=policy_entry.clean_count if policy_entry else 0,
                discriminability=policy_entry.discriminability if policy_entry else 0.0,
                lift=policy_entry.lift if policy_entry else 1.0,
                pattern_prior_score=breakdown.pattern_prior_score,
                safe_call_safety=safe_call_info.safety,
                safe_call_has_args=bool(safe_call_info.signature and safe_call_info.signature.has_args),
                safe_call_boost=safe_call_info.score_boost if enable_safe_call_supply else 1.0,
                edit_family=routed.operator.edit_family.value if routed else "",
                operator_id=routed.operator.operator_id if routed else "",
                operator_requires_ast=routed.operator.requires_ast if routed else False,
                operator_requires_context=routed.operator.requires_context if routed else False,
                score=score,
                score_breakdown=breakdown,
                symbol_context=ls.identifiers[:20],
                context_before=ctx_before_lines,
                context_after=ctx_after_lines,
                depth=ls.depth,
                line_label=ls.line_label,
                file_label=ls.file_label,
            )
            candidates.append(cand)

        count += 1
        if count % SELECT_PROGRESS_FILE_INTERVAL == 0:
            logger.info(
                "[select:progress] release=%s files=%d candidates=%d cache_hits=%d ast_on_demand=%d skipped=%d",
                release,
                count,
                len(candidates),
                ast_cache_hits,
                ast_on_demand,
                ast_skipped,
            )

    logger.info(
        "[select] release=%s files=%d candidates=%d mode=%s shallow_scanned=%d shallow_viable=%d ast_cache_hits=%d ast_on_demand=%d ast_skipped=%d ast_resolution_failed=%d ast_files_parsed=%d skipped_generated=%d skipped_large=%d",
        release, count, len(candidates), selection_mode, shallow_scanned_lines, shallow_viable_candidates,
        ast_cache_hits, ast_on_demand, ast_skipped, ast_resolution_failed, len(ast_files_parsed),
        skipped_generated_files, skipped_large_files,
    )
    if selection_stats is not None:
        selection_stats.update({
            "selection_mode": selection_mode,
            "shallow_scanned_lines": shallow_scanned_lines,
            "shallow_viable_candidates": shallow_viable_candidates,
            "ast_resolved_candidates": len(candidates),
            "ast_resolution_failed": ast_resolution_failed,
            "ast_files_parsed": len(ast_files_parsed),
            "ast_cache_hits": ast_cache_hits,
            "ast_on_demand": ast_on_demand,
            "ast_skipped": ast_skipped,
            "skipped_generated_files": skipped_generated_files,
            "skipped_large_files": skipped_large_files,
            "safe_call_boosted_candidates": safe_call_boosted,
            "safe_call_high_candidates": safe_call_high,
            "safe_call_medium_candidates": safe_call_medium,
            "safe_call_low_candidates": safe_call_low,
        })
    return candidates


def _scan_shallow_candidates(
    file_records: list[dict],
    pattern_policy: PatternGenerationPolicy | None,
    router: OperatorRouter | None,
    *,
    top_k: int,
    per_file_cap: int,
    enable_safe_call_supply: bool = True,
    safe_call_boosts: dict[str, float] | None = None,
    safe_call_min_counts: dict[str, int] | None = None,
) -> tuple[list[ShallowCandidate], int, dict[str, int]]:
    scanned = 0
    candidates: list[ShallowCandidate] = []
    file_counts: Counter[str] = Counter()
    skip_stats = {"generated": 0, "large": 0}
    next_progress = SHALLOW_PROGRESS_LINE_INTERVAL
    safe_call_boosts = safe_call_boosts or DEFAULT_SAFE_CALL_BOOSTS
    safe_call_min_counts = safe_call_min_counts or DEFAULT_SAFE_CALL_MIN_COUNTS
    for fr in file_records:
        file_path = fr.get("file_path", "")
        skip_reason = _skip_file_reason(file_path, int(fr.get("total_lines", 0)))
        if skip_reason:
            skip_stats[skip_reason] += 1
            continue
        for ln in fr.get("lines", []):
            if ln.get("is_comment") or ln.get("is_blank"):
                continue
            scanned += 1
            if scanned >= next_progress:
                logger.info(
                    "[select:shallow-progress] scanned_lines=%d viable_so_far=%d skipped_generated=%d skipped_large=%d",
                    scanned,
                    len(candidates),
                    skip_stats["generated"],
                    skip_stats["large"],
                )
                next_progress += SHALLOW_PROGRESS_LINE_INTERVAL
            if file_counts[file_path] >= per_file_cap:
                continue
            source_text = ln.get("source_text", "")
            pattern = classify_statement_pattern(source_text)
            safe_call_info = classify_safe_call(pattern, source_text, safe_call_boosts)
            entry = pattern_policy.entry_for(pattern) if pattern_policy else None
            if entry and (entry.is_disabled or entry.site_family == SiteFamily.E):
                continue
            routed = router.select_operator(pattern, context={"source_line": source_text}) if router else None
            if router and routed is None:
                continue
            score = pattern_policy.pattern_prior_score(pattern) if pattern_policy else 1.0
            if enable_safe_call_supply and safe_call_info.is_boosted:
                score = round(score * safe_call_info.score_boost, 4)
            candidates.append(ShallowCandidate(
                file_path=file_path,
                original_line_number=ln["original_line_number"],
                source_text=source_text,
                statement_pattern=pattern,
                policy_tier=entry.tier.value if entry else "",
                site_family=entry.site_family.value if entry else "",
                edit_family=routed.operator.edit_family.value if routed else "",
                operator_id=routed.operator.operator_id if routed else "",
                pattern_prior_score=score,
                safe_call_safety=safe_call_info.safety,
                safe_call_has_args=bool(safe_call_info.signature and safe_call_info.signature.has_args),
                safe_call_boost=safe_call_info.score_boost if enable_safe_call_supply else 1.0,
            ))
            file_counts[file_path] += 1
    return _select_shallow_topk(candidates, top_k, pattern_policy, safe_call_min_counts if enable_safe_call_supply else None), scanned, skip_stats


def _skip_file_reason(file_path: str, total_lines: int) -> str | None:
    normalized_path = file_path.replace("\\", "/")
    lowered = normalized_path.lower()
    if any(marker in lowered for marker in GENERATED_PATH_MARKERS):
        return "generated"
    if any(marker.lower() in lowered for marker in COMPLEX_GENERATED_FILE_MARKERS):
        return "generated"
    if total_lines > MAX_AST_SOURCE_LINES:
        return "large"
    return None


def _select_shallow_topk(
    candidates: list[ShallowCandidate],
    top_k: int,
    pattern_policy: PatternGenerationPolicy | None = None,
    safe_call_min_counts: dict[str, int] | None = None,
) -> list[ShallowCandidate]:
    by_pattern: dict[str, list[ShallowCandidate]] = {}
    for item in candidates:
        by_pattern.setdefault(item.statement_pattern, []).append(item)
    for items in by_pattern.values():
        items.sort(key=lambda item: (-item.pattern_prior_score, item.file_path, item.original_line_number))

    selected: list[ShallowCandidate] = []
    selected_keys: set[tuple[str, int]] = set()

    if safe_call_min_counts:
        for pattern, minimum in safe_call_min_counts.items():
            if minimum <= 0:
                continue
            scaled_minimum = max(1, int(round(minimum * min(top_k, 3000) / 3000)))
            items = [
                item for item in by_pattern.get(pattern, [])
                if item.safe_call_safety == "high" and item.safe_call_has_args
            ]
            items.sort(key=lambda item: (-item.pattern_prior_score, -item.safe_call_boost, item.file_path, item.original_line_number))
            filled = 0
            for item in items:
                key = (item.file_path, item.original_line_number)
                if key in selected_keys:
                    continue
                selected.append(item)
                selected_keys.add(key)
                filled += 1
                if len(selected) >= top_k or filled >= scaled_minimum:
                    break
            if len(selected) >= top_k:
                return selected

    for pattern, budget in _budget_items(pattern_policy):
        items = by_pattern.get(pattern, [])
        if not items:
            continue
        cap = max(1, int(round(top_k * budget)))
        for item in items[:cap]:
            key = (item.file_path, item.original_line_number)
            if key not in selected_keys:
                selected.append(item)
                selected_keys.add(key)
            if len(selected) >= top_k:
                return selected

    remainder = sorted(candidates, key=lambda item: (-item.pattern_prior_score, item.file_path, item.original_line_number))
    for item in remainder:
        key = (item.file_path, item.original_line_number)
        if key in selected_keys:
            continue
        selected.append(item)
        selected_keys.add(key)
        if len(selected) >= top_k:
            break
    return selected


def _budget_items(pattern_policy: PatternGenerationPolicy | None = None) -> list[tuple[str, float]]:
    if pattern_policy is None:
        return sorted(PATTERN_BUDGETS.items(), key=lambda pair: -pair[1])
    if pattern_policy.budget_source == "project":
        items = [
            (pattern, entry.budget)
            for pattern, entry in pattern_policy.entries.items()
            if entry.budget > 0 and not entry.is_disabled
        ]
    else:
        items = [
            (pattern, entry.budget)
            for pattern, entry in pattern_policy.entries.items()
            if entry.budget > 0
        ]
        seen = {pattern for pattern, _budget in items}
        items.extend((pattern, budget) for pattern, budget in PATTERN_BUDGETS.items() if pattern not in seen)
    return sorted(items, key=lambda pair: -pair[1])


def _build_on_demand_summary(fr: dict, full_source: str, release: str) -> FileASTSummary:
    source_lines = fr.get("lines", [])
    return build_file_ast_summary(
        source=full_source,
        file_path=fr["file_path"],
        release=release,
        lines_meta=[
            {
                "original_line_number": ln["original_line_number"],
                "filtered_line_number": ln.get("filtered_line_number"),
                "source_text": ln.get("source_text", ""),
                "is_comment": ln.get("is_comment", False),
                "is_blank": ln.get("is_blank", False),
                "line_label": ln.get("line_label", False),
                "file_label": fr.get("file_label", False),
            }
            for ln in source_lines
        ],
    )


def _file_has_viable_policy_line(
    source_lines: list[dict],
    pattern_policy: PatternGenerationPolicy | None,
    router: OperatorRouter | None,
) -> bool:
    if pattern_policy is None:
        return True
    for ln in source_lines:
        if ln.get("is_comment") or ln.get("is_blank"):
            continue
        pattern = classify_statement_pattern(ln.get("source_text", ""))
        entry = pattern_policy.entry_for(pattern)
        if entry.is_disabled or entry.site_family == SiteFamily.E:
            continue
        if router and not router.select_operator(pattern, context={"source_line": ln.get("source_text", "")}):
            continue
        return True
    return False
