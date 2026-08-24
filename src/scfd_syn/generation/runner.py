"""Generation runner for StructuralTemplate-controlled local edits."""

from __future__ import annotations

import concurrent.futures
import json
import signal
import threading
from pathlib import Path
import re
from typing import Any

from pydantic import BaseModel, Field

from scfd_syn.candidate.weights import WeightTable
from scfd_syn.generation.client import LLMAuthenticationError, LLMClient, LLMCompletion
from scfd_syn.generation.directive_builder import build_directive
from scfd_syn.generation.example_pool import ExamplePool
from scfd_syn.generation.postprocess import postprocess_completion
from scfd_syn.generation.prompt_builder import build_generation_request
from scfd_syn.safe_call import CALL_PATTERNS, call_identity_changed, no_arg_call_mutated
from scfd_syn.schemas.generation import GeneratedSample, GenerationRequest
from scfd_syn.schemas.template import StructuralTemplate
from scfd_syn.utils.hash import hash_string
from scfd_syn.utils.io import read_jsonl, write_json, write_jsonl
from scfd_syn.utils.logging import get_generation_logger

# Global shutdown event -- checked by worker threads so they abort
# quickly after Ctrl+C instead of blocking on a 180-second HTTP timeout.
_shutdown_event = threading.Event()


class GenerationRunConfig(BaseModel):
    round_index: int = 0
    strategy: str = "slot_local_defect"
    examples_per_prompt: int = 3
    temperature: float = 0.8
    max_tokens: int = 512
    limit: int | None = None
    project_profile_path: Path | None = None
    include_failed_templates: bool = False
    max_workers: int = 3
    retry_temperature_step: float = Field(default=0.05, ge=0.0)


class GenerationRunResult(BaseModel):
    total_templates: int = 0
    generated: int = 0
    postprocess_failed: int = 0
    artifact_dir: Path


def load_templates(path: Path) -> list[StructuralTemplate]:
    return [StructuralTemplate(**record) for record in read_jsonl(path)]


def run_generation(
    templates: list[StructuralTemplate],
    client: LLMClient,
    *,
    example_pool: ExamplePool | None = None,
    weight_table: WeightTable | None = None,
    config: GenerationRunConfig | None = None,
    output_dir: Path | None = None,
) -> tuple[list[GenerationRequest], list[GeneratedSample], dict[str, Any]]:
    """Generate samples for a list of templates.

    When *output_dir* is provided, each completed sample is **immediately**
    appended to ``generated_samples.jsonl`` and its raw completion written
    to ``raw_completions/``.  This way, if the run is interrupted, all
    samples finished so far are already on disk.
    """
    cfg = config or GenerationRunConfig()
    pool = example_pool or ExamplePool()
    logger = get_generation_logger()

    # -- prepare incremental save paths --
    _samples_path: Path | None = None
    _raw_dir: Path | None = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        _samples_path = output_dir / "generated_samples.jsonl"
        _raw_dir = output_dir / "raw_completions"
        _raw_dir.mkdir(parents=True, exist_ok=True)
        # Truncate file so a fresh run doesn't append to stale data
        _samples_path.write_text("", encoding="utf-8")
    # Lock for thread-safe file appends
    _save_lock = threading.Lock()

    def _save_sample_incremental(sample: GeneratedSample) -> None:
        """Append one sample to disk immediately (thread-safe)."""
        if _samples_path is None:
            return
        record = _dump(sample)
        with _save_lock:
            with open(_samples_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if _raw_dir is not None and sample.raw_completion:
                fname = _safe_filename(sample.sample_id) + ".txt"
                (_raw_dir / fname).write_text(sample.raw_completion, encoding="utf-8")

    eligible_templates = [tpl for tpl in templates if cfg.include_failed_templates or tpl.extraction_success]
    selected, budget_source = _select_templates_for_generation(
        eligible_templates,
        cfg.limit,
        project_profile_path=cfg.project_profile_path,
    )

    requests: list[GenerationRequest] = []
    for template in selected:
        directive = build_directive(template, weight_table=weight_table, strategy=cfg.strategy)
        examples = pool.retrieve(template.family_id, template.subtype_id, k=cfg.examples_per_prompt)
        request = build_generation_request(
            template, directive, examples,
            round_index=cfg.round_index,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
        )
        requests.append(request)

    # Save requests immediately so we know what was planned
    if output_dir is not None:
        write_jsonl(output_dir / "generation_requests.jsonl", [_dump(r) for r in requests])

    # Reset shutdown event for this run
    _shutdown_event.clear()

    # Failure reasons that benefit from an automatic retry with slightly
    # higher temperature.  These are "soft" failures where the LLM produced
    # structurally valid JSON but the content was degenerate/no-op/broken.
    _RETRYABLE_REASONS = frozenset({
        "degenerate context-free edit",
        "missing edited_function",
        "completion is not parseable JSON",
    })

    def _is_retryable(sample: GeneratedSample) -> bool:
        if sample.postprocess_success:
            return False
        reason = sample.failure_reason or ""
        # Direct match on known retryable reasons
        if reason in _RETRYABLE_REASONS:
            return True
        # Match partial patterns for no-op, unbalanced, not parseable
        for pat in ("no-op", "unbalanced delimiters", "not parseable"):
            if pat in reason:
                return True
        return False

    def _generate_one(req: GenerationRequest) -> GeneratedSample:
        if _shutdown_event.is_set():
            raise InterruptedError("shutdown requested")
        max_retries = 2
        for attempt in range(max_retries + 1):
            try:
                # Bump temperature slightly on retries to get different output
                if attempt > 0 and cfg.retry_temperature_step > 0:
                    retry_req = GenerationRequest(
                        **{
                            **req.model_dump(),
                            "temperature": min(
                                req.temperature + cfg.retry_temperature_step * attempt,
                                1.0,
                            ),
                        }
                    )
                    completion = client.generate(retry_req)
                else:
                    completion = client.generate(req)
                sample = _sample_from_completion(req, completion)
                if sample.postprocess_success or attempt == max_retries:
                    if attempt > 0 and sample.postprocess_success:
                        logger.info("retry %d succeeded for template=%s", attempt, req.template_id)
                    return sample
                if _is_retryable(sample) and not _shutdown_event.is_set():
                    logger.info(
                        "retry %d/%d for template=%s reason=%s",
                        attempt + 1, max_retries, req.template_id, sample.failure_reason,
                    )
                    continue
                return sample
            except LLMAuthenticationError:
                raise
            except InterruptedError:
                raise
            except Exception as exc:  # noqa: BLE001
                if attempt == max_retries:
                    return _failure_sample(req, exc)
                logger.info("retry %d/%d for template=%s after error: %s", attempt + 1, max_retries, req.template_id, exc)
        return _failure_sample(req, RuntimeError("exhausted retries"))

    workers = min(cfg.max_workers, len(requests)) or 1
    result_by_idx: dict[int, GeneratedSample] = {}
    interrupted = False

    # Install SIGINT handler that sets the shutdown event instead of
    # raising KeyboardInterrupt inside a random thread.
    original_sigint = signal.getsignal(signal.SIGINT)

    def _sigint_handler(signum, frame):
        nonlocal interrupted
        if interrupted:
            # Second Ctrl+C -- force exit immediately
            logger.warning("Force quit (second interrupt)")
            import os
            os._exit(1)
        interrupted = True
        _shutdown_event.set()
        logger.warning("Interrupt received -- stopping after current API calls finish "
                       "(press Ctrl+C again to force quit)")

    signal.signal(signal.SIGINT, _sigint_handler)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_generate_one, req): idx for idx, req in enumerate(requests)}
            for future in concurrent.futures.as_completed(futures):
                idx = futures[future]
                try:
                    sample = future.result()
                    result_by_idx[idx] = sample
                    # ---- incremental save ----
                    _save_sample_incremental(sample)
                    logger.info(
                        "generated sample %s template=%s success=%s [%d/%d]",
                        sample.sample_id, requests[idx].template_id,
                        sample.postprocess_success, len(result_by_idx), len(requests),
                    )
                except Exception as exc:
                    fail = _failure_sample(requests[idx], exc)
                    result_by_idx[idx] = fail
                    _save_sample_incremental(fail)
                    logger.warning(
                        "generation failed template=%s: %s [%d/%d]",
                        requests[idx].template_id, exc, len(result_by_idx), len(requests),
                    )

                if _shutdown_event.is_set():
                    logger.warning("Cancelling remaining %d futures...",
                                   len(requests) - len(result_by_idx))
                    for f in futures:
                        f.cancel()
                    break
    finally:
        # Restore original SIGINT handler
        signal.signal(signal.SIGINT, original_sigint)

    # Build samples list -- use failure stubs for any that didn't complete
    samples: list[GeneratedSample] = []
    for i in range(len(requests)):
        if i in result_by_idx:
            samples.append(result_by_idx[i])
        else:
            stub = _failure_sample(requests[i], InterruptedError("cancelled by user"))
            samples.append(stub)
            _save_sample_incremental(stub)

    summary = {
        "total_templates": len(templates),
        "selected_templates": len(selected),
        "template_selection_budget_source": budget_source,
        "generated": len(result_by_idx),
        "total_with_stubs": len(samples),
        "postprocess_failed": sum(1 for s in samples if not s.postprocess_success),
        "interrupted": interrupted,
        "completed_before_interrupt": len(result_by_idx),
        "per_subtype": _count_by_subtype(samples),
        "per_statement_pattern": _count_field(samples, "statement_pattern"),
        "per_operator": _count_field(samples, "operator_id"),
        "missing_v2_metadata": sum(
            1 for s in samples
            if not s.statement_pattern or not s.operator_id or not s.edit_family
        ),
    }

    # Write final summary
    if output_dir is not None:
        write_json(output_dir / "generation_summary.json", summary)

    return requests, samples, summary


def _select_templates_for_generation(
    templates: list[StructuralTemplate],
    limit: int | None,
    *,
    project_profile_path: Path | None = None,
) -> tuple[list[StructuralTemplate], str]:
    """Select templates using the active pattern budget allocation.

    Phase 1 -- allocate slots proportional to budget share.
    Phase 2 -- redistribute unfilled slots proportionally.
    Phase 3 -- pick highest-scored templates within each pattern.
    """
    if limit is None or len(templates) <= limit:
        source = "project" if project_profile_path else "global"
        return templates, source

    buckets: dict[str, list[StructuralTemplate]] = {}
    for template in templates:
        key = template.statement_pattern or template.operator_id or template.subtype_id
        buckets.setdefault(key, []).append(template)
    for items in buckets.values():
        items.sort(key=lambda t: getattr(t, "score", 0) or 0, reverse=True)

    budget_shares, budget_source = _template_budget_shares(
        buckets.keys(),
        project_profile_path=project_profile_path,
    )
    total_share = sum(max(share, 0.0) for share in budget_shares.values()) or 1.0

    allocation: dict[str, int] = {}
    allocated_total = 0
    for pattern, share in budget_shares.items():
        if share <= 0:
            allocation[pattern] = 0
            continue
        n = max(1, int(round(limit * share / total_share)))
        n = min(n, len(buckets[pattern]))
        allocation[pattern] = n
        allocated_total += n

    if allocated_total > limit:
        over = allocated_total - limit
        for pattern in sorted(allocation, key=lambda p: budget_shares[p]):
            if over <= 0:
                break
            can_trim = allocation[pattern] - 1
            trimmed = min(can_trim, over)
            allocation[pattern] -= trimmed
            over -= trimmed
            allocated_total -= trimmed

    if allocated_total < limit:
        remaining = limit - allocated_total
        expandable = {
            p: len(buckets[p]) - allocation[p]
            for p in allocation
            if budget_shares.get(p, 0.0) > 0 and len(buckets[p]) > allocation[p]
        }
        if expandable:
            exp_share = sum(budget_shares[p] for p in expandable) or 1.0
            while remaining > 0 and expandable:
                gave_any = False
                for pat in sorted(expandable, key=lambda p: -budget_shares[p]):
                    if remaining <= 0:
                        break
                    headroom = len(buckets[pat]) - allocation[pat]
                    if headroom <= 0:
                        continue
                    extra = max(1, int(round(remaining * budget_shares[pat] / exp_share)))
                    extra = min(extra, headroom, remaining)
                    allocation[pat] += extra
                    remaining -= extra
                    gave_any = True
                    if len(buckets[pat]) <= allocation[pat]:
                        expandable.pop(pat, None)
                        exp_share = sum(budget_shares[p] for p in expandable) or 1.0
                if not gave_any:
                    break

    selected: list[StructuralTemplate] = []
    for pattern, n in allocation.items():
        selected.extend(buckets[pattern][:n])

    if len(selected) < limit:
        selected_ids = {id(t) for t in selected}
        rest = sorted(
            [t for t in templates if id(t) not in selected_ids],
            key=lambda t: getattr(t, "score", 0) or 0,
            reverse=True,
        )
        for t in rest:
            if len(selected) >= limit:
                break
            selected.append(t)

    return selected[:limit], budget_source


def _template_budget_shares(
    patterns: Any,
    *,
    project_profile_path: Path | None = None,
) -> tuple[dict[str, float], str]:
    from scfd_syn.policy.generation_policy import PATTERN_BUDGETS, default_pattern_generation_policy

    pattern_list = list(patterns)
    if project_profile_path:
        policy = default_pattern_generation_policy(project_profile_path=project_profile_path)
        if policy.budget_source == "project":
            return {
                pattern: max(policy.entry_for(pattern).budget, 0.0)
                for pattern in pattern_list
            }, "project"
    return {
        pattern: PATTERN_BUDGETS.get(pattern, 0.01)
        for pattern in pattern_list
    }, "global"


def run_generation_from_artifacts(
    templates_path: Path, output_dir: Path, client: LLMClient, *,
    example_pool: ExamplePool | None = None,
    weight_table: WeightTable | None = None,
    config: GenerationRunConfig | None = None,
) -> tuple[list[GeneratedSample], dict[str, Any], dict[str, Path]]:
    templates = load_templates(templates_path)
    requests, samples, summary = run_generation(
        templates, client,
        example_pool=example_pool, weight_table=weight_table, config=config,
        output_dir=output_dir,
    )
    # Artifacts are already saved incrementally, but return paths for
    # compatibility with callers that expect them.
    paths = {
        "requests": output_dir / "generation_requests.jsonl",
        "samples": output_dir / "generated_samples.jsonl",
        "summary": output_dir / "generation_summary.json",
    }
    return samples, summary, paths


def export_generation_artifacts(
    requests: list[GenerationRequest], samples: list[GeneratedSample],
    summary: dict[str, Any], output_dir: Path,
) -> dict[str, Path]:
    """Batch export (kept for backward compatibility / offline re-export)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir / "raw_completions"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for sample in samples:
        fname = _safe_filename(sample.sample_id) + ".txt"
        (raw_dir / fname).write_text(sample.raw_completion, encoding="utf-8")
    paths = {
        "requests": write_jsonl(output_dir / "generation_requests.jsonl", [_dump(r) for r in requests]),
        "samples": write_jsonl(output_dir / "generated_samples.jsonl", [_dump(s) for s in samples]),
        "summary": write_json(output_dir / "generation_summary.json", summary),
    }
    return paths


def _failure_sample(request: GenerationRequest, exc: Exception) -> GeneratedSample:
    sid = "gen::" + hash_string(request.request_id + ":" + type(exc).__name__)[:16]
    return GeneratedSample(
        sample_id=sid,
        request_id=request.request_id,
        catalog_ref=request.catalog_ref,
        raw_completion="",
        edited_line=None,
        edited_function=None,
        changed_lines=[],
        metadata={"error_type": type(exc).__name__, "error_message": str(exc)},
        statement_pattern=request.statement_pattern,
        site_family=request.site_family,
        edit_family=request.edit_family,
        operator_id=request.operator_id,
        postprocess_success=False,
        failure_reason=f"llm_error: {type(exc).__name__}: {exc}",
        prompt_text=request.prompt_text,
        generation_time_sec=0.0,
        model_name="",
        round_index=request.round_index,
    )


def _sample_from_completion(request: GenerationRequest, completion: LLMCompletion) -> GeneratedSample:
    parsed = postprocess_completion(completion.raw_completion)
    metadata = dict(parsed.metadata)
    metadata.setdefault("api_usage", dict(completion.usage or {}))
    metadata.setdefault("api_retries_used", completion.retries_used)
    metadata.setdefault("template_id", request.template_id)
    metadata.setdefault("statement_pattern", request.statement_pattern)
    metadata.setdefault("site_family", request.site_family)
    metadata.setdefault("edit_family", request.edit_family)
    metadata.setdefault("operator", request.operator_id)
    metadata.setdefault("operator_id", request.operator_id)
    snapshot = request.template_snapshot or {}
    metadata.setdefault("before", snapshot.get("target_line", ""))
    if parsed.edited_line is not None:
        metadata.setdefault("after", parsed.edited_line)
    supplied_operator = parsed.metadata.get("operator") or parsed.metadata.get("operator_id")
    op_mismatch = bool(request.operator_id and supplied_operator and supplied_operator != request.operator_id)

    # --- System-rebuild edited_function from template + before/after ---
    # Instead of trusting the LLM's complete edited_function (which often
    # has unbalanced delimiters or parse errors), rebuild it by applying
    # the before→after substitution to the original function_source.
    edited_function = parsed.edited_function
    rebuilt = _rebuild_edited_function(request, parsed, metadata)
    if rebuilt is not None:
        edited_function = rebuilt
        metadata["edited_function_source"] = "system_rebuilt"
    elif edited_function:
        metadata["edited_function_source"] = "llm_raw"

    # Check for no-op: if after == before, LLM didn't actually change anything
    before_line = metadata.get("before", "")
    after_line = metadata.get("after", "")
    is_noop = (
        parsed.success
        and before_line
        and after_line
        and before_line.strip() == after_line.strip()
    )

    degenerate = _has_degenerate_edit(parsed.edited_line or "")
    unsafe_call_mutation = _has_unsafe_call_mutation(request, metadata)
    success = parsed.success and not op_mismatch and not degenerate and not is_noop and not unsafe_call_mutation
    fail_reason = parsed.failure_reason
    if op_mismatch:
        fail_reason = "operator mismatch"
    if degenerate:
        fail_reason = "degenerate context-free edit"
    if is_noop:
        fail_reason = "no-op edit (before == after)"
    if unsafe_call_mutation:
        fail_reason = "unsafe call mutation"
    sid = "gen::" + hash_string(request.request_id + ":" + completion.raw_completion)[:16]
    return GeneratedSample(
        sample_id=sid, request_id=request.request_id,
        catalog_ref=request.catalog_ref, raw_completion=completion.raw_completion,
        edited_line=parsed.edited_line, edited_function=edited_function,
        changed_lines=parsed.changed_lines, metadata=metadata,
        statement_pattern=request.statement_pattern, site_family=request.site_family,
        edit_family=request.edit_family, operator_id=request.operator_id,
        postprocess_success=success, failure_reason=fail_reason,
        prompt_text=request.prompt_text, generation_time_sec=completion.latency_sec,
        model_name=completion.model, round_index=request.round_index,
    )


def _rebuild_edited_function(
    request: GenerationRequest,
    parsed: Any,
    metadata: dict,
) -> str | None:
    """Rebuild edited_function by substituting before→after in the original source.

    Returns the rebuilt function string, or None if rebuild is not possible.
    This avoids the common LLM failure modes of unbalanced delimiters and
    unparseable functions, since the original function_source is known-good.
    """
    snapshot = request.template_snapshot or {}
    function_source = snapshot.get("function_source") or ""
    if not function_source:
        return None

    before = metadata.get("before") or ""
    after = metadata.get("after") if metadata.get("after") is not None else parsed.edited_line
    if not before or not after:
        if parsed.edit_action == "delete_line" and before:
            return _delete_line_from_function(function_source, before)
        return None
    if before.strip() == after.strip():
        return None  # no-op, don't rebuild

    # Try exact match first, then stripped match
    if before in function_source:
        return function_source.replace(before, after, 1)

    before_stripped = before.strip()
    for line in function_source.splitlines():
        if line.strip() == before_stripped:
            indent = line[:len(line) - len(line.lstrip())]
            after_indented = indent + after.strip()
            return function_source.replace(line, after_indented, 1)

    return None


def _delete_line_from_function(function_source: str, before: str) -> str | None:
    before_stripped = before.strip()
    lines = function_source.splitlines()
    for idx, line in enumerate(lines):
        if line == before or line.strip() == before_stripped:
            return "\n".join(lines[:idx] + lines[idx + 1:])
    return None


def _count_by_subtype(samples: list[GeneratedSample]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for s in samples:
        sub = s.catalog_ref.subtype
        counts[sub] = counts.get(sub, 0) + 1
    return dict(sorted(counts.items()))


def _count_field(samples: list[GeneratedSample], field_name: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for s in samples:
        val = str(getattr(s, field_name, "") or "unknown")
        counts[val] = counts.get(val, 0) + 1
    return dict(sorted(counts.items()))


def _safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "sample"


def _has_degenerate_edit(line: str) -> bool:
    """Detect trivial context-free edits that add no real defect signal.

    Rules:
    1. Pure assignment to a trivial literal: ``= null``, ``= true``, ``= 0``, ``= ""``.
       BUT allow comparison operators ``== null``, ``!= null`` etc. which are
       legitimate condition edits.
    2. Tautological predicate appends: ``&& true``, ``|| true``, ``|| false``,
       ``&& false`` — these are the most common degenerate condition edits.
    """
    c = line.replace(" ", "")

    # --- 1) Assignment to trivial literal (not comparison) ---
    # Remove all == and != first so they don't false-match on =null etc.
    c_no_cmp = c.replace("==", "@@").replace("!=", "@@")
    if any(tok in c_no_cmp for tok in ["=null", "=true", "=false", "=0;", '=""']):
        return True

    # --- 2) Tautological predicate appends ---
    if any(tok in c for tok in ["&&true", "||true", "||false", "&&false"]):
        return True

    return False


def _has_unsafe_call_mutation(request: GenerationRequest, metadata: dict[str, Any]) -> bool:
    if request.statement_pattern not in CALL_PATTERNS:
        return False
    before = str(metadata.get("before") or "")
    after = str(metadata.get("after") or "")
    if not before or not after:
        return False
    if call_identity_changed(before, after):
        metadata["postprocess_warning"] = "unsafe_call_mutation"
        metadata["risk_level_hint"] = "high"
        return True
    if no_arg_call_mutated(before, after):
        metadata["postprocess_warning"] = "unsafe_no_arg_call_mutation"
        metadata["risk_level_hint"] = "high"
        return True
    return False


def _dump(model: Any) -> dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump(mode="json", by_alias=False)
    return dict(model)
