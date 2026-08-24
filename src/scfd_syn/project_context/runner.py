"""Baseline-normalized project-context build executor.

Every candidate is checked in an isolated copy of a fingerprinted official
source tree.  The baseline and mutant use the same command, environment, and
declared build-metadata restorations.  Test execution is optional evidence and
does not affect build acceptance.
"""

from __future__ import annotations

import csv
import concurrent.futures
import hashlib
import json
import os
import platform
import shutil
import signal
import subprocess
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from scfd_syn.schemas.project_context import (
    BuildStatus,
    ProjectBuildProfile,
    ProjectContextBuildResult,
    TestStatus,
)
from scfd_syn.schemas.validation import AcceptedSample
from scfd_syn.utils.io import read_jsonl, read_yaml


SENSITIVE_ENV_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "AUTHORIZATION")


def load_build_profile(path: Path) -> ProjectBuildProfile:
    """Load a profile from YAML, accepting an optional top-level section."""
    raw = read_yaml(path)
    if not isinstance(raw, dict):
        raise ValueError("build profile must be a YAML mapping")
    payload = raw.get("project_context_build", raw)
    if not isinstance(payload, dict):
        raise ValueError("project_context_build must be a YAML mapping")
    return ProjectBuildProfile(**payload)


def run_project_context_build(
    accepted_samples_path: Path,
    profile_path: Path,
    output_dir: Path,
    *,
    resume: bool = True,
    run_tests: bool = False,
    workers: int | None = None,
    sample_ids: set[str] | None = None,
    limit: int | None = None,
) -> tuple[list[ProjectContextBuildResult], dict[str, Any], dict[str, Path]]:
    """Build locally validated candidates in their official project context."""
    profile = load_build_profile(profile_path)
    if workers is not None:
        profile = profile.model_copy(update={"workers": workers})
    source_root = profile.source_root.resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"official source root not found: {source_root}")
    if output_dir.resolve().is_relative_to(source_root):
        raise ValueError("output_dir must not be inside the immutable official source root")
    observed_fingerprint = _verify_source_fingerprint(source_root, profile.source_fingerprint)
    _validate_metadata_replacement_counts(source_root, profile)
    profile_hash = _hash_json(_profile_payload(profile))

    samples = [AcceptedSample(**record) for record in read_jsonl(accepted_samples_path)]
    if sample_ids is not None:
        samples = [sample for sample in samples if sample.sample_id in sample_ids]
    samples = sorted(samples, key=lambda item: item.sample_id)
    if limit is not None:
        samples = samples[:limit]
    _validate_sample_set(samples, profile)

    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "build_results.jsonl"
    cached = _load_cached_results(results_path) if resume else {}
    baseline_cache_path = output_dir / "baseline_cache.json"
    baseline_cache = _read_json_if_exists(baseline_cache_path) if resume else {}
    if not isinstance(baseline_cache, dict):
        baseline_cache = {}

    results: list[ProjectContextBuildResult] = []
    pending: list[tuple[AcceptedSample, dict[str, Any]]] = []
    for sample in samples:
        context = _candidate_context(sample, profile, source_root, profile_hash, observed_fingerprint)
        cached_result = cached.get(sample.sample_id)
        if cached_result and cached_result.mutant_cache_key == context["mutant_cache_key"]:
            results.append(cached_result)
            continue
        pending.append((sample, context))

    # Freeze each baseline once before parallel mutant builds. Source-mismatch
    # candidates do not trigger an unnecessary project build.
    for sample, context in pending:
        baseline_key = str(context["baseline_cache_key"])
        source_file = _safe_source_path(source_root, sample.original_file)
        if baseline_key in baseline_cache or _source_mismatch(sample, profile, source_file):
            continue
        baseline_log = logs_dir / f"baseline_{baseline_key[:16]}.log"
        baseline_cache[baseline_key] = _run_isolated_build(
            source_root, profile, list(context["command"]), baseline_log, edit=None,
        )
        _atomic_write_json(baseline_cache_path, baseline_cache)

    def execute(item: tuple[AcceptedSample, dict[str, Any]]) -> ProjectContextBuildResult:
        sample, context = item
        return _build_one(
            sample,
            profile,
            source_root,
            output_dir,
            logs_dir,
            context,
            baseline_cache,
            run_tests=run_tests,
        )

    if profile.workers == 1:
        completed = map(execute, pending)
        for result in completed:
            results.append(result)
            results.sort(key=lambda item: item.sample_id)
            _atomic_write_jsonl(results_path, [item.model_dump(mode="json") for item in results])
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=profile.workers) as executor:
            future_map = {executor.submit(execute, item): item[0].sample_id for item in pending}
            for future in concurrent.futures.as_completed(future_map):
                result = future.result()
                results.append(result)
                results.sort(key=lambda item: item.sample_id)
                _atomic_write_jsonl(results_path, [item.model_dump(mode="json") for item in results])

    summary = _build_summary(results, profile, accepted_samples_path, profile_path)
    paths = _export_results(results, summary, output_dir, baseline_cache)
    _atomic_write_json(
        output_dir / "execution_environment.json",
        {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "profile_hash": profile_hash,
            "source_fingerprint": observed_fingerprint,
            "workers_requested": profile.workers,
            "workers_effective": profile.workers,
            "environment_overrides": _redact_environment(profile.environment),
            "build_executable": shutil.which(profile.compile_command[0]),
        },
    )
    return results, summary, paths


def import_project_context_build(
    results_csv: Path,
    accepted_samples_path: Path,
    output_dir: Path,
) -> tuple[list[ProjectContextBuildResult], dict[str, Any], dict[str, Path]]:
    """Import externally executed results without bypassing finalization checks."""
    samples = {record["sample_id"]: record for record in read_jsonl(accepted_samples_path)}
    if len(samples) != len(read_jsonl(accepted_samples_path)):
        raise ValueError("accepted samples contain duplicate sample_id values")
    with results_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"sample_id", "project", "release", "filename", "line_number", "status"}
    missing = required - set(rows[0].keys() if rows else [])
    if missing:
        raise ValueError(f"external build CSV is missing required columns: {sorted(missing)}")
    seen: dict[str, str] = {}
    imported: list[ProjectContextBuildResult] = []
    source_sha = _sha256_file(results_csv)
    for row in rows:
        sample_id = str(row.get("sample_id", "")).strip()
        status_text = str(row.get("status", "")).strip()
        if not sample_id or sample_id not in samples:
            raise ValueError(f"external result cannot be joined to candidate: {sample_id!r}")
        if sample_id in seen:
            raise ValueError(f"duplicate external build result for {sample_id}")
        seen[sample_id] = status_text
        status = BuildStatus(status_text)
        sample = AcceptedSample(**samples[sample_id])
        if str(row["filename"]).replace("\\", "/") != sample.original_file.replace("\\", "/"):
            raise ValueError(f"external filename conflicts with candidate provenance: {sample_id}")
        if int(row["line_number"]) != sample.original_line_number:
            raise ValueError(f"external line_number conflicts with candidate provenance: {sample_id}")
        if sample.release and str(row["release"]) != sample.release:
            raise ValueError(f"external release conflicts with candidate provenance: {sample_id}")
        original_hash = _sha256_text(sample.original_line)
        edited_hash = _sha256_text(sample.edited_line)
        generic_hash = _hash_json({"external_csv_sha256": source_sha, "sample_id": sample_id})
        imported.append(ProjectContextBuildResult(
            sample_id=sample_id,
            project=str(row["project"]),
            release=str(row["release"]),
            filename=str(row["filename"]),
            line_number=int(row["line_number"]),
            status=status,
            baseline_status=str(row.get("baseline_status") or "IMPORTED"),
            mutant_status=str(row.get("mutant_status") or status.value),
            command=_parse_command_cell(row.get("command", "")),
            baseline_exit_code=_optional_int(row.get("baseline_exit_code")),
            mutant_exit_code=_optional_int(row.get("mutant_exit_code")),
            profile_hash=str(row.get("profile_hash") or generic_hash),
            source_fingerprint=str(row.get("source_fingerprint") or "external-not-provided"),
            source_hash=str(row.get("source_hash") or generic_hash),
            command_hash=str(row.get("command_hash") or generic_hash),
            original_line_hash=str(row.get("original_line_hash") or original_hash),
            edited_line_hash=str(row.get("edited_line_hash") or edited_hash),
            baseline_cache_key=str(row.get("baseline_cache_key") or generic_hash),
            mutant_cache_key=str(row.get("mutant_cache_key") or generic_hash),
            imported=True,
            message=str(row.get("message") or "Imported external build evidence"),
        ))
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "imported_from": str(results_csv),
        "external_results_sha256": source_sha,
        "accepted_samples_sha256": _sha256_file(accepted_samples_path),
        "rows": len(imported),
    }
    _atomic_write_json(output_dir / "import_manifest.json", manifest)
    summary = _build_summary(imported, None, accepted_samples_path, results_csv)
    paths = _export_results(imported, summary, output_dir, {})
    return imported, summary, paths


def load_build_results(path: Path) -> dict[str, ProjectContextBuildResult]:
    """Load canonical JSONL build results, rejecting duplicates."""
    results: dict[str, ProjectContextBuildResult] = {}
    for record in read_jsonl(path):
        result = ProjectContextBuildResult(**record)
        if result.sample_id in results:
            raise ValueError(f"duplicate build result for sample_id={result.sample_id}")
        results[result.sample_id] = result
    return results


def _build_one(
    sample: AcceptedSample,
    profile: ProjectBuildProfile,
    source_root: Path,
    output_dir: Path,
    logs_dir: Path,
    context: dict[str, str | bool | list[str]],
    baseline_cache: dict[str, Any],
    *,
    run_tests: bool,
) -> ProjectContextBuildResult:
    base = dict(
        sample_id=sample.sample_id,
        project=profile.project,
        release=profile.release,
        filename=sample.original_file,
        line_number=sample.original_line_number,
        compile_mode=str(context["compile_mode"]),
        command=_redact_command(list(context["command"])),
        profile_hash=str(context["profile_hash"]),
        source_fingerprint=str(context["source_fingerprint"]),
        source_hash=str(context["source_hash"]),
        command_hash=str(context["command_hash"]),
        original_line_hash=str(context["original_line_hash"]),
        edited_line_hash=str(context["edited_line_hash"]),
        baseline_cache_key=str(context["baseline_cache_key"]),
        mutant_cache_key=str(context["mutant_cache_key"]),
        used_test_compile=bool(context["used_test_compile"]),
    )
    source_file = _safe_source_path(source_root, sample.original_file)
    mismatch = _source_mismatch(sample, profile, source_file)
    if mismatch:
        return ProjectContextBuildResult(
            **base,
            status=BuildStatus.SOURCE_MISMATCH,
            baseline_status="NOT_RUN",
            mutant_status="NOT_RUN",
            message=mismatch,
        )

    baseline_key = str(context["baseline_cache_key"])
    baseline = baseline_cache.get(baseline_key)
    if not isinstance(baseline, dict):
        baseline_log = logs_dir / f"baseline_{baseline_key[:16]}.log"
        baseline = _run_isolated_build(
            source_root, profile, list(context["command"]), baseline_log, edit=None,
        )
        baseline_cache[baseline_key] = baseline
    if baseline["timed_out"]:
        return ProjectContextBuildResult(
            **base,
            status=BuildStatus.TIMEOUT,
            baseline_status="TIMEOUT",
            mutant_status="NOT_RUN",
            baseline_exit_code=baseline.get("exit_code"),
            baseline_duration_seconds=baseline["duration_seconds"],
            baseline_log=baseline["log"],
            message="baseline build timed out; candidate is not attributable",
        )
    if baseline.get("infra_error"):
        return ProjectContextBuildResult(
            **base,
            status=BuildStatus.INFRA_ERROR,
            baseline_status="INFRA_ERROR",
            mutant_status="NOT_RUN",
            baseline_duration_seconds=baseline["duration_seconds"],
            baseline_log=baseline["log"],
            message=str(baseline["infra_error"]),
        )
    if baseline.get("exit_code") != 0:
        return ProjectContextBuildResult(
            **base,
            status=BuildStatus.BASELINE_UNQUALIFIED,
            baseline_status="COMPILE_FAIL",
            mutant_status="NOT_RUN",
            baseline_exit_code=baseline.get("exit_code"),
            baseline_duration_seconds=baseline["duration_seconds"],
            baseline_log=baseline["log"],
            message="clean baseline did not build under the frozen profile",
        )

    mutant_log = logs_dir / f"{_safe_name(sample.sample_id)}.log"
    mutant = _run_isolated_build(
        source_root,
        profile,
        list(context["command"]),
        mutant_log,
        edit=(sample.original_file, sample.original_line_number, sample.original_line, sample.edited_line),
    )
    status = BuildStatus.BUILD_PASS
    mutant_status = "BUILD_PASS"
    message = "baseline and single-edit mutant compiled successfully"
    if mutant["timed_out"]:
        status, mutant_status, message = BuildStatus.TIMEOUT, "TIMEOUT", "mutant build timed out"
    elif mutant.get("infra_error"):
        status, mutant_status, message = BuildStatus.INFRA_ERROR, "INFRA_ERROR", str(mutant["infra_error"])
    elif mutant.get("exit_code") != 0:
        status, mutant_status, message = BuildStatus.MUTANT_COMPILE_FAIL, "COMPILE_FAIL", "mutant did not compile"

    test_status = TestStatus.NOT_RUN
    test_details: dict[str, Any] = {}
    if status == BuildStatus.BUILD_PASS and run_tests and profile.test_command:
        test_status, test_details = _run_test_evidence(sample, profile, source_root, logs_dir)
    return ProjectContextBuildResult(
        **base,
        status=status,
        baseline_status="BUILD_PASS",
        mutant_status=mutant_status,
        baseline_exit_code=baseline.get("exit_code"),
        mutant_exit_code=mutant.get("exit_code"),
        baseline_duration_seconds=baseline["duration_seconds"],
        mutant_duration_seconds=mutant["duration_seconds"],
        baseline_log=baseline["log"],
        mutant_log=mutant["log"],
        test_status=test_status,
        test_details=test_details,
        message=message,
    )


def _run_isolated_build(
    source_root: Path,
    profile: ProjectBuildProfile,
    command: list[str],
    log_path: Path,
    *,
    edit: tuple[str, int, str, str] | None,
) -> dict[str, Any]:
    output_root = log_path.parent.parent
    work_parent = output_root / "work"
    work_parent.mkdir(parents=True, exist_ok=True)
    work_container = work_parent / f"scfd_build_{uuid.uuid4().hex}"
    work_container.mkdir()
    work_dir = work_container / "source"
    started = time.perf_counter()
    try:
        shutil.copytree(source_root, work_dir, symlinks=False, ignore=_copy_ignore)
        if profile.require_clean_target:
            _remove_build_outputs(work_dir)
        _apply_metadata_replacements(work_dir, profile)
        if edit is not None:
            _apply_single_line_edit(work_dir, *edit)
        result = _run_command(command, work_dir, profile.environment, profile.timeout_seconds, log_path)
        result["duration_seconds"] = time.perf_counter() - started
        result["log"] = str(log_path)
        return result
    except Exception as exc:  # recorded as infrastructure evidence, never silently dropped
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(f"SCFD-Syn infrastructure error: {type(exc).__name__}: {exc}\n", encoding="utf-8")
        return {
            "exit_code": None,
            "timed_out": False,
            "infra_error": f"{type(exc).__name__}: {exc}",
            "duration_seconds": time.perf_counter() - started,
            "log": str(log_path),
        }
    finally:
        parent = work_dir.parent
        if parent.exists() and parent.resolve().is_relative_to(work_parent.resolve()):
            shutil.rmtree(parent, ignore_errors=True)


def _run_command(command: list[str], cwd: Path, overrides: dict[str, str], timeout: int, log_path: Path) -> dict[str, Any]:
    env = os.environ.copy()
    env.update(overrides)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    start_new_session = os.name != "nt"
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        log.write("Command: " + json.dumps(_redact_command(command), ensure_ascii=False) + "\n")
        log.flush()
        try:
            process = subprocess.Popen(
                command,
                cwd=cwd,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                shell=False,
                creationflags=creationflags,
                start_new_session=start_new_session,
            )
        except OSError as exc:
            return {"exit_code": None, "timed_out": False, "infra_error": str(exc)}
        try:
            return {"exit_code": process.wait(timeout=timeout), "timed_out": False, "infra_error": ""}
        except subprocess.TimeoutExpired:
            _terminate_process_tree(process)
            return {"exit_code": None, "timed_out": True, "infra_error": ""}


def _terminate_process_tree(process: subprocess.Popen[Any]) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            shell=False,
        )
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def _run_test_evidence(
    sample: AcceptedSample,
    profile: ProjectBuildProfile,
    source_root: Path,
    logs_dir: Path,
) -> tuple[TestStatus, dict[str, Any]]:
    assert profile.test_command is not None
    baseline = _run_isolated_build(source_root, profile, profile.test_command, logs_dir / f"{_safe_name(sample.sample_id)}_baseline_test.log", edit=None)
    mutant = _run_isolated_build(
        source_root,
        profile,
        profile.test_command,
        logs_dir / f"{_safe_name(sample.sample_id)}_mutant_test.log",
        edit=(sample.original_file, sample.original_line_number, sample.original_line, sample.edited_line),
    )
    details = {"baseline": baseline, "mutant": mutant}
    if baseline["timed_out"] or mutant["timed_out"]:
        return TestStatus.TEST_TIMEOUT, details
    if baseline.get("infra_error") or mutant.get("infra_error"):
        return TestStatus.TEST_INFRA_ERROR, details
    if baseline.get("exit_code") == 0 and mutant.get("exit_code") == 0:
        return TestStatus.BASELINE_AND_MUTANT_PASS, details
    if baseline.get("exit_code") == 0 and mutant.get("exit_code") != 0:
        return TestStatus.BASELINE_PASS_MUTANT_NEW_FAILURE, details
    return TestStatus.BASELINE_FAIL_NO_NEW_FAILURE, details


def _candidate_context(
    sample: AcceptedSample,
    profile: ProjectBuildProfile,
    source_root: Path,
    profile_hash: str,
    fingerprint: str,
) -> dict[str, Any]:
    used_test_compile = _is_test_file(sample.original_file, profile)
    command = profile.test_compile_command if used_test_compile else profile.compile_command
    if command is None:
        raise ValueError(f"test source requires test_compile_command: {sample.original_file}")
    source_file = _safe_source_path(source_root, sample.original_file)
    source_hash = _sha256_file(source_file) if source_file.is_file() else "missing"
    command_hash = _hash_json(command)
    metadata_hash = _hash_json([item.model_dump(mode="json") for item in profile.build_metadata_replacements])
    environment_hash = _hash_json(profile.environment)
    baseline_key = _hash_json({
        "project": profile.project,
        "release": profile.release,
        "source_fingerprint": fingerprint,
        "compile_mode": "test-compile" if used_test_compile else "compile",
        "build_scope": "project",
        "command_hash": command_hash,
        "environment_hash": environment_hash,
        "metadata_restoration_hash": metadata_hash,
    })
    original_hash = _sha256_text(sample.original_line)
    edited_hash = _sha256_text(sample.edited_line)
    mutant_key = _hash_json({
        "baseline_cache_key": baseline_key,
        "sample_id": sample.sample_id,
        "filename": sample.original_file,
        "line_number": sample.original_line_number,
        "original_line_hash": original_hash,
        "edited_line_hash": edited_hash,
    })
    return {
        "compile_mode": "test-compile" if used_test_compile else "compile",
        "used_test_compile": used_test_compile,
        "command": command,
        "profile_hash": profile_hash,
        "source_fingerprint": fingerprint,
        "source_hash": source_hash,
        "command_hash": command_hash,
        "original_line_hash": original_hash,
        "edited_line_hash": edited_hash,
        "baseline_cache_key": baseline_key,
        "mutant_cache_key": mutant_key,
    }


def _validate_sample_set(samples: list[AcceptedSample], profile: ProjectBuildProfile) -> None:
    ids: set[str] = set()
    per_file: Counter[str] = Counter()
    for sample in samples:
        if sample.sample_id in ids:
            raise ValueError(f"duplicate sample_id: {sample.sample_id}")
        ids.add(sample.sample_id)
        per_file[sample.original_file] += 1
        if sample.release and sample.release != profile.release:
            raise ValueError(f"release mismatch for {sample.sample_id}: {sample.release} != {profile.release}")
        if sample.original_line_label != 0:
            raise ValueError(
                f"formal build validation requires original_line_label=0: {sample.sample_id}"
            )
        if sample.replacement_physical_lines > profile.max_replacement_physical_lines:
            raise ValueError(f"multi-line replacement rejected: {sample.sample_id}")
        if profile.exclude_test_files and _is_test_file(sample.original_file, profile):
            raise ValueError(f"test source rejected by profile: {sample.original_file}")
        if sample.filtered_line_number is None:
            raise ValueError(f"formal build validation requires retained-line provenance: {sample.sample_id}")
        retained_position = sample.filtered_line_number
        if retained_position > profile.max_nonempty_line:
            raise ValueError(f"target exceeds configured retained-line range: {sample.sample_id}")
        normalized = sample.original_file.replace("\\", "/").lstrip("./")
        if any(normalized.startswith(prefix.replace("\\", "/").lstrip("./")) for prefix in profile.excluded_source_prefixes):
            raise ValueError(f"excluded source path: {sample.original_file}")
    duplicate_files = [name for name, count in per_file.items() if count > profile.max_samples_per_file]
    if duplicate_files:
        raise ValueError(f"too many candidates per project file: {duplicate_files[:5]}")


def _source_mismatch(sample: AcceptedSample, profile: ProjectBuildProfile, source_file: Path) -> str:
    if not source_file.is_file():
        return "target source file does not exist in official checkout"
    if not sample.original_line:
        return "candidate lacks exact original_line provenance"
    try:
        lines, _bom = _read_source_lines(source_file)
    except UnicodeDecodeError as exc:
        return f"source is not UTF-8 decodable: {exc}"
    if sample.original_line_number > len(lines):
        return "target line number is outside official source file"
    actual = lines[sample.original_line_number - 1].rstrip("\r\n")
    if actual != sample.original_line.rstrip("\r\n"):
        return "original_line does not exactly match official source"
    if len(sample.edited_line.splitlines()) > profile.max_replacement_physical_lines:
        return "replacement exceeds physical-line limit"
    return ""


def _apply_single_line_edit(root: Path, filename: str, line_number: int, original: str, edited: str) -> None:
    target = _safe_source_path(root, filename)
    lines, bom = _read_source_lines(target)
    if line_number < 1 or line_number > len(lines):
        raise ValueError("target line is out of range")
    existing = lines[line_number - 1]
    ending = "\r\n" if existing.endswith("\r\n") else "\n" if existing.endswith("\n") else ""
    if existing.rstrip("\r\n") != original.rstrip("\r\n"):
        raise ValueError("original line changed before mutant application")
    if len(edited.splitlines()) > 1:
        raise ValueError("only one physical replacement line is supported")
    lines[line_number - 1] = edited.rstrip("\r\n") + ending
    payload = "".join(lines).encode("utf-8")
    if bom:
        payload = b"\xef\xbb\xbf" + payload
    target.write_bytes(payload)


def _apply_metadata_replacements(root: Path, profile: ProjectBuildProfile) -> None:
    for replacement in profile.build_metadata_replacements:
        target = _safe_source_path(root, replacement.file)
        text = target.read_text(encoding="utf-8")
        observed = text.count(replacement.old)
        if observed != replacement.expected_count:
            raise ValueError(
                f"metadata replacement count mismatch for {replacement.file}: "
                f"expected {replacement.expected_count}, observed {observed}"
            )
        target.write_text(text.replace(replacement.old, replacement.new), encoding="utf-8")


def _validate_metadata_replacement_counts(root: Path, profile: ProjectBuildProfile) -> None:
    """Fail the run before any builds if a declared restoration is ambiguous."""
    for replacement in profile.build_metadata_replacements:
        target = _safe_source_path(root, replacement.file)
        if not target.is_file():
            raise ValueError(f"metadata replacement file does not exist: {replacement.file}")
        observed = target.read_text(encoding="utf-8").count(replacement.old)
        if observed != replacement.expected_count:
            raise ValueError(
                f"metadata replacement count mismatch for {replacement.file}: "
                f"expected {replacement.expected_count}, observed {observed}"
            )


def _safe_source_path(root: Path, relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"unsafe source path: {relative}")
    resolved_root = root.resolve()
    resolved = (resolved_root / candidate).resolve()
    if not resolved.is_relative_to(resolved_root):
        raise ValueError(f"source path escapes official checkout: {relative}")
    return resolved


def _verify_source_fingerprint(root: Path, expected: str) -> str:
    expected = expected.strip().lower()
    git_dir = root / ".git"
    if git_dir.exists() and len(expected) in (7, 40):
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False, shell=False,
        )
        if result.returncode != 0:
            raise ValueError(f"cannot read source Git commit: {result.stderr.strip()}")
        observed = result.stdout.strip().lower()
        if not observed.startswith(expected):
            raise ValueError(f"source fingerprint mismatch: expected {expected}, observed {observed}")
        return observed
    if len(expected) != 64 or any(char not in "0123456789abcdef" for char in expected):
        raise ValueError("source_fingerprint must be a Git commit or 64-character tree SHA-256")
    observed = _tree_sha256(root)
    if observed != expected:
        raise ValueError(f"source fingerprint mismatch: expected {expected}, observed {observed}")
    return observed


def _tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    ignored = {".git", "target", "build", "out", ".gradle"}
    for path in sorted(item for item in root.rglob("*") if item.is_file() and not ignored.intersection(item.relative_to(root).parts)):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _copy_ignore(_directory: str, names: list[str]) -> set[str]:
    return {name for name in names if name in {".git", "target", "build", "out", ".gradle"}}


def _remove_build_outputs(root: Path) -> None:
    for name in ("target", "build", "out", ".gradle"):
        for path in list(root.rglob(name)):
            if path.is_dir() and path.resolve().is_relative_to(root.resolve()):
                shutil.rmtree(path, ignore_errors=True)


def _is_test_file(filename: str, profile: ProjectBuildProfile) -> bool:
    normalized = "/" + filename.replace("\\", "/").lower().lstrip("/")
    return any(marker.replace("\\", "/").lower() in normalized for marker in profile.test_file_markers)


def _read_source_lines(path: Path) -> tuple[list[str], bool]:
    raw = path.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    return raw.decode("utf-8-sig").splitlines(keepends=True), bom


def _load_cached_results(path: Path) -> dict[str, ProjectContextBuildResult]:
    if not path.exists():
        return {}
    return load_build_results(path)


def _build_summary(
    results: list[ProjectContextBuildResult],
    profile: ProjectBuildProfile | None,
    accepted_path: Path,
    profile_or_import_path: Path,
) -> dict[str, Any]:
    counts = Counter(result.status.value for result in results)
    return {
        "total": len(results),
        "status_counts": dict(sorted(counts.items())),
        "build_pass": counts[BuildStatus.BUILD_PASS.value],
        "build_pass_rate": counts[BuildStatus.BUILD_PASS.value] / len(results) if results else 0.0,
        "test_evidence_count": sum(result.test_status != TestStatus.NOT_RUN for result in results),
        "accepted_samples_sha256": _sha256_file(accepted_path),
        "profile_or_import_sha256": _sha256_file(profile_or_import_path),
        "project": profile.project if profile else "external",
        "release": profile.release if profile else "external",
        "acceptance_rule": "status == BUILD_PASS",
        "tests_are_acceptance_gate": False,
    }


def _export_results(
    results: list[ProjectContextBuildResult],
    summary: dict[str, Any],
    output_dir: Path,
    baseline_cache: dict[str, Any],
) -> dict[str, Path]:
    jsonl_path = output_dir / "build_results.jsonl"
    csv_path = output_dir / "build_results.csv"
    _atomic_write_jsonl(jsonl_path, [result.model_dump(mode="json") for result in results])
    rows = [result.model_dump(mode="json") for result in results]
    fieldnames = list(rows[0].keys()) if rows else ["sample_id", "status"]
    temp = csv_path.with_suffix(csv_path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value for key, value in row.items()})
    os.replace(temp, csv_path)
    summary_path = output_dir / "build_summary.json"
    cache_path = output_dir / "baseline_cache.json"
    tests_path = output_dir / "test_results.jsonl"
    _atomic_write_json(summary_path, summary)
    _atomic_write_json(cache_path, baseline_cache)
    _atomic_write_jsonl(tests_path, [
        {"sample_id": result.sample_id, "test_status": result.test_status.value, "details": result.test_details}
        for result in results if result.test_status != TestStatus.NOT_RUN
    ])
    return {"jsonl": jsonl_path, "csv": csv_path, "summary": summary_path, "baseline_cache": cache_path, "tests": tests_path}


def _profile_payload(profile: ProjectBuildProfile) -> dict[str, Any]:
    payload = profile.model_dump(mode="json")
    payload["environment"] = _redact_environment(profile.environment)
    return payload


def _redact_environment(environment: dict[str, str]) -> dict[str, str]:
    return {
        key: "<redacted>" if any(marker in key.upper() for marker in SENSITIVE_ENV_MARKERS) else value
        for key, value in environment.items()
    }


def _redact_command(command: list[str]) -> list[str]:
    redacted: list[str] = []
    redact_next = False
    for item in command:
        upper = item.upper()
        if redact_next:
            redacted.append("<redacted>")
            redact_next = False
            continue
        if any(marker in upper for marker in SENSITIVE_ENV_MARKERS):
            if "=" in item:
                redacted.append(item.split("=", 1)[0] + "=<redacted>")
            else:
                redacted.append(item)
                redact_next = True
            continue
        if item.startswith("sk-") and len(item) > 10:
            redacted.append("<redacted>")
            continue
        redacted.append(item)
    return redacted


def _parse_command_cell(value: Any) -> list[str]:
    text = str(value or "").strip()
    if not text:
        return ["external"]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, list) and all(isinstance(item, str) for item in parsed):
        return parsed
    raise ValueError("external command must be a JSON string array")


def _optional_int(value: Any) -> int | None:
    text = str(value or "").strip()
    return int(text) if text else None


def _read_json_if_exists(path: Path) -> Any:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def _atomic_write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(temp, path)


def _hash_json(value: Any) -> str:
    return _sha256_text(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_." else "_" for char in value)[:120]
