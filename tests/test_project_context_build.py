"""Behavior tests for the baseline-normalized build gate."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

from scfd_syn.project_context.runner import (
    _tree_sha256,
    import_project_context_build,
    run_project_context_build,
)
from scfd_syn.schemas.catalog import CatalogRef
from scfd_syn.schemas.project_context import BuildStatus, ProjectBuildProfile, TestStatus as BuildTestStatus
from scfd_syn.schemas.validation import AcceptedSample
from scfd_syn.utils.io import read_json, read_jsonl, write_jsonl, write_yaml
from scfd_syn.validation.finalize import BuildQualifiedDeficitError, finalize_samples
from scfd_syn.training.runner import TrainingRunConfig, build_augmented_release


def test_profile_rejects_shell_string_and_path_traversal(tmp_path):
    base = dict(
        project="demo",
        release="demo-1",
        source_root=tmp_path,
        source_fingerprint="0" * 64,
    )
    with pytest.raises(ValueError):
        ProjectBuildProfile(**base, compile_command="mvn compile")
    with pytest.raises(ValueError):
        ProjectBuildProfile(
            **base,
            compile_command=["mvn", "compile"],
            build_metadata_replacements=[{"file": "../pom.xml", "old": "x", "new": "y"}],
        )


def test_build_pass_mutant_failure_baseline_failure_and_resume(tmp_path):
    source = _source_tree(tmp_path / "source", "int x = 1;")
    command = [
        sys.executable,
        "-c",
        "from pathlib import Path; import sys; sys.exit(2 if 'BAD' in Path('src/Foo.java').read_text() else 0)",
    ]
    profile = _profile(tmp_path, source, command)
    accepted = tmp_path / "accepted.jsonl"
    write_jsonl(accepted, [
        _sample("pass", "src/Foo.java", "int x = 1;", "int x = 2;").model_dump(mode="json"),
    ])
    output = tmp_path / "out"
    results, summary, paths = run_project_context_build(accepted, profile, output)
    assert results[0].status == BuildStatus.BUILD_PASS
    assert summary["build_pass"] == 1
    first_log_mtime = Path(results[0].mutant_log).stat().st_mtime_ns
    resumed, _, _ = run_project_context_build(accepted, profile, output, resume=True)
    assert Path(resumed[0].mutant_log).stat().st_mtime_ns == first_log_mtime
    assert paths["csv"].exists()

    write_jsonl(accepted, [
        _sample("fail", "src/Foo.java", "int x = 1;", "BAD").model_dump(mode="json"),
    ])
    failed, _, _ = run_project_context_build(accepted, profile, tmp_path / "fail_out")
    assert failed[0].status == BuildStatus.MUTANT_COMPILE_FAIL

    baseline_fail_profile = _profile(tmp_path, source, [sys.executable, "-c", "raise SystemExit(3)"], name="baseline_fail.yaml")
    baseline_failed, _, _ = run_project_context_build(accepted, baseline_fail_profile, tmp_path / "baseline_fail")
    assert baseline_failed[0].status == BuildStatus.BASELINE_UNQUALIFIED


def test_source_mismatch_timeout_and_test_evidence(tmp_path):
    source = _source_tree(tmp_path / "source", "int x = 1;")
    accepted = tmp_path / "accepted.jsonl"
    write_jsonl(accepted, [_sample("mismatch", "src/Foo.java", "wrong", "int x = 2;").model_dump(mode="json")])
    profile = _profile(tmp_path, source, [sys.executable, "-c", "raise SystemExit(0)"])
    mismatch, _, _ = run_project_context_build(accepted, profile, tmp_path / "mismatch")
    assert mismatch[0].status == BuildStatus.SOURCE_MISMATCH

    write_jsonl(accepted, [_sample("timeout", "src/Foo.java", "int x = 1;", "int x = 2;").model_dump(mode="json")])
    timeout_profile = _profile(
        tmp_path,
        source,
        [sys.executable, "-c", "import time; time.sleep(2)"],
        name="timeout.yaml",
        timeout=1,
    )
    timed, _, _ = run_project_context_build(accepted, timeout_profile, tmp_path / "timeout")
    assert timed[0].status == BuildStatus.TIMEOUT

    test_profile = _profile(
        tmp_path,
        source,
        [sys.executable, "-c", "raise SystemExit(0)"],
        name="tests.yaml",
        test_command=[
            sys.executable,
            "-c",
            "from pathlib import Path; raise SystemExit(1 if 'BAD' in Path('src/Foo.java').read_text() else 0)",
        ],
    )
    write_jsonl(accepted, [_sample("test", "src/Foo.java", "int x = 1;", "BAD").model_dump(mode="json")])
    tested, _, _ = run_project_context_build(accepted, test_profile, tmp_path / "tests", run_tests=True)
    assert tested[0].status == BuildStatus.BUILD_PASS
    assert tested[0].test_status == BuildTestStatus.BASELINE_PASS_MUTANT_NEW_FAILURE


def test_import_and_formal_finalization_gate(tmp_path):
    accepted_path = tmp_path / "quality.jsonl"
    samples = [
        _sample("a", "src/A.java", "x", "y"),
        _sample("b", "src/B.java", "x", "z"),
    ]
    write_jsonl(accepted_path, [sample.model_dump(mode="json") for sample in samples])
    external = tmp_path / "external.csv"
    with external.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "project", "release", "filename", "line_number", "status"])
        writer.writeheader()
        writer.writerow({"sample_id": "a", "project": "demo", "release": "demo-1", "filename": "src/A.java", "line_number": 1, "status": "BUILD_PASS"})
        writer.writerow({"sample_id": "b", "project": "demo", "release": "demo-1", "filename": "src/B.java", "line_number": 1, "status": "MUTANT_COMPILE_FAIL"})
    _results, _, paths = import_project_context_build(external, accepted_path, tmp_path / "imported")
    selected, summary, _ = finalize_samples(
        accepted_path,
        tmp_path / "final",
        target_count=1,
        project_context_build_results=paths["jsonl"],
    )
    assert [sample.sample_id for sample in selected] == ["a"]
    assert selected[0].build_evidence is not None
    assert summary["all_selected_build_pass"] is True
    with pytest.raises(BuildQualifiedDeficitError):
        finalize_samples(
            accepted_path,
            tmp_path / "deficit",
            target_count=2,
            project_context_build_results=paths["jsonl"],
        )
    assert read_json(tmp_path / "deficit" / "final_sampling_summary.json")["build_qualified_deficit"] == 1
    with pytest.raises(ValueError, match="requires --project-context-build-results"):
        finalize_samples(accepted_path, tmp_path / "missing", target_count=1)


def test_external_import_rejects_duplicate_and_unknown_status(tmp_path):
    accepted = tmp_path / "accepted.jsonl"
    write_jsonl(accepted, [_sample("a", "src/A.java", "x", "y").model_dump(mode="json")])
    external = tmp_path / "bad.csv"
    external.write_text(
        "sample_id,project,release,filename,line_number,status\n"
        "a,demo,demo-1,src/A.java,1,UNKNOWN\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        import_project_context_build(external, accepted, tmp_path / "out")


def test_sensitive_environment_is_redacted(tmp_path):
    source = _source_tree(tmp_path / "source", "int x = 1;")
    accepted = tmp_path / "accepted.jsonl"
    write_jsonl(accepted, [_sample("a", "src/Foo.java", "int x = 1;", "int x = 2;").model_dump(mode="json")])
    profile = _profile(
        tmp_path,
        source,
        [sys.executable, "-c", "raise SystemExit(0)", "--token", "command-secret"],
        environment={"SILICONFLOW_API_KEY": "must-not-leak", "JAVA_HOME": "demo"},
    )
    run_project_context_build(accepted, profile, tmp_path / "out")
    environment = read_json(tmp_path / "out" / "execution_environment.json")
    assert environment["environment_overrides"]["SILICONFLOW_API_KEY"] == "<redacted>"
    for path in (tmp_path / "out").rglob("*"):
        if path.is_file():
            assert b"must-not-leak" not in path.read_bytes()
            assert b"command-secret" not in path.read_bytes()


def test_training_integration_rechecks_build_evidence(tmp_path):
    accepted = tmp_path / "accepted.jsonl"
    write_jsonl(accepted, [_sample("legacy", "src/Foo.java", "x", "y").model_dump(mode="json")])
    with pytest.raises(ValueError, match="requires BUILD_PASS evidence"):
        build_augmented_release(TrainingRunConfig(
            release="demo-1",
            project="demo",
            normalized_release_dir=tmp_path / "normalized",
            accepted_samples_path=accepted,
            output_dir=tmp_path / "training",
        ))


def test_test_source_uses_test_compile_when_explicitly_allowed(tmp_path):
    source = tmp_path / "source"
    target = source / "src" / "test" / "FooTest.java"
    target.parent.mkdir(parents=True)
    target.write_text("int x = 1;\n", encoding="utf-8")
    profile = tmp_path / "test_compile.yaml"
    write_yaml(profile, {"project_context_build": {
        "project": "demo",
        "release": "demo-1",
        "source_root": str(source),
        "source_fingerprint": _tree_sha256(source),
        "compile_command": [sys.executable, "-c", "raise SystemExit(9)"],
        "test_compile_command": [sys.executable, "-c", "raise SystemExit(0)"],
        "exclude_test_files": False,
    }})
    accepted = tmp_path / "accepted.jsonl"
    write_jsonl(accepted, [
        _sample("test-source", "src/test/FooTest.java", "int x = 1;", "int x = 2;").model_dump(mode="json")
    ])
    results, _, _ = run_project_context_build(accepted, profile, tmp_path / "out")
    assert results[0].status == BuildStatus.BUILD_PASS
    assert results[0].used_test_compile is True
    assert results[0].compile_mode == "test-compile"


def test_metadata_replacement_count_mismatch_stops_before_build(tmp_path):
    source = _source_tree(tmp_path / "source", "int x = 1;")
    (source / "pom.xml").write_text("ONE", encoding="utf-8")
    profile = tmp_path / "metadata.yaml"
    write_yaml(profile, {"project_context_build": {
        "project": "demo",
        "release": "demo-1",
        "source_root": str(source),
        "source_fingerprint": _tree_sha256(source),
        "compile_command": [sys.executable, "-c", "raise SystemExit(0)"],
        "build_metadata_replacements": [
            {"file": "pom.xml", "old": "ONE", "new": "TWO", "expected_count": 2},
        ],
    }})
    accepted = tmp_path / "accepted.jsonl"
    write_jsonl(accepted, [_sample("a", "src/Foo.java", "int x = 1;", "int x = 2;").model_dump(mode="json")])
    with pytest.raises(ValueError, match="metadata replacement count mismatch"):
        run_project_context_build(accepted, profile, tmp_path / "out")


def _source_tree(root: Path, line: str) -> Path:
    target = root / "src" / "Foo.java"
    target.parent.mkdir(parents=True)
    target.write_text(line + "\n", encoding="utf-8")
    return root


def _profile(
    tmp_path: Path,
    source: Path,
    command: list[str],
    *,
    name: str = "profile.yaml",
    timeout: int = 10,
    test_command: list[str] | None = None,
    environment: dict[str, str] | None = None,
) -> Path:
    path = tmp_path / name
    write_yaml(path, {"project_context_build": {
        "project": "demo",
        "release": "demo-1",
        "source_root": str(source),
        "source_fingerprint": _tree_sha256(source),
        "compile_command": command,
        "test_command": test_command,
        "timeout_seconds": timeout,
        "environment": environment or {},
    }})
    return path


def _sample(sample_id: str, filename: str, original: str, edited: str) -> AcceptedSample:
    return AcceptedSample(
        sample_id=sample_id,
        template_id=f"template-{sample_id}",
        catalog_ref=CatalogRef(family="A", subtype="A1"),
        release="demo-1",
        original_file=filename,
        original_line_number=1,
        filtered_line_number=1,
        original_line=original,
        original_line_label=0,
        replacement_physical_lines=1,
        edited_line=edited,
        edited_function=edited,
    )
