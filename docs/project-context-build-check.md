# ProjectContextBuildCheck

Parsing and local rule checks do not establish that an edited file compiles in
its original project. SCFD-Syn therefore treats `SemanticCheck` as a lightweight
local filter and applies `ProjectContextBuildCheck` before finalization.

## Baseline-normalized build protocol

For each candidate, SCFD-Syn verifies a declared Git commit or source-tree
SHA-256, checks the exact original file and line, and creates isolated baseline
and mutant copies. Both copies use the same JDK, build-tool command, environment,
dependency configuration, and explicitly declared build-metadata restorations.
The mutant copy receives exactly one edit. A candidate is build-qualified only
when the clean baseline and the mutant both compile.

The statuses are deliberately non-collapsing:

- `BUILD_PASS`: baseline and mutant compile.
- `MUTANT_COMPILE_FAIL`: baseline compiles but the mutant does not.
- `BASELINE_UNQUALIFIED`: the clean project cannot establish an attributable
  mutant result under the frozen profile.
- `SOURCE_MISMATCH`: source fingerprint, path, or original line is inconsistent.
- `INFRA_ERROR`: a build tool, file-system, or environment failure occurred.
- `TIMEOUT`: the configured time limit was exceeded.

Only `BUILD_PASS` enters formal finalization. Missing, uncertain, and failed
records are never silently dropped or converted to passes. Results and logs are
written after each candidate, and cache keys include the source, profile,
command, environment, metadata restorations, and edit hashes.

## Running the gate

Copy `configs/validation/project_context_build.yaml`, freeze the real project
paths and commands, then run:

```bash
scfd-syn run-project-context-build \
  --accepted-samples artifacts/validation/round_0/quality_passed_samples.jsonl \
  --profile configs/validation/project_context_build.yaml \
  --output-dir artifacts/project_context_build/round_0 \
  --resume --skip-tests

scfd-syn finalize-samples \
  --round-index 0 \
  --target-count 110 \
  --project-context-build-results artifacts/project_context_build/round_0/build_results.jsonl
```

If the build-qualified pool is too small, finalization writes a deficit report
and exits non-zero. The closed-loop command generates replacements on previously
unused files until it reaches the exact quota or a safety limit:

```bash
scfd-syn run-build-qualified-loop \
  --project activemq \
  --release activemq-5.0.0 \
  --target-count 110 \
  --build-profile configs/validation/project_context_build.yaml \
  --resume
```

The loop uses `min(200, max(20, 3 * deficit))`, caps new LLM calls at 500 per
invocation, stops after three no-progress rounds, keeps generation temperature
unchanged on content retries, and caches generation/build evidence for resume.

## Maven, Ant, and Gradle command examples

Commands must be YAML string arrays. Shell strings and `shell=True` are not
supported.

```yaml
# Maven
compile_command: [mvn, -B, -DskipTests, compile]
test_compile_command: [mvn, -B, -DskipTests, test-compile]
test_command: [mvn, -B, test]

# Ant
compile_command: [ant, compile]
test_compile_command: [ant, compile-tests]
test_command: [ant, test]

# Gradle wrapper on Linux/macOS
compile_command: [./gradlew, --no-daemon, classes]
test_compile_command: [./gradlew, --no-daemon, testClasses]
test_command: [./gradlew, --no-daemon, test]
```

SCFD-Syn does not guess a formal command. Tool detection may help an author
prepare a profile, but the declared, verified profile is authoritative.

## Optional test evidence

`--run-tests` compares baseline and mutant test outcomes. A new mutant failure is
positive behavioral evidence; a passing mutant means only that existing tests
did not expose the injected fault. Baseline failures, timeouts, and infrastructure
errors remain separately traceable. Test outcomes never accept or reject a
sample—the compilation gate does.

## External compatibility

Builds executed in another controlled environment can be imported with
`import-project-context-build`. The importer validates columns, sample joins,
unique IDs, and status values and records input hashes. Imported records still
pass through the same `BUILD_PASS` finalization rule. The CSV interface is a
compatibility path, not a substitute for the built-in executor.

The explicit `--allow-uncompiled` option preserves legacy wiring tests and old
artifact exploration. Its outputs are marked `non_formal_legacy_mode=true` and
must not be presented as results of the build-qualified method.
