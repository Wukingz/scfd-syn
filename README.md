# SCFD-Syn

SCFD-Syn is a reproducibility package for **Structure-Controlled Fault Data Synthesis** for line-level defect prediction. The package contains the source code, configuration files, command-line entry points, and tests needed to inspect and rerun the synthesis pipeline.

This repository intentionally does **not** include large generated artifacts, normalized datasets, AST caches, raw LLM completions, validation outputs, or final experimental result snapshots. Those files are generated during execution and should be stored outside Git, or released separately as an artifact package.

## Repository layout

```text
configs/                  Pipeline and experiment configuration files
scripts/                  Convenience scripts for selected generation rounds
src/scfd_syn/             Python package source code
tests/                    Unit and behavior tests
pyproject.toml            Package metadata, dependencies, and pytest config
```

## Requirements

- Python 3.10 or later
- Java project data prepared in the normalized layout expected by the pipeline
- Optional LLM access for generation steps

Install the package in editable mode:

```bash
python -m pip install -e .
```

Install development dependencies for tests:

```bash
python -m pip install -e ".[dev]"
```

## LLM configuration

The default LLM configuration is in `configs/generation/llm.yaml`. It stores the model name, API base URL, generation parameters, and the environment variable used for authentication. No API key is stored in the repository.

Set the API key before running generation:

```bash
export SILICONFLOW_API_KEY="your_api_key"
```

On Windows PowerShell:

```powershell
$env:SILICONFLOW_API_KEY = "your_api_key"
```

## Basic checks

Run a package import check:

```bash
python -c "import scfd_syn; print(scfd_syn.__version__)"
```

Show the CLI help:

```bash
python -m scfd_syn.cli.main --help
```

Run the test suite:

```bash
python -m pytest
```

## Pipeline overview

SCFD-Syn is organized as a staged command-line pipeline:

1. Normalize project data.
2. Build or load AST/cache information.
3. Load and match the defect-structure catalog.
4. Select candidate real defective lines.
5. Build structure-controlled templates.
6. Generate synthetic edits with the configured LLM.
7. Validate generated samples through local syntax, structure, semantic, deduplication, label-alignment, and distribution checks.
8. Apply each edit to a fingerprinted official checkout and compile the clean baseline and single-edit mutant with the same project configuration.
9. Reject build failures and generate replacements from unused files until the requested build-qualified quota is reached.
10. Finalize build-qualified samples and integrate them into downstream training data.

Local `SemanticCheck` detects rule-expressible risks but is not a compilation
guarantee. Formal finalization therefore requires `ProjectContextBuildCheck`
evidence with `status=BUILD_PASS`; training integration repeats this assertion.
The optional project test stage provides behavioral evidence but is not an
acceptance gate. See [ProjectContextBuildCheck](docs/project-context-build-check.md)
for the protocol, status definitions, configuration examples, and resume rules.

Use the CLI to inspect all available commands:

```bash
python -m scfd_syn.cli.main --help
```

Example command shape:

```bash
python -m scfd_syn.cli.main select-candidates --help
python -m scfd_syn.cli.main run-generation --help
python -m scfd_syn.cli.main run-validation --help
python -m scfd_syn.cli.main run-project-context-build --help
python -m scfd_syn.cli.main run-build-qualified-loop --help
```

The helper script `scripts/run_rounds_2_to_8.ps1` records selected generation rounds used during development. It assumes local artifact directories such as `artifacts/normalized` and `artifacts/ast_cache`; prepare those directories before running it.

## Data and artifacts

The GitHub repository is code-focused. It excludes:

- `artifacts/normalized`: normalized benchmark data
- `artifacts/ast_cache`: AST caches
- `artifacts/generation`: raw LLM completions and generated candidates
- `artifacts/validation`: validation reports and accepted/rejected sample files
- `artifacts/finalized`: final accepted sample snapshots
- `artifacts/training`: downstream training data

Create these directories locally as needed. They are ignored by Git to avoid committing multi-gigabyte generated data.

The repository contains the general build-validation implementation and example
profiles, but not official project source trees, JDKs, dependency caches, build
logs, or project-specific empirical audit assets. Consequently, this code-only
repository does not itself claim any project-level build-pass count; such counts
must be supported by the corresponding paper artifact release.

## Local path defaults

Some CLI defaults may refer to development-time paths such as `/root/SCFD-Syn/...` or `/root/BAFLineDP-main`. Treat them as examples. For reproduction on another machine, override those locations through the corresponding command-line options and configuration files.

## Citation

If this repository helps your research, please cite the accompanying paper:

> SCFD-Syn: Plug-and-Play Line-Level Defect Prediction Enhancement via LLM-Based Structure-Controlled Fault Data Synthesis.

A machine-readable citation file is provided in `CITATION.cff`.
