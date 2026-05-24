"""Export augmented release data in the reference preprocessing CSV contract.

Output is compatible with all four backbone predictors:
BAFLineDP, BARLineDP, DeepLineDP, PLEASE.

All four share an identical 8-column CSV contract with the same
``preprocess_code_line`` transformation (string→<str>, char→<char>,
digit removal, bracket removal, punctuation→space, operator→space).
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

from scfd_syn.schemas.training import TrainingWindowSample

# --------------------------------------------------------------------------- #
# Reference column order — matches the output of every backbone's
# ``code_preprocessing.py::create_code_df`` + file-label / line-label.
# --------------------------------------------------------------------------- #
REFERENCE_COLUMNS = [
    "filename",
    "is_test_file",
    "code_line",
    "line_number",
    "is_comment",
    "is_blank",
    "file-label",
    "line-label",
]

# Characters removed by the backbone ``preprocess_code_line`` function.
_CHAR_TO_REMOVE = [
    "+", "-", "*", "/", "=", "++", "--",
    "\\", "<str>", "<char>", "|", "&", "!",
]


# ------------------------------------------------------------------ export -- #

def export_augmented_release_csv(
    windows: list[TrainingWindowSample],
    output_csv: Path,
    *,
    baseline_rows: list[dict] | None = None,
    max_synthetic_files: int | None = None,
) -> Path:
    """Export rows compatible with reference ``code_preprocessing.py`` output.

    The resulting CSV can be consumed directly by BAFLineDP, BARLineDP,
    DeepLineDP, and PLEASE without any modification to their code.

    **Full-file injection strategy**: instead of appending tiny 11-line
    synthetic windows (which destabilise GRU-based backbones like BAFLineDP
    because real files average ~130 lines), each synthetic edit is injected
    into a *complete copy* of its source file.  The copy is written under a
    distinct ``synthetic/…`` filename so the backbone treats it as a
    separate training sample with the same sequence length distribution as
    real files.

    Falls back to the compact window format when the source file is not
    present in *baseline_rows*.

    When *max_synthetic_files* is set, only the top-N synthetic windows
    (ranked by ``lift * discriminability`` descending) are injected.
    This controls the injection ratio and keeps only the highest-value
    synthetic samples.
    """
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    # --- cap synthetic windows by stratified pattern-proportional sampling --
    if max_synthetic_files is not None and len(windows) > max_synthetic_files:
        windows = _stratified_subsample(windows, max_synthetic_files)

    # --- normalise baseline rows and index them by filename ----------------
    normalised_baseline: list[dict] = []
    baseline_by_file: dict[str, list[dict]] = {}
    for row in baseline_rows or []:
        nr = _normalize_row(row)
        normalised_baseline.append(nr)
        baseline_by_file.setdefault(nr["filename"], []).append(nr)

    # --- build synthetic rows via full-file injection ----------------------
    synthetic_rows: list[dict] = []
    for window in windows:
        injected = _inject_into_full_file(window, baseline_by_file)
        if injected is not None:
            synthetic_rows.extend(injected)
        else:
            # source file not in baseline — fall back to compact window
            synthetic_rows.extend(window_to_reference_rows(window))

    # --- write output ------------------------------------------------------
    all_rows = normalised_baseline + synthetic_rows
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REFERENCE_COLUMNS)
        writer.writeheader()
        writer.writerows(all_rows)
    return output_csv


def write_reference_csv(rows: list[dict], output_csv: Path) -> Path:
    """Write rows using the shared eight-column backbone CSV contract."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REFERENCE_COLUMNS)
        writer.writeheader()
        writer.writerows([_normalize_row(row) for row in rows])
    return output_csv


def full_file_synthetic_rows(
    window: TrainingWindowSample,
    baseline_rows: list[dict],
) -> list[dict]:
    """Materialize one synthetic sample as a full-file copy when possible."""
    baseline_by_file: dict[str, list[dict]] = {}
    for row in baseline_rows:
        nr = _normalize_row(row)
        baseline_by_file.setdefault(nr["filename"], []).append(nr)
    injected = _inject_into_full_file(window, baseline_by_file)
    if injected is not None:
        return injected
    return window_to_reference_rows(window)


def apply_inplace_injections(
    baseline_rows: list[dict],
    windows: list[TrainingWindowSample],
    *,
    require_clean_line: bool = True,
) -> list[dict]:
    """Return baseline rows with selected synthetic target lines injected in-place."""
    rows = [_normalize_row(row) for row in baseline_rows]
    lookup: dict[tuple[str, int], int] = {}
    for idx, row in enumerate(rows):
        key = (str(row["filename"]), int(row["line_number"]))
        if key in lookup:
            raise ValueError(f"Duplicate baseline filename/line_number key: {key}")
        lookup[key] = idx

    injected_files: set[str] = set()
    for window in windows:
        target_line = target_original_line_number(window)
        key = (window.source_file, target_line)
        if key not in lookup:
            raise ValueError(f"Baseline target line not found: {window.source_file}:{target_line}")
        idx = lookup[key]
        if require_clean_line and str(rows[idx]["line-label"]) != "0":
            raise ValueError(f"Cannot inject into non-clean baseline line: {window.source_file}:{target_line}")
        rows[idx]["code_line"] = preprocess_code_line(target_edited_line(window))
        rows[idx]["line-label"] = 1
        rows[idx]["is_blank"] = False if str(rows[idx]["code_line"]).strip() else True
        injected_files.add(window.source_file)

    if injected_files:
        for row in rows:
            if row["filename"] in injected_files:
                row["file-label"] = 1
    return rows


def append_synthetic_files(
    rows: list[dict],
    windows: list[TrainingWindowSample],
    baseline_rows: list[dict],
) -> list[dict]:
    """Append selected synthetic samples as full-file synthetic rows."""
    output = [_normalize_row(row) for row in rows]
    for window in windows:
        output.extend(full_file_synthetic_rows(window, baseline_rows))
    return output


def target_original_line_number(window: TrainingWindowSample) -> int:
    """Return the original source line number targeted by a synthetic window."""
    if window.original_line_numbers and 0 <= window.target_index < len(window.original_line_numbers):
        return int(window.original_line_numbers[window.target_index])
    raise ValueError(f"Window {window.window_id} does not contain a target original line")


def target_edited_line(window: TrainingWindowSample) -> str:
    """Return the edited source line for a synthetic window."""
    lines = window.code_lines or window.lines
    if 0 <= window.target_index < len(lines):
        return str(lines[window.target_index])
    raise ValueError(f"Window {window.window_id} does not contain a target edited line")


# ------------------------------------------------- full-file injection -- #

def _inject_into_full_file(
    window: TrainingWindowSample,
    baseline_by_file: dict[str, list[dict]],
) -> list[dict] | None:
    """Copy the full source file and replace the edited line in-place.

    Returns ``None`` when the source file is not found in *baseline_by_file*
    so the caller can fall back to compact window export.
    """
    source_file = window.source_file or ""
    if not source_file or source_file not in baseline_by_file:
        return None

    original_rows = baseline_by_file[source_file]

    # Identify the target line number in the original file.
    # The window stores original_line_numbers aligned with its lines;
    # target_index points to the edited line within the window.
    target_original_lineno: int | None = None
    if window.original_line_numbers and 0 <= window.target_index < len(window.original_line_numbers):
        target_original_lineno = window.original_line_numbers[window.target_index]

    synthetic_filename = window.file_path  # already "synthetic/{id}/..."
    injected: list[dict] = []
    hit = False

    for row in original_rows:
        new_row = dict(row)
        new_row["filename"] = synthetic_filename
        new_row["file-label"] = 1  # file now contains a defect

        if target_original_lineno is not None and int(row["line_number"]) == target_original_lineno:
            # Replace this line with the synthetic edit
            edited_text = (window.code_lines or window.lines)[window.target_index]
            new_row["code_line"] = preprocess_code_line(edited_text)
            new_row["line-label"] = 1
            hit = True

        injected.append(new_row)

    if not hit:
        # Could not locate the target line — fall back
        return None

    return injected


# ------------------------------------------------------- synthetic windows -- #

def window_to_reference_rows(window: TrainingWindowSample) -> list[dict]:
    """Convert a synthetic training window to backbone-compatible CSV rows.

    Synthetic windows only contain non-comment, non-blank code lines
    (the cropper already filters them out), so ``is_comment`` and
    ``is_blank`` are always ``False`` here.
    """
    rows: list[dict] = []
    labels = window.line_labels or window.labels
    file_label = _to_int_label(any(labels))
    for idx, code_line in enumerate(window.code_lines or window.lines):
        rows.append({
            "filename": window.file_path,
            "is_test_file": False,
            "code_line": preprocess_code_line(code_line),
            "line_number": idx + 1,
            "is_comment": False,
            "is_blank": False,
            "file-label": file_label,
            "line-label": _to_int_label(labels[idx]),
        })
    return rows


# -------------------------------------------- baseline (normalised) files -- #

def normalized_file_to_reference_rows(file_record: dict) -> list[dict]:
    """Convert a normalised file record to backbone-compatible CSV rows.

    Unlike the old implementation this emits **all** lines — including
    comment and blank lines — with ``original_line_number`` as
    ``line_number``.  This mirrors ``create_code_df`` in the backbone
    ``code_preprocessing.py`` which writes every source line and lets
    ``get_df`` filter at load time.
    """
    rows: list[dict] = []
    file_label = _to_int_label(file_record.get("file_label"))
    is_test = bool(file_record.get("is_test_file", False))

    for line in file_record.get("lines", []):
        source_text = line.get("source_text", "")
        is_comment = bool(line.get("is_comment", False))
        is_blank = bool(line.get("is_blank", False))

        # The backbone preprocesses only non-comment lines.
        if is_comment:
            processed = source_text
        else:
            processed = preprocess_code_line(source_text)

        rows.append({
            "filename": file_record["file_path"],
            "is_test_file": is_test,
            "code_line": processed,
            "line_number": int(line["original_line_number"]),
            "is_comment": is_comment,
            "is_blank": is_blank,
            "file-label": file_label,
            "line-label": _to_int_label(line.get("line_label", False)),
        })
    return rows


# -------------------------------------------------------- row normaliser -- #

def _normalize_row(row: dict) -> dict:
    """Ensure a pre-existing baseline row has all reference columns."""
    normalised = {
        col: row.get(col, "" if col not in ("is_comment", "is_blank") else False)
        for col in REFERENCE_COLUMNS
    }
    normalised["file-label"] = _to_int_label(
        row.get("file-label", row.get("file_label", normalised["file-label"]))
    )
    normalised["line-label"] = _to_int_label(
        row.get("line-label", row.get("line_label", normalised["line-label"]))
    )
    return normalised


def _to_int_label(value: object) -> int:
    """Return the backbone label contract as stable 0/1 integers."""
    if value is None:
        return 0
    if isinstance(value, str):
        return 1 if value.strip().lower() in {"1", "true", "t", "yes", "y"} else 0
    return 1 if bool(value) else 0


# ----------------------------------------------- code-line preprocessing -- #

def preprocess_code_line(code_line: str) -> str:
    """Replicate the backbone ``preprocess_code_line`` transformation.

    Steps (in order, matching BAFLineDP/BARLineDP/DeepLineDP/PLEASE):
      1. Collapse ``''`` → ``'``
      2. Double-quoted strings → ``<str>``
      3. Single-quoted chars → ``<char>``
      4. Digit removal — NOTE: the backbone uses a non-raw string
         ``'\\b\\d+\\b'`` where ``\\b`` is the backspace char (0x08),
         not a word boundary.  The regex therefore never matches
         normal source code.  We replicate this (effectively a no-op)
         to stay bit-identical with the backbone output.
      5. Bracket-enclosed content removed (``[...]``)
      6. Punctuation ``. , : ; { } ( )`` → space
      7. Operator characters → space  (see ``_CHAR_TO_REMOVE``)
      8. Strip leading/trailing whitespace
    """
    code_line = re.sub("''", "'", code_line)
    code_line = re.sub(r'".*?"', "<str>", code_line)
    code_line = re.sub(r"'.*?'", "<char>", code_line)
    # Backbone bug: '\b' is backspace (0x08), not word-boundary.  Keep as-is.
    code_line = re.sub("\b\\d+\b", "", code_line)
    code_line = re.sub(r"\[.*?\]", "", code_line)
    code_line = re.sub(r"[.|,|:|;|{|}|(|)]", " ", code_line)

    for char in _CHAR_TO_REMOVE:
        code_line = code_line.replace(char, " ")

    return code_line.strip()


# ----------------------------------------- stratified proportional sampling -- #

def _stratified_subsample(
    windows: list[TrainingWindowSample],
    target_count: int,
) -> list[TrainingWindowSample]:
    """Subsample windows while preserving the original pattern distribution.

    Algorithm:
    1. Group windows by ``family_id`` (A/B/C/D) — coarse strata.
    2. Within each family, sub-group by ``subtype_id``.
    3. Allocate ``target_count`` across families proportionally to their
       original count. Use largest-remainder method to ensure the sum
       is exact.
    4. Within each family, allocate its quota across subtypes the same way.
    5. Within each subtype bucket, rank by quality score
       (``lift * discriminability``) descending and take the top-k.
    6. If any bucket has fewer samples than its allocation, redistribute
       the surplus to other buckets (largest-remainder again).

    This guarantees that a 900→800 trim keeps the A:B:C:D ratio and the
    subtype ratio within each family, while preferring higher-quality
    samples within each bucket.
    """
    import logging
    _logger = logging.getLogger("scfd_syn.training")

    if target_count >= len(windows):
        return windows

    _logger.info(
        "[export] stratified subsample: %d -> %d",
        len(windows), target_count,
    )

    # --- group by family_id ---
    from collections import defaultdict
    family_buckets: dict[str, list[TrainingWindowSample]] = defaultdict(list)
    for w in windows:
        fam = getattr(w, "family_id", "") or "unknown"
        family_buckets[fam].append(w)

    # --- allocate quota per family (largest-remainder) ---
    family_quotas = _largest_remainder_alloc(
        {fam: len(ws) for fam, ws in family_buckets.items()},
        target_count,
    )

    # --- within each family, sub-group by subtype and allocate ---
    result: list[TrainingWindowSample] = []
    for fam, quota in family_quotas.items():
        bucket = family_buckets[fam]
        if quota <= 0:
            continue

        subtype_buckets: dict[str, list[TrainingWindowSample]] = defaultdict(list)
        for w in bucket:
            sub = getattr(w, "subtype_id", "") or "unknown"
            subtype_buckets[sub].append(w)

        sub_quotas = _largest_remainder_alloc(
            {sub: len(ws) for sub, ws in subtype_buckets.items()},
            quota,
        )

        for sub, sub_quota in sub_quotas.items():
            if sub_quota <= 0:
                continue
            ranked = sorted(
                subtype_buckets[sub],
                key=lambda w: (
                    -getattr(w, "lift", 1.0) * getattr(w, "discriminability", 0.0),
                    getattr(w, "sample_id", ""),
                ),
            )
            result.extend(ranked[:sub_quota])

    _logger.info(
        "[export] stratified result: %d samples, families: %s",
        len(result),
        {fam: sum(1 for w in result if (getattr(w, "family_id", "") or "unknown") == fam)
         for fam in family_quotas},
    )
    return result


def _largest_remainder_alloc(
    counts: dict[str, int],
    total: int,
) -> dict[str, int]:
    """Allocate *total* across keys proportionally to *counts*.

    Uses the largest-remainder (Hamilton) method so the sum is exact and
    every key with count > 0 gets at least 1.
    """
    grand = sum(counts.values())
    if grand == 0:
        return {k: 0 for k in counts}

    # Exact proportional values
    exact = {k: v / grand * total for k, v in counts.items()}
    # Floor allocation (at least 1 for non-empty buckets)
    floored: dict[str, int] = {}
    for k, v in exact.items():
        f = max(int(v), 1) if counts[k] > 0 else 0
        # Don't allocate more than available
        f = min(f, counts[k])
        floored[k] = f

    remainder = total - sum(floored.values())

    # Distribute remainder by largest fractional part
    fractional = {k: exact[k] - floored[k] for k in exact if floored[k] < counts[k]}
    for k, _ in sorted(fractional.items(), key=lambda x: -x[1]):
        if remainder <= 0:
            break
        floored[k] += 1
        remainder -= 1

    return floored
