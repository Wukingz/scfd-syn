"""Deduplication validation for generated samples."""

from __future__ import annotations

import re

from scfd_syn.schemas.generation import GeneratedSample
from scfd_syn.schemas.validation import ValidationPass
from scfd_syn.utils.hash import hash_string
from scfd_syn.validation.common import fail_result, pass_result, strip_literals


class DedupState:
    """In-memory dedup state, tracked globally and per subtype."""

    def __init__(self, max_per_subtype_pattern: int = 3) -> None:
        self.lexical_hashes: set[str] = set()
        self.pattern_counts: dict[tuple[str, str], int] = {}
        self.max_per_subtype_pattern = max_per_subtype_pattern


def validate_dedup(sample: GeneratedSample, state: DedupState):
    text = sample.edited_function or sample.edited_line or ""
    lexical = hash_string(text)
    if lexical in state.lexical_hashes:
        return fail_result(ValidationPass.DEDUP, "lexical duplicate")

    pattern = _pattern(text)
    key = (sample.catalog_ref.subtype, pattern)
    if state.pattern_counts.get(key, 0) >= state.max_per_subtype_pattern:
        return fail_result(ValidationPass.DEDUP, "family/subtype pattern duplicate limit reached")

    state.lexical_hashes.add(lexical)
    state.pattern_counts[key] = state.pattern_counts.get(key, 0) + 1
    return pass_result(ValidationPass.DEDUP, "dedup ok", pattern=pattern)


def _pattern(text: str) -> str:
    text = strip_literals(text)
    text = re.sub(r"\b[A-Za-z_$][A-Za-z0-9_$]*\b", "ID", text)
    return re.sub(r"\s+", " ", text).strip()
