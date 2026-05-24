"""Few-shot example pool organized by family and subtype."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from scfd_syn.utils.io import read_jsonl


class GenerationExample(BaseModel):
    """A validated prior edit used as a few-shot example."""

    family_id: str
    subtype_id: str
    original_function: str
    edited_function: str
    changed_lines: list[str] = Field(default_factory=list)
    validation_summary: str = ""
    usefulness_score: float = Field(default=1.0, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExamplePool:
    """Two-level example index: family -> subtype -> examples."""

    def __init__(self, examples: list[GenerationExample] | None = None) -> None:
        self._by_family: dict[str, list[GenerationExample]] = defaultdict(list)
        self._by_subtype: dict[str, dict[str, list[GenerationExample]]] = defaultdict(lambda: defaultdict(list))
        for example in examples or []:
            self.add(example)

    def add(self, example: GenerationExample) -> None:
        self._by_family[example.family_id].append(example)
        self._by_subtype[example.family_id][example.subtype_id].append(example)

    def family_count(self, family_id: str) -> int:
        return len(self._by_family.get(family_id, []))

    def subtype_count(self, family_id: str, subtype_id: str) -> int:
        return len(self._by_subtype.get(family_id, {}).get(subtype_id, []))

    def retrieve(self, family_id: str, subtype_id: str, *, k: int = 3) -> list[GenerationExample]:
        """Return exact subtype examples first, then family-level fallbacks."""
        if k <= 0:
            return []

        exact = self._rank(self._by_subtype.get(family_id, {}).get(subtype_id, []))
        chosen = list(exact[:k])
        if len(chosen) >= k:
            return chosen

        seen = {id(ex) for ex in chosen}
        fallback = [ex for ex in self._rank(self._by_family.get(family_id, [])) if id(ex) not in seen]
        chosen.extend(fallback[: k - len(chosen)])
        return chosen

    @classmethod
    def from_jsonl(cls, path: Path) -> ExamplePool:
        if not path.exists():
            return cls()
        return cls([GenerationExample(**record) for record in read_jsonl(path)])

    @staticmethod
    def _rank(examples: list[GenerationExample]) -> list[GenerationExample]:
        return sorted(examples, key=lambda ex: ex.usefulness_score, reverse=True)
