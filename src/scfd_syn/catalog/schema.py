"""Pydantic models for the two-level target type catalog."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SubtypeDef(BaseModel):
    """Definition of a single subtype within a coarse family."""
    subtype_id: str = Field(description="Short ID like A1, B2, C3")
    name: str = Field(description="Machine-readable name like call_statement")
    description: str = Field(default="")
    eligible_statement_kinds: list[str] = Field(default_factory=list)
    eligible_parent_types: list[str] = Field(default_factory=list)
    eligible_roles: list[str] = Field(default_factory=list)
    eligible_node_patterns: list[str] = Field(default_factory=list)
    notes: str = Field(default="")
    enabled: bool = Field(default=True)


class CoarseFamilyDef(BaseModel):
    """Definition of a coarse family (first level of the hierarchy)."""
    family_id: str = Field(description="Single letter like A, B, C")
    name: str = Field(description="Machine-readable name like call_interface")
    description: str = Field(default="")
    enabled: bool = Field(default=True)
    subtypes: list[SubtypeDef] = Field(default_factory=list)

    def enabled_subtypes(self) -> list[SubtypeDef]:
        return [s for s in self.subtypes if s.enabled]


class TargetCatalog(BaseModel):
    """The full two-level target type catalog."""
    families: list[CoarseFamilyDef] = Field(default_factory=list)

    def enabled_families(self) -> list[CoarseFamilyDef]:
        return [f for f in self.families if f.enabled]

    def all_enabled_subtypes(self) -> list[tuple[CoarseFamilyDef, SubtypeDef]]:
        result = []
        for fam in self.enabled_families():
            for sub in fam.enabled_subtypes():
                result.append((fam, sub))
        return result

    def get_family(self, family_id: str) -> CoarseFamilyDef | None:
        for f in self.families:
            if f.family_id == family_id:
                return f
        return None

    def get_subtype(self, subtype_id: str) -> tuple[CoarseFamilyDef, SubtypeDef] | None:
        for fam in self.families:
            for sub in fam.subtypes:
                if sub.subtype_id == subtype_id:
                    return fam, sub
        return None

    def subtype_count(self) -> int:
        return sum(len(f.subtypes) for f in self.families)

    def enabled_subtype_count(self) -> int:
        return len(self.all_enabled_subtypes())


class SubtypeMatch(BaseModel):
    """Result of matching a line structure record against a single subtype."""
    family_id: str
    family_name: str
    subtype_id: str
    subtype_name: str
    matched: bool = Field(default=False)
    match_reasons: list[str] = Field(default_factory=list)
    reject_reasons: list[str] = Field(default_factory=list)

    @property
    def qualified_id(self) -> str:
        return f"{self.family_id}/{self.subtype_id}"


class LineMatchResult(BaseModel):
    """All match results for a single line against the full catalog."""
    file_path: str = Field(default="")
    release: str = Field(default="")
    original_line_number: int = Field(default=0)
    statement_kind: str = Field(default="")
    parent_node_type: str = Field(default="")
    role_in_parent: str = Field(default="")
    covering_node_type: str = Field(default="")
    matches: list[SubtypeMatch] = Field(default_factory=list)

    def matched_subtypes(self) -> list[SubtypeMatch]:
        return [m for m in self.matches if m.matched]

    def matched_family_ids(self) -> set[str]:
        return {m.family_id for m in self.matches if m.matched}

    @property
    def is_matched(self) -> bool:
        return any(m.matched for m in self.matches)
