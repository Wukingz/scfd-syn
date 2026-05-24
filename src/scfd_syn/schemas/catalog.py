"""Schemas for the two-level target type catalog."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SubtypeRef(BaseModel):
    """Reference to a specific subtype within a family."""
    family: str = Field(description="Coarse family name (first level)")
    subtype: str = Field(description="Fine-grained subtype (second level)")
    description: str = Field(default="", description="Human-readable description")
    structural_pattern: str = Field(default="", description="Optional regex or AST pattern hint")


class CatalogRef(BaseModel):
    """A resolved pointer into the target type hierarchy."""
    family: str = Field(description="Coarse family name")
    subtype: str = Field(description="Specific subtype within the family")
    weight: float = Field(default=1.0, ge=0.0, description="Selection weight (adjusted by feedback)")
    enabled: bool = Field(default=True, description="Whether this entry is active in the current round")

    @property
    def qualified_name(self) -> str:
        return f"{self.family}/{self.subtype}"
