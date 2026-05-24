"""Schemas for structural templates."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from scfd_syn.schemas.catalog import CatalogRef


class EditableSlot(BaseModel):
    """A region within a template that the generator may modify."""
    slot_id: str = Field(description="Unique slot identifier within the template")
    slot_type: str = Field(description="Semantic type, e.g. argument_expr, rhs_expr, comparator")
    original_text: str = Field(description="Original source text in the slot")
    start_offset: int = Field(ge=0, description="Character offset from function start")
    end_offset: int = Field(ge=0, description="Character offset end")
    line_number: int = Field(default=0, ge=0, description="1-based line number of this slot")
    description: str = Field(default="", description="What this slot represents structurally")


class ForbiddenRegion(BaseModel):
    """A region the generator must NOT modify."""
    start_offset: int = Field(ge=0)
    end_offset: int = Field(ge=0)
    reason: str = Field(default="", description="Why this region is protected")


class GenerationHint(BaseModel):
    """Guidance for the generator about what kind of edit to apply."""
    hint_type: str = Field(description="e.g. substitute_argument, change_condition, swap_operator")
    target_slot: str = Field(default="", description="slot_id this hint targets")
    description: str = Field(default="", description="Human-readable guidance")


class TemplateConstraints(BaseModel):
    """Structural constraints the generator must respect."""
    model_config = ConfigDict(populate_by_name=True)

    max_changed_lines: int = Field(default=1, ge=1)
    max_changed_slots: int = Field(default=3, ge=1)
    preserve_statement_kind: bool = Field(default=True)
    preserve_control_flow_topology: bool = Field(default=True)
    preserve_signature_by_default: bool = Field(default=True, alias="preserve_signature")
    require_existing_symbols: bool = Field(default=False)
    require_type_compatible_substitution: bool = Field(default=True, alias="require_type_compatible")

    @property
    def preserve_signature(self) -> bool:
        """Backward-compatible alias for older stage reports and code."""
        return self.preserve_signature_by_default

    @property
    def require_type_compatible(self) -> bool:
        """Backward-compatible alias for older stage reports and code."""
        return self.require_type_compatible_substitution


class StructuralTemplate(BaseModel):
    """A template derived from a candidate, ready for controlled generation."""
    template_id: str = Field(description="Unique template identifier")
    candidate_id: str = Field(default="", description="Source candidate ID for traceability")

    family_id: str = Field(default="", description="Coarse family")
    family_name: str = Field(default="", description="Family human name")
    subtype_id: str = Field(default="", description="Fine-grained subtype")
    subtype_name: str = Field(default="", description="Subtype human name")

    statement_pattern: str = Field(default="", description="SCFD-Syn v2 statement pattern")
    site_family: str = Field(default="", description="SCFD-Syn v2 site family (where)")
    policy_tier: str = Field(default="", description="SCFD-Syn v2 pattern policy tier")
    edit_family: str = Field(default="", description="SCFD-Syn v2 edit family (how)")
    operator_id: str = Field(default="", description="Selected compatible edit operator")
    operator_requires_ast: bool = Field(default=False)
    operator_requires_context: bool = Field(default=False)

    catalog_ref: CatalogRef = Field(description="Target type this template serves")
    function_source: str = Field(description="Full source of the enclosing function")
    target_line: str = Field(default="", description="The source line being targeted")
    target_line_number: int = Field(default=0, ge=0, description="1-based line number in original file")
    target_line_offset: int = Field(ge=0, description="Character offset of the target line within function_source")

    statement_kind: str = Field(default="", description="Statement type at target line")
    node_type: str = Field(default="", description="Covering AST node type")

    editable_slots: list[EditableSlot] = Field(default_factory=list)
    forbidden_regions: list[ForbiddenRegion] = Field(default_factory=list)
    generation_hints: list[GenerationHint] = Field(default_factory=list)
    constraints: TemplateConstraints = Field(default_factory=TemplateConstraints)

    visible_symbols: list[str] = Field(default_factory=list, description="Identifiers visible in scope")
    context_window: list[str] = Field(
        default_factory=list,
        description="Visible source window: context_before + target_line + context_after",
    )
    context_before: list[str] = Field(default_factory=list)
    context_after: list[str] = Field(default_factory=list)

    file_path: str = Field(default="", description="Source file for traceability")
    function_name: str = Field(default="", description="Enclosing function name")
    release: str = Field(default="", description="Dataset release")

    extraction_success: bool = Field(default=True)
    failure_reason: str = Field(default="", description="Why extraction failed, if it did")
