"""Schemas for LLM-based generation requests and outputs."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from scfd_syn.schemas.catalog import CatalogRef


class GenerationRequest(BaseModel):
    """A fully assembled request to the LLM for one defect-like sample."""
    request_id: str = Field(description="Unique generation request ID")
    template_id: str = Field(description="ID of the StructuralTemplate used")
    catalog_ref: CatalogRef
    prompt_text: str = Field(description="Final prompt sent to the LLM")
    system_prompt: str = Field(default="", description="System-level instruction")
    directive: str = Field(default="", description="Concise edit directive derived from template and strategy")
    family_id: str = Field(default="", description="Coarse family used in prompt organization")
    subtype_id: str = Field(default="", description="Subtype used in prompt organization")
    statement_pattern: str = Field(default="", description="SCFD-Syn v2 statement pattern")
    site_family: str = Field(default="", description="SCFD-Syn v2 site family")
    edit_family: str = Field(default="", description="SCFD-Syn v2 edit operator family")
    operator_id: str = Field(default="", description="Selected compatible edit operator")
    operator_constraints: dict[str, Any] = Field(default_factory=dict)
    template_snapshot: dict[str, Any] = Field(default_factory=dict, description="Machine-readable template summary")
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1)
    round_index: int = Field(default=0, ge=0, description="Which feedback round produced this request")


class GeneratedSample(BaseModel):
    """Raw output from the LLM for a single generation request."""
    sample_id: str = Field(description="Unique sample identifier")
    request_id: str = Field(description="Back-reference to the GenerationRequest")
    catalog_ref: CatalogRef
    raw_completion: str = Field(description="Unprocessed LLM output")
    edited_line: str | None = Field(default=None, description="Extracted edited line after postprocessing")
    edited_function: str | None = Field(default=None, description="Full function with the edit applied")
    changed_lines: list[str] = Field(default_factory=list, description="Changed lines extracted from the model output")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Machine-readable metadata from the model output")
    statement_pattern: str = Field(default="", description="SCFD-Syn v2 statement pattern")
    site_family: str = Field(default="", description="SCFD-Syn v2 site family")
    edit_family: str = Field(default="", description="SCFD-Syn v2 edit operator family")
    operator_id: str = Field(default="", description="Selected compatible edit operator")
    postprocess_success: bool = Field(default=True)
    failure_reason: str = Field(default="")
    prompt_text: str = Field(default="", description="Prompt used to generate this sample")
    generation_time_sec: float = Field(default=0.0, ge=0.0)
    model_name: str = Field(default="", description="LLM model identifier used")
    round_index: int = Field(default=0, ge=0)
