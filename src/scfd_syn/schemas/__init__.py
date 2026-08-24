"""Core data schemas shared across all SCFD-Syn modules."""

from scfd_syn.schemas.base import ProjectPaths, RunConfig, StageResult
from scfd_syn.schemas.catalog import CatalogRef
from scfd_syn.schemas.candidate import CandidateLocation
from scfd_syn.schemas.template import StructuralTemplate
from scfd_syn.schemas.generation import GenerationRequest, GeneratedSample
from scfd_syn.schemas.validation import ValidationPassResult, ValidationReport, AcceptedSample
from scfd_syn.schemas.project_context import (
    BuildEvidence, BuildStatus, ProjectBuildProfile, ProjectContextBuildResult, TestStatus,
)
from scfd_syn.schemas.training import TrainingWindowSample, PredictorResult
from scfd_syn.schemas.feedback import FeedbackDirective
from scfd_syn.schemas.orchestration import RoundSummary

__all__ = [
    "ProjectPaths", "RunConfig", "StageResult",
    "CatalogRef",
    "CandidateLocation",
    "StructuralTemplate",
    "GenerationRequest", "GeneratedSample",
    "ValidationPassResult", "ValidationReport", "AcceptedSample",
    "BuildEvidence", "BuildStatus", "ProjectBuildProfile", "ProjectContextBuildResult", "TestStatus",
    "TrainingWindowSample", "PredictorResult",
    "FeedbackDirective",
    "RoundSummary",
]
