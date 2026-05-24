"""Controlled defect-like sample generation."""

from scfd_syn.generation.client import DryRunLLMClient, LLMClientConfig, OpenAIChatClient
from scfd_syn.generation.directive_builder import GenerationDirective, build_directive
from scfd_syn.generation.example_pool import ExamplePool, GenerationExample
from scfd_syn.generation.postprocess import ParsedGeneration, postprocess_completion
from scfd_syn.generation.prompt_builder import build_generation_request, build_prompt_text
from scfd_syn.generation.runner import (
    GenerationRunConfig,
    export_generation_artifacts,
    load_templates,
    run_generation,
    run_generation_from_artifacts,
)

__all__ = [
    "DryRunLLMClient",
    "ExamplePool",
    "GenerationDirective",
    "GenerationExample",
    "GenerationRunConfig",
    "LLMClientConfig",
    "OpenAIChatClient",
    "ParsedGeneration",
    "build_directive",
    "build_generation_request",
    "build_prompt_text",
    "export_generation_artifacts",
    "load_templates",
    "postprocess_completion",
    "run_generation",
    "run_generation_from_artifacts",
]
