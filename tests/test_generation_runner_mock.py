"""Tests for generation runner using a mock client."""

import json
from pathlib import Path

from scfd_syn.generation.client import LLMCompletion
from scfd_syn.generation.example_pool import ExamplePool
from scfd_syn.generation.runner import GenerationRunConfig, run_generation
from scfd_syn.schemas.generation import GenerationRequest

from tests.test_generation_helpers import make_template


class MockClient:
    def __init__(self) -> None:
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> LLMCompletion:
        self.requests.append(request)
        raw = {
            "metadata": {
                "family_id": request.family_id,
                "subtype_id": request.subtype_id,
                "template_id": request.template_id,
                "changed_slot_ids": ["b1_rhs"],
            },
            "edited_function": "void f() {\n  x = z;\n}",
            "changed_lines": ["x = z;"],
        }
        return LLMCompletion(model="mock", raw_completion=json.dumps(raw), latency_sec=0.01)


class TestGenerationRunnerMock:
    def test_runner_builds_prompt_calls_client_and_postprocesses(self):
        client = MockClient()
        template = make_template()
        _requests, samples, summary = run_generation(
            [template],
            client,
            example_pool=ExamplePool(),
            config=GenerationRunConfig(round_index=1, limit=1),
        )

        assert len(client.requests) == 1
        assert len(samples) == 1
        assert samples[0].postprocess_success is True
        assert samples[0].changed_lines == ["x = z;"]
        assert samples[0].metadata["template_id"] == template.template_id
        assert summary["generated"] == 1
        assert summary["postprocess_failed"] == 0

    def test_runner_skips_failed_templates_by_default(self):
        client = MockClient()
        failed = make_template()
        failed.extraction_success = False

        _requests, samples, summary = run_generation([failed], client)

        assert samples == []
        assert summary["selected_templates"] == 0

    def test_project_profile_controls_limited_generation_distribution(self, tmp_path: Path):
        profile_path = tmp_path / "activemq.json"
        profile_path.write_text(
            '{"pattern_budgets": {"method_call": 1.0, "if_condition": 0.0}}',
            encoding="utf-8",
        )
        templates = [
            make_template().model_copy(update={
                "template_id": f"method::{idx}",
                "statement_pattern": "method_call",
            })
            for idx in range(10)
        ] + [
            make_template().model_copy(update={
                "template_id": f"if::{idx}",
                "statement_pattern": "if_condition",
            })
            for idx in range(10)
        ]
        client = MockClient()

        _requests, _samples, summary = run_generation(
            templates,
            client,
            config=GenerationRunConfig(
                limit=5,
                max_workers=1,
                project_profile_path=profile_path,
            ),
        )

        assert summary["template_selection_budget_source"] == "project"
        assert len(client.requests) == 5
        assert {request.statement_pattern for request in client.requests} == {"method_call"}
