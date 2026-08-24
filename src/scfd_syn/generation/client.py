"""LLM client abstractions for controlled generation."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Protocol

from pydantic import BaseModel, Field

from scfd_syn.schemas.generation import GenerationRequest


class LLMClientConfig(BaseModel):
    model: str = "gpt-4o-mini"
    temperature: float = 0.8
    max_tokens: int = 512
    retries: int = 2
    api_base: str = ""
    api_key_env: str = "OPENAI_API_KEY"


class LLMAuthenticationError(RuntimeError):
    """Raised for non-retryable LLM authentication/authorization failures."""


class LLMCompletion(BaseModel):
    model: str
    raw_completion: str
    latency_sec: float = Field(default=0.0, ge=0.0)
    retries_used: int = Field(default=0, ge=0)
    usage: dict[str, Any] = Field(default_factory=dict)


class LLMClient(Protocol):
    def generate(self, request: GenerationRequest) -> LLMCompletion:
        """Generate one completion for a request."""


class OpenAIChatClient:
    """Small OpenAI-compatible chat-completions client using stdlib HTTP."""

    def __init__(self, config: LLMClientConfig) -> None:
        self.config = config

    def generate(self, request: GenerationRequest) -> LLMCompletion:
        # Check shutdown event from runner before starting
        from scfd_syn.generation.runner import _shutdown_event
        if _shutdown_event.is_set():
            raise InterruptedError("shutdown requested before API call")

        api_key = os.environ.get(self.config.api_key_env)
        if not api_key:
            raise RuntimeError(f"Missing API key env var: {self.config.api_key_env}")

        base = self.config.api_base.rstrip("/") or "https://api.openai.com/v1"
        url = f"{base}/chat/completions"
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.prompt_text},
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }

        start = time.perf_counter()
        last_error: Exception | None = None
        # Use shorter timeout so Ctrl+C doesn't hang for 180 seconds
        timeout = 60
        max_attempts = self.config.retries + 5  # extra headroom for 429 retries
        for attempt in range(max_attempts):
            # Check shutdown before each retry
            if _shutdown_event.is_set():
                raise InterruptedError("shutdown requested during retry loop")
            try:
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {api_key}",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                content = data["choices"][0]["message"]["content"]
                return LLMCompletion(
                    model=self.config.model,
                    raw_completion=content,
                    latency_sec=time.perf_counter() - start,
                    retries_used=attempt,
                    usage=dict(data.get("usage") or {}),
                )
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code in {401, 403}:
                    raise LLMAuthenticationError(
                        f"LLM authentication failed with HTTP {exc.code}; "
                        f"check {self.config.api_key_env} and API permissions"
                    ) from exc
                if exc.code == 429:
                    wait = min(2 ** attempt + 1, 30)
                    # Interruptible sleep: check shutdown every 0.5 seconds
                    for _ in range(int(wait * 2)):
                        if _shutdown_event.is_set():
                            raise InterruptedError("shutdown during 429 backoff")
                        time.sleep(0.5)
                    continue
                if attempt < self.config.retries:
                    time.sleep(min(2 ** attempt, 4))
            except (urllib.error.URLError, TimeoutError, OSError, KeyError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < self.config.retries:
                    time.sleep(min(2 ** attempt, 4))
        raise RuntimeError(f"LLM request failed after retries: {last_error}")


class DryRunLLMClient:
    """Deterministic local client used for tests and artifact wiring checks."""

    def __init__(self, model: str = "dry-run-local") -> None:
        self.model = model

    def generate(self, request: GenerationRequest) -> LLMCompletion:
        start = time.perf_counter()
        snapshot = request.template_snapshot
        function_source = snapshot.get("function_source") or snapshot.get("target_line", "")
        slots = snapshot.get("editable_slots", [])
        changed_slot_ids = [slots[0]["slot_id"]] if slots else []
        changed_line = snapshot.get("target_line", "")
        if changed_line:
            changed_line = changed_line + " /* defect-like */"
        raw = {
            "metadata": {
                "family_id": request.family_id,
                "subtype_id": request.subtype_id,
                "template_id": request.template_id,
                "changed_slot_ids": changed_slot_ids,
                "rationale": "dry-run deterministic local edit",
            },
            "edited_function": function_source.replace(snapshot.get("target_line", ""), changed_line, 1)
            if changed_line else function_source,
            "changed_lines": [changed_line] if changed_line else [],
        }
        return LLMCompletion(
            model=self.model,
            raw_completion=json.dumps(raw, ensure_ascii=False),
            latency_sec=time.perf_counter() - start,
            retries_used=0,
        )
