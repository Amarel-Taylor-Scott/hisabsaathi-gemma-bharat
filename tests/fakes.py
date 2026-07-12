"""TEST-ONLY Gemma runner double. Never import this module from production."""

from __future__ import annotations

from collections import deque
from typing import Any

from hisabsaathi import GemmaUnavailableError, GenerationRequest


class TestOnlyGemmaRunner:
    """TEST DOUBLE: deterministic queued responses implementing GemmaRunner."""

    __test__ = False

    def __init__(
        self,
        responses: list[Any],
        *,
        model_id: str = "google/gemma-test-only",
        available: bool = True,
        availability_error: Exception | None = None,
    ) -> None:
        self.model_id = model_id
        self.responses = deque(responses)
        self.available = available
        self.availability_error = availability_error
        self.requests: list[GenerationRequest] = []

    def ensure_available(self) -> None | bool:
        if self.availability_error is not None:
            raise self.availability_error
        if not self.available:
            return False
        return None

    def generate_json(self, request: GenerationRequest) -> str:
        self.requests.append(request)
        if not self.responses:
            raise AssertionError("TEST DOUBLE has no queued response")
        response = self.responses.popleft()
        if isinstance(response, Exception):
            raise response
        return response


class TestOnlyUnavailableRunner:
    """TEST DOUBLE: explicit runner whose availability check hard-fails."""

    __test__ = False
    model_id = "google/gemma-test-only-unavailable"

    def ensure_available(self) -> None:
        raise GemmaUnavailableError("TEST DOUBLE: no Gemma weights")

    def generate_json(self, request: GenerationRequest) -> str:
        raise AssertionError("generation must not run when unavailable")
