"""End-to-end note compilation with mandatory Gemma inference."""

from __future__ import annotations

from .actions import normalize_action_references, parse_and_guard_actions
from .errors import GemmaInferenceError, GemmaUnavailableError
from .extraction import normalize_unique_source_spans, parse_extraction
from .ledger import calculate_ledger
from .models import DailyNote, PipelineResult
from .prompts import action_request, extraction_request
from .receipt import build_receipt
from .runner import GemmaRunner, GenerationRequest


class HisabSaathiPipeline:
    """Two-stage Gemma pipeline with deterministic validation between stages."""

    def __init__(self, runner: GemmaRunner):
        if runner is None:
            raise GemmaUnavailableError("a Gemma runner is required; no fallback is permitted")
        self._runner = runner

    def run(self, note: DailyNote) -> PipelineResult:
        model_id = getattr(self._runner, "model_id", None)
        if not isinstance(model_id, str) or not model_id.strip():
            raise GemmaUnavailableError("Gemma runner must expose a non-empty model_id")
        try:
            availability = self._runner.ensure_available()
        except GemmaUnavailableError:
            raise
        except Exception as exc:
            raise GemmaUnavailableError(f"Gemma availability check failed: {exc}") from exc
        if availability is False:
            raise GemmaUnavailableError("Gemma runner reported unavailable")

        extraction_raw = self._generate(extraction_request(note))
        extraction_raw = normalize_unique_source_spans(extraction_raw, note.text)
        extraction = parse_extraction(extraction_raw, note.text)
        ledger = calculate_ledger(extraction)
        actions_raw = self._generate(action_request(extraction, ledger, note.output_language))
        actions_raw = normalize_action_references(actions_raw, extraction, ledger)
        actions = parse_and_guard_actions(actions_raw, extraction, ledger)
        receipt = build_receipt(
            note_text=note.text,
            model_id=model_id,
            extraction=extraction,
            ledger=ledger,
            actions=actions,
        )
        return PipelineResult(extraction, ledger, actions, receipt)

    def _generate(self, request: GenerationRequest) -> str:
        try:
            result = self._runner.generate_json(request)
        except GemmaUnavailableError:
            raise
        except Exception as exc:
            raise GemmaInferenceError(f"Gemma {request.stage} generation failed: {exc}") from exc
        if not isinstance(result, str):
            raise GemmaInferenceError(
                f"Gemma {request.stage} generation returned {type(result).__name__}, not str"
            )
        return result
