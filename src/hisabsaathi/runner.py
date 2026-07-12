"""Inference protocol. Production callers must supply a real Gemma runner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from .errors import GemmaInferenceError, GemmaUnavailableError


Stage = Literal["extraction", "action_cards"]


@dataclass(frozen=True)
class GenerationRequest:
    stage: Stage
    prompt: str
    max_new_tokens: int
    temperature: float = 0.0


@runtime_checkable
class GemmaRunner(Protocol):
    """Minimal boundary implemented by a local or hosted Gemma adapter."""

    @property
    def model_id(self) -> str:
        """Stable Gemma model identifier included in run receipts."""

    def ensure_available(self) -> None:
        """Raise when Gemma cannot be loaded or reached; never silently fallback."""

    def generate_json(self, request: GenerationRequest) -> str:
        """Return one raw JSON object string for the requested stage."""


class TransformersGemmaRunner:
    """Lazy production adapter for a local or Hugging Face Gemma causal LM.

    Optional ML dependencies and model weights load only when availability or
    generation is requested. Loading failure is a hard error: there is no
    alternate model, canned response, or mock path.
    """

    def __init__(
        self,
        model_id: str,
        *,
        device_map: str | dict[str, Any] | None = "auto",
        torch_dtype: str | Any = "auto",
        local_files_only: bool = False,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty Gemma model id or local path")
        self._model_id = model_id
        self._device_map = device_map
        self._torch_dtype = torch_dtype
        self._local_files_only = local_files_only
        self._frontend: Any | None = None
        self._tokenizer: Any | None = None
        self._model: Any | None = None

    @property
    def model_id(self) -> str:
        return self._model_id

    def ensure_available(self) -> None:
        if self._tokenizer is not None and self._model is not None:
            return
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise GemmaUnavailableError(
                "transformers is required for real Gemma inference; install the 'kaggle' extra"
            ) from exc
        load_errors: list[str] = []
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                self._model_id,
                local_files_only=self._local_files_only,
                trust_remote_code=False,
            )
            load_options: dict[str, Any] = {
                "local_files_only": self._local_files_only,
                "trust_remote_code": False,
                "torch_dtype": self._torch_dtype,
            }
            if self._device_map is not None:
                load_options["device_map"] = self._device_map
            model = AutoModelForCausalLM.from_pretrained(self._model_id, **load_options)
            frontend: Any = tokenizer
        except Exception as exc:
            load_errors.append(f"causal loader: {type(exc).__name__}: {exc}")
            try:
                from transformers import AutoModelForImageTextToText, AutoProcessor

                frontend = AutoProcessor.from_pretrained(
                    self._model_id,
                    local_files_only=self._local_files_only,
                    trust_remote_code=False,
                )
                tokenizer = getattr(frontend, "tokenizer", None)
                if tokenizer is None:
                    raise TypeError("Gemma processor does not expose a tokenizer")
                load_options = {
                    "local_files_only": self._local_files_only,
                    "trust_remote_code": False,
                    "torch_dtype": self._torch_dtype,
                }
                if self._device_map is not None:
                    load_options["device_map"] = self._device_map
                model = AutoModelForImageTextToText.from_pretrained(
                    self._model_id, **load_options
                )
            except Exception as conditional_exc:
                load_errors.append(
                    "conditional loader: "
                    f"{type(conditional_exc).__name__}: {conditional_exc}"
                )
                raise GemmaUnavailableError(
                    f"could not load Gemma model {self._model_id!r}: "
                    + " | ".join(load_errors)
                ) from conditional_exc
        model_type = str(getattr(getattr(model, "config", None), "model_type", "")).lower()
        if not model_type.startswith("gemma"):
            del model
            raise GemmaUnavailableError(
                f"model {self._model_id!r} reports model_type={model_type!r}, not Gemma"
            )
        model.eval()
        self._frontend = frontend
        self._tokenizer = tokenizer
        self._model = model

    def generate_json(self, request: GenerationRequest) -> str:
        self.ensure_available()
        assert self._tokenizer is not None
        assert self._model is not None
        frontend = self._frontend or self._tokenizer
        tokenizer = self._tokenizer
        model = self._model
        try:
            output_prefix = ""
            uses_processor = frontend is not tokenizer
            used_chat_template = callable(getattr(frontend, "apply_chat_template", None))
            if uses_processor and used_chat_template:
                output_prefix = _json_assistant_prefix(request.stage)
                user_content = [{"type": "text", "text": request.prompt}]
                assistant_content = [{"type": "text", "text": output_prefix}]
                try:
                    inputs = frontend.apply_chat_template(
                        [
                            {"role": "user", "content": user_content},
                            {"role": "assistant", "content": assistant_content},
                        ],
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                        continue_final_message=True,
                    )
                except (TypeError, ValueError):
                    output_prefix = ""
                    inputs = frontend.apply_chat_template(
                        [{"role": "user", "content": user_content}],
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                        add_generation_prompt=True,
                    )
            elif used_chat_template:
                output_prefix = _json_assistant_prefix(request.stage)
                try:
                    rendered = tokenizer.apply_chat_template(
                        [
                            {"role": "user", "content": request.prompt},
                            {"role": "assistant", "content": output_prefix},
                        ],
                        tokenize=False,
                        continue_final_message=True,
                    )
                except (TypeError, ValueError):
                    output_prefix = ""
                    rendered = tokenizer.apply_chat_template(
                        [{"role": "user", "content": request.prompt}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                # The rendered chat template already contains Gemma's BOS and
                # turn-control tokens. Adding tokenizer special tokens again
                # would produce a duplicate BOS prefix.
                inputs = tokenizer(
                    rendered,
                    return_tensors="pt",
                    add_special_tokens=False,
                )
            else:
                rendered = request.prompt
                inputs = tokenizer(rendered, return_tensors="pt")
            device = getattr(model, "device", None)
            if device is not None and hasattr(inputs, "to"):
                inputs = inputs.to(device)
            input_ids = inputs["input_ids"]
            generation_options: dict[str, Any] = {
                "max_new_tokens": request.max_new_tokens,
                "do_sample": False,
            }
            pad_token_id = getattr(tokenizer, "pad_token_id", None)
            if pad_token_id is None:
                pad_token_id = getattr(tokenizer, "eos_token_id", None)
            if pad_token_id is not None:
                generation_options["pad_token_id"] = pad_token_id
            output = model.generate(**inputs, **generation_options)
            generated = output[0, input_ids.shape[-1] :]
            decoded = tokenizer.decode(generated, skip_special_tokens=True).strip()
            text = isolate_first_json_object(output_prefix + decoded)
        except Exception as exc:
            raise GemmaInferenceError(
                f"Gemma generation failed for stage {request.stage!r}: {exc}"
            ) from exc
        if not text:
            raise GemmaInferenceError(f"Gemma returned empty output for stage {request.stage!r}")
        return text


def _json_assistant_prefix(stage: Stage) -> str:
    """Seed Gemma inside the required root object instead of a prose wrapper."""

    if stage == "extraction":
        return '{"schema_version":"1.0","business_date":'
    return '{"schema_version":"1.0","cards":'


def isolate_first_json_object(text: str) -> str:
    """Remove model chatter while preserving exactly one balanced JSON object.

    Small instruction-tuned models sometimes wrap an otherwise useful object in
    a Markdown fence or append natural-language chatter. The strict schema
    parser still owns JSON decoding, duplicate-key rejection, and all domain
    validation; this function only identifies an unambiguous outer object.
    Multiple object-looking payloads are rejected instead of guessed between.
    """

    if not isinstance(text, str) or not text.strip():
        raise GemmaInferenceError("Gemma returned no JSON object")
    start = text.find("{")
    if start < 0:
        raise GemmaInferenceError("Gemma returned no JSON object")

    depth = 0
    in_string = False
    escaped = False
    end: int | None = None
    for index, char in enumerate(text[start:], start=start):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                raise GemmaInferenceError("Gemma returned malformed JSON framing")
            if depth == 0:
                end = index + 1
                break

    if end is None:
        raise GemmaInferenceError("Gemma returned an incomplete JSON object")
    remainder = text[end:]
    if "{" in remainder or "}" in remainder:
        raise GemmaInferenceError("Gemma returned multiple JSON object payloads")
    return text[start:end]
