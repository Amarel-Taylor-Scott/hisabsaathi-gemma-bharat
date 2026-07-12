"""Lightweight adapter tests with explicit TEST-ONLY transformer doubles."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from hisabsaathi import (
    GemmaUnavailableError,
    GenerationRequest,
    TransformersGemmaRunner,
)
from hisabsaathi.errors import GemmaInferenceError
from hisabsaathi.runner import isolate_first_json_object


class TestOnlyInputIds:
    """TEST DOUBLE for a token tensor."""

    __test__ = False
    shape = (1, 3)


class TestOnlyBatch(dict):
    """TEST DOUBLE for tokenizer tensor batches."""

    __test__ = False

    def to(self, device: object) -> "TestOnlyBatch":
        self["moved_to"] = device
        return self


class TestOnlyOutput:
    """TEST DOUBLE for generated token output."""

    __test__ = False

    def __getitem__(self, key: object) -> list[int]:
        assert isinstance(key, tuple)
        return [7, 8]


class TestOnlyTokenizer:
    """TEST DOUBLE for AutoTokenizer."""

    __test__ = False
    pad_token_id = None
    eos_token_id = 1
    load_calls = 0
    last_tokenize_options: dict[str, object] | None = None
    last_messages: list[dict[str, str]] | None = None
    last_template_options: dict[str, object] | None = None

    @classmethod
    def from_pretrained(cls, model_id: str, **kwargs: object) -> "TestOnlyTokenizer":
        cls.load_calls += 1
        return cls()

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: object) -> str:
        type(self).last_messages = messages
        type(self).last_template_options = kwargs
        return "CHAT:" + messages[0]["content"]

    def __call__(
        self,
        rendered: str,
        *,
        return_tensors: str,
        **kwargs: object,
    ) -> TestOnlyBatch:
        type(self).last_tokenize_options = {
            "rendered": rendered,
            "return_tensors": return_tensors,
            **kwargs,
        }
        return TestOnlyBatch(input_ids=TestOnlyInputIds())

    def decode(self, tokens: list[int], *, skip_special_tokens: bool) -> str:
        return "[]}"


class TestOnlyModel:
    """TEST DOUBLE for a Gemma causal LM."""

    __test__ = False
    load_calls = 0
    last_generation: dict[str, object] | None = None

    def __init__(self, model_type: str = "gemma3_text") -> None:
        self.config = SimpleNamespace(model_type=model_type)
        self.device = "cpu"
        self.eval_called = False

    @classmethod
    def from_pretrained(cls, model_id: str, **kwargs: object) -> "TestOnlyModel":
        cls.load_calls += 1
        return cls()

    def eval(self) -> None:
        self.eval_called = True

    def generate(self, **kwargs: object) -> TestOnlyOutput:
        type(self).last_generation = kwargs
        return TestOnlyOutput()


class TestOnlyProcessor:
    """TEST DOUBLE for a multimodal Gemma processor used in text-only mode."""

    __test__ = False
    last_messages: list[dict[str, object]] | None = None
    last_options: dict[str, object] | None = None

    def __init__(self) -> None:
        self.tokenizer = TestOnlyTokenizer()

    @classmethod
    def from_pretrained(cls, model_id: str, **kwargs: object) -> "TestOnlyProcessor":
        return cls()

    def apply_chat_template(
        self, messages: list[dict[str, object]], **kwargs: object
    ) -> TestOnlyBatch:
        type(self).last_messages = messages
        type(self).last_options = kwargs
        return TestOnlyBatch(input_ids=TestOnlyInputIds())


def install_test_only_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("transformers")
    module.AutoTokenizer = TestOnlyTokenizer
    module.AutoModelForCausalLM = TestOnlyModel
    monkeypatch.setitem(sys.modules, "transformers", module)


def test_adapter_is_lazy_and_generation_is_deterministic(monkeypatch: pytest.MonkeyPatch) -> None:
    install_test_only_transformers(monkeypatch)
    TestOnlyTokenizer.load_calls = 0
    TestOnlyTokenizer.last_tokenize_options = None
    TestOnlyTokenizer.last_messages = None
    TestOnlyTokenizer.last_template_options = None
    TestOnlyModel.load_calls = 0
    runner = TransformersGemmaRunner("google/gemma-test-path", local_files_only=True)
    assert TestOnlyTokenizer.load_calls == TestOnlyModel.load_calls == 0
    result = runner.generate_json(GenerationRequest("action_cards", "prompt", 50))
    assert result == '{"schema_version":"1.0","cards":[]}'
    assert TestOnlyTokenizer.load_calls == TestOnlyModel.load_calls == 1
    assert TestOnlyModel.last_generation is not None
    assert TestOnlyModel.last_generation["do_sample"] is False
    assert TestOnlyModel.last_generation["max_new_tokens"] == 50
    assert TestOnlyTokenizer.last_tokenize_options is not None
    assert TestOnlyTokenizer.last_tokenize_options["add_special_tokens"] is False
    assert TestOnlyTokenizer.last_messages == [
        {"role": "user", "content": "prompt"},
        {"role": "assistant", "content": '{"schema_version":"1.0","cards":'},
    ]
    assert TestOnlyTokenizer.last_template_options == {
        "tokenize": False,
        "continue_final_message": True,
    }
    runner.ensure_available()
    assert TestOnlyTokenizer.load_calls == TestOnlyModel.load_calls == 1


def test_adapter_rejects_non_gemma_model_type(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("transformers")
    module.AutoTokenizer = TestOnlyTokenizer

    class TestOnlyWrongModel(TestOnlyModel):
        """TEST DOUBLE reporting a forbidden non-Gemma type."""

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: object) -> "TestOnlyWrongModel":
            return cls(model_type="llama")

    module.AutoModelForCausalLM = TestOnlyWrongModel
    monkeypatch.setitem(sys.modules, "transformers", module)
    with pytest.raises(GemmaUnavailableError, match="not Gemma"):
        TransformersGemmaRunner("wrong-model").ensure_available()


def test_adapter_falls_back_to_conditional_gemma_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = types.ModuleType("transformers")
    module.AutoTokenizer = TestOnlyTokenizer

    class TestOnlyCausalFailure(TestOnlyModel):
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: object) -> "TestOnlyModel":
            raise ValueError("conditional Gemma is not a causal-auto architecture")

    class TestOnlyConditionalModel(TestOnlyModel):
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: object) -> "TestOnlyModel":
            return cls(model_type="gemma3")

    module.AutoModelForCausalLM = TestOnlyCausalFailure
    module.AutoProcessor = TestOnlyProcessor
    module.AutoModelForImageTextToText = TestOnlyConditionalModel
    monkeypatch.setitem(sys.modules, "transformers", module)
    TestOnlyProcessor.last_messages = None
    TestOnlyProcessor.last_options = None

    runner = TransformersGemmaRunner("google/gemma-3-4b-it", local_files_only=True)
    result = runner.generate_json(GenerationRequest("action_cards", "prompt", 25))

    assert result == '{"schema_version":"1.0","cards":[]}'
    assert TestOnlyProcessor.last_messages == [
        {"role": "user", "content": [{"type": "text", "text": "prompt"}]},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": '{"schema_version":"1.0","cards":'}
            ],
        },
    ]
    assert TestOnlyProcessor.last_options == {
        "tokenize": True,
        "return_dict": True,
        "return_tensors": "pt",
        "continue_final_message": True,
    }


def test_adapter_has_no_missing_dependency_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(GemmaUnavailableError, match="transformers is required"):
        TransformersGemmaRunner("google/gemma").ensure_available()


@pytest.mark.parametrize("model_id", ["", "   "])
def test_adapter_requires_model_identifier(model_id: str) -> None:
    with pytest.raises(ValueError):
        TransformersGemmaRunner(model_id)


def test_isolates_fenced_object_and_ignores_non_object_chatter() -> None:
    raw = '```json\n{"text":"brace } inside", "nested":{"x":1}}\n``` trailing words'
    assert isolate_first_json_object(raw) == '{"text":"brace } inside", "nested":{"x":1}}'


@pytest.mark.parametrize(
    "raw,match",
    [
        ("no object here", "no JSON object"),
        ('prefix {"x":1', "incomplete"),
        ('{"x":1} then {"y":2}', "multiple"),
    ],
)
def test_json_object_isolation_fails_closed_on_ambiguous_framing(
    raw: str, match: str
) -> None:
    with pytest.raises(GemmaInferenceError, match=match):
        isolate_first_json_object(raw)
