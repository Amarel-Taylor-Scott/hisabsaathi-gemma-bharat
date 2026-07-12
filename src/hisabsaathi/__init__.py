"""HisabSaathi: grounded Gemma note compilation and deterministic accounting."""

from .actions import parse_and_guard_actions
from .errors import (
    GemmaInferenceError,
    GemmaUnavailableError,
    GroundingError,
    HisabSaathiError,
    NumericInventionError,
    SchemaValidationError,
    StrictJSONError,
)
from .extraction import parse_extraction
from .ledger import calculate_ledger
from .models import (
    ActionCard,
    ActionCards,
    Ambiguity,
    CreditEntry,
    DailyNote,
    Extraction,
    IgnoredInstruction,
    Ledger,
    PipelineResult,
    RunReceipt,
    SourceSpan,
    StockRecord,
    Transaction,
)
from .pipeline import HisabSaathiPipeline
from .receipt import build_receipt, sha256_canonical, sha256_text, verify_receipt
from .runner import GemmaRunner, GenerationRequest, TransformersGemmaRunner

__all__ = [
    "ActionCard",
    "ActionCards",
    "Ambiguity",
    "CreditEntry",
    "DailyNote",
    "Extraction",
    "GemmaInferenceError",
    "GemmaRunner",
    "GemmaUnavailableError",
    "GenerationRequest",
    "GroundingError",
    "HisabSaathiError",
    "HisabSaathiPipeline",
    "IgnoredInstruction",
    "Ledger",
    "NumericInventionError",
    "PipelineResult",
    "RunReceipt",
    "SchemaValidationError",
    "SourceSpan",
    "StockRecord",
    "StrictJSONError",
    "Transaction",
    "TransformersGemmaRunner",
    "build_receipt",
    "calculate_ledger",
    "parse_and_guard_actions",
    "parse_extraction",
    "sha256_canonical",
    "sha256_text",
    "verify_receipt",
]
