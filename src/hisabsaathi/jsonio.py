"""Strict model-JSON parsing and deterministic JSON serialization."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any, Iterable

from .errors import StrictJSONError
from .models import decimal_text


def parse_strict_json_object(raw: str) -> dict[str, Any]:
    """Parse exactly one JSON object, rejecting wrappers and duplicate keys."""

    if not isinstance(raw, str):
        raise StrictJSONError("Gemma output must be a string")
    if raw != raw.strip():
        raise StrictJSONError("Gemma output must not contain surrounding whitespace")

    def pairs_hook(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise StrictJSONError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> None:
        raise StrictJSONError(f"non-finite JSON number is forbidden: {value}")

    try:
        value = json.loads(
            raw,
            object_pairs_hook=pairs_hook,
            parse_constant=reject_constant,
        )
    except StrictJSONError:
        raise
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise StrictJSONError(f"invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise StrictJSONError("Gemma output root must be a JSON object")
    return value


def canonical_json(value: Any) -> str:
    """Serialize supported values identically across runs and dictionary order."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=_canonical_default,
    )


def _canonical_default(value: Any) -> Any:
    if isinstance(value, Decimal):
        return decimal_text(value)
    if hasattr(value, "to_dict"):
        return value.to_dict()
    raise TypeError(f"cannot serialize {type(value).__name__}")
