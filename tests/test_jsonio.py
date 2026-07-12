from decimal import Decimal

import pytest

from hisabsaathi import StrictJSONError, sha256_canonical
from hisabsaathi.jsonio import canonical_json, parse_strict_json_object


def test_parse_exact_json_object() -> None:
    assert parse_strict_json_object('{"x":1}') == {"x": 1}


@pytest.mark.parametrize(
    "raw",
    [
        ' {"x":1}',
        '{"x":1}\n',
        'json wrapper\n{"x":1}',
        '{"x":1} trailing',
        "[1,2]",
        '"text"',
    ],
)
def test_rejects_wrappers_whitespace_and_non_objects(raw: str) -> None:
    with pytest.raises(StrictJSONError):
        parse_strict_json_object(raw)


def test_rejects_duplicate_keys_at_any_depth() -> None:
    with pytest.raises(StrictJSONError, match="duplicate JSON key"):
        parse_strict_json_object('{"x":{"a":1,"a":2}}')


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_rejects_non_finite_json_numbers(constant: str) -> None:
    with pytest.raises(StrictJSONError):
        parse_strict_json_object('{"x":' + constant + "}")


def test_canonical_json_is_unicode_and_key_order_stable() -> None:
    left = canonical_json({"z": "चीनी", "a": Decimal("1.500")})
    right = canonical_json({"a": Decimal("1.5"), "z": "चीनी"})
    assert left == right == '{"a":"1.5","z":"चीनी"}'
    assert sha256_canonical({"z": "चीनी", "a": Decimal("1.500")}) == sha256_canonical(
        {"a": Decimal("1.5"), "z": "चीनी"}
    )
