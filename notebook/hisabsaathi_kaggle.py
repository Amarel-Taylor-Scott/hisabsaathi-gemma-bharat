# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # HisabSaathi: a grounded Gemma closing-note companion
#
# This is the thin Kaggle execution surface for the canonical HisabSaathi
# package. It does **not** duplicate the extraction schema, ledger, action guard,
# or frozen evaluation gold inside notebook cells. Instead it imports the exact
# build-window source and fixtures from the attached private dataset
# `taylorsamarel/hisabsaathi-source-build-window`.
#
# Gemma 3 4B IT performs both model stages. There is no canned response,
# proprietary API, fixture replay, or alternate-model fallback. Deterministic
# package code validates source spans, computes the ledger, guards action-card
# numerals, and creates content-addressed per-note receipts.
#
# Official references: [Gemma for Bharat](https://www.kaggle.com/competitions/gemma-for-bharat-gd-go-c-jis-university-2026),
# [Gemma 3 model card](https://ai.google.dev/gemma/docs/core/model_card_3), and
# [Gemma 3 on Kaggle](https://www.kaggle.com/models/google/gemma-3).

# %%
from __future__ import annotations

import copy
import hashlib
import html
import importlib
import json
import os
import platform
import re
import shutil
import sys
import time
import traceback
import zipfile
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


NOTEBOOK_VERSION = "hisabsaathi-canonical-kaggle-v2"
SOURCE_DATASET = "taylorsamarel/hisabsaathi-source-build-window"
MODEL_SOURCE = "google/gemma-3/transformers/gemma-3-4b-it/1"
KERNEL_REF = "taylorsamarel/hisabsaathi-grounded-mixed-language-kirana-ledger"
SELECTED_CASE_IDS = ("HS-001", "HS-003")
STAGE_CAPS = {"extraction": 768, "action_cards": 384}
INPUT_DIR = Path("/kaggle/input")
WORKING_DIR = Path("/kaggle/working")
EXTRACT_ROOT = WORKING_DIR / "hisabsaathi_canonical_v2"
RUN_STARTED_UTC = datetime.now(timezone.utc).isoformat()
RUN_STARTED_MONOTONIC = time.perf_counter()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_tree(root: Path) -> str:
    """Hash relative paths and file contents for a mounted directory tree."""

    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        raise RuntimeError(f"Cannot hash empty directory tree: {root}")
    for path in files:
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
        digest.update(b"\0")
    return digest.hexdigest()


def error_record(exc: BaseException, *, include_traceback: bool = True) -> dict[str, Any]:
    result = {
        "type": type(exc).__name__,
        "message": str(exc)[:2000],
    }
    if include_traceback:
        result["traceback"] = traceback.format_exc(limit=12)
    return result


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)


RUN_STATE: dict[str, Any] = {
    "notebook_version": NOTEBOOK_VERSION,
    "status": "initializing",
    "started_utc": RUN_STARTED_UTC,
    "source_dataset": SOURCE_DATASET,
    "model_source": MODEL_SOURCE,
    "selected_case_ids": list(SELECTED_CASE_IDS),
}
BOOTSTRAP_ERROR: dict[str, Any] | None = None
CASE_RESULTS: list[dict[str, Any]] = []
GENERATION_EVENTS: list[dict[str, Any]] = []
SOURCE_INFO: dict[str, Any] = {}
MODEL_INFO: dict[str, Any] = {}
FIXTURE_DATA: dict[str, Any] | None = None

# %% [markdown]
# ## 1. Import the exact build-window package and frozen fixtures
#
# Kaggle mounts the private source dataset read-only. The primary supported
# layout is one unambiguous dataset root containing `src/hisabsaathi/` and
# `evaluation/fixtures.json`; both directory trees are hashed before import.
# `src.zip` plus `evaluation.zip` remains a compatibility fallback and both
# archives are hashed before extraction. The imported `hisabsaathi` module must
# resolve inside the selected source root. Multiple plausible direct roots,
# wrong imports, or missing fixtures fail closed while the final artifact cell
# still writes an honest run report.

# %%
def locate_dataset_archive(filename: str) -> Path:
    mount_slug = SOURCE_DATASET.split("/", 1)[1]
    preferred = INPUT_DIR / mount_slug / filename
    if preferred.is_file():
        return preferred
    candidates = sorted(
        path
        for path in INPUT_DIR.glob(f"**/{filename}")
        if mount_slug in str(path)
    )
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {filename!r} from {SOURCE_DATASET}; "
            f"found {[str(path) for path in candidates]}"
        )
    return candidates[0]


def locate_direct_dataset_root() -> Path | None:
    mount_slug = SOURCE_DATASET.split("/", 1)[1]
    candidates: set[Path] = set()
    preferred = INPUT_DIR / mount_slug
    if (
        (preferred / "src" / "hisabsaathi" / "__init__.py").is_file()
        and (preferred / "evaluation" / "fixtures.json").is_file()
    ):
        candidates.add(preferred.resolve())
    for package_init in INPUT_DIR.glob("**/src/hisabsaathi/__init__.py"):
        candidate = package_init.parents[2]
        if (
            mount_slug in str(candidate)
            and (candidate / "evaluation" / "fixtures.json").is_file()
        ):
            candidates.add(candidate.resolve())
    ordered = sorted(candidates)
    if len(ordered) > 1:
        raise RuntimeError(
            "Ambiguous direct source dataset roots; refusing to choose: "
            f"{[str(path) for path in ordered]}"
        )
    return ordered[0] if ordered else None


def safe_extract(archive_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(
                    f"Unsafe path {member.filename!r} in {archive_path.name}"
                )
        archive.extractall(destination)


def one_match(paths: list[Path], label: str) -> Path:
    unique = sorted({path.resolve() for path in paths})
    if len(unique) != 1:
        raise RuntimeError(f"Expected one {label}; found {[str(path) for path in unique]}")
    return unique[0]


try:
    if not INPUT_DIR.is_dir() or not WORKING_DIR.is_dir():
        raise RuntimeError(
            "This notebook must execute on Kaggle with /kaggle/input and "
            "/kaggle/working mounted. No local fake mode exists."
        )

    direct_dataset_root = locate_direct_dataset_root()
    if direct_dataset_root is not None:
        package_root = direct_dataset_root / "src"
        package_init = package_root / "hisabsaathi" / "__init__.py"
        fixtures_path = direct_dataset_root / "evaluation" / "fixtures.json"
        source_layout_info = {
            "layout": "direct_directories",
            "dataset_root": str(direct_dataset_root),
            "source_tree_sha256": sha256_tree(package_root),
            "evaluation_tree_sha256": sha256_tree(direct_dataset_root / "evaluation"),
        }
    else:
        source_zip = locate_dataset_archive("src.zip")
        evaluation_zip = locate_dataset_archive("evaluation.zip")
        source_zip_sha256 = sha256_file(source_zip)
        evaluation_zip_sha256 = sha256_file(evaluation_zip)
        if EXTRACT_ROOT.exists():
            shutil.rmtree(EXTRACT_ROOT)
        source_extract = EXTRACT_ROOT / "source"
        evaluation_extract = EXTRACT_ROOT / "evaluation"
        safe_extract(source_zip, source_extract)
        safe_extract(evaluation_zip, evaluation_extract)
        package_init = one_match(
            list(source_extract.glob("**/hisabsaathi/__init__.py")),
            "hisabsaathi package in src.zip",
        )
        package_root = package_init.parent.parent
        fixtures_path = one_match(
            list(evaluation_extract.glob("**/fixtures.json")),
            "evaluation/fixtures.json in evaluation.zip",
        )
        source_layout_info = {
            "layout": "zip_fallback",
            "src_zip_path": str(source_zip),
            "src_zip_sha256": source_zip_sha256,
            "evaluation_zip_path": str(evaluation_zip),
            "evaluation_zip_sha256": evaluation_zip_sha256,
        }

    if not package_init.is_file() or not fixtures_path.is_file():
        raise FileNotFoundError(
            f"Selected source layout is incomplete: package={package_init}, "
            f"fixtures={fixtures_path}"
        )
    sys.path.insert(0, str(package_root))
    for module_name in list(sys.modules):
        if module_name == "hisabsaathi" or module_name.startswith("hisabsaathi."):
            del sys.modules[module_name]
    hisabsaathi_module = importlib.import_module("hisabsaathi")
    imported_path = Path(hisabsaathi_module.__file__).resolve()
    if package_root.resolve() not in imported_path.parents:
        raise RuntimeError(
            f"Imported hisabsaathi from {imported_path}, not selected root {package_root}"
        )
    FIXTURE_DATA = json.loads(fixtures_path.read_text(encoding="utf-8"))
    case_ids = [case["id"] for case in FIXTURE_DATA.get("cases", [])]
    missing_cases = sorted(set(SELECTED_CASE_IDS) - set(case_ids))
    if len(case_ids) != 12 or len(set(case_ids)) != 12 or missing_cases:
        raise RuntimeError(
            f"Frozen fixture contract mismatch: count={len(case_ids)}, "
            f"unique={len(set(case_ids))}, missing_selected={missing_cases}"
        )

    from hisabsaathi import (  # noqa: E402
        DailyNote,
        GenerationRequest,
        HisabSaathiPipeline,
        TransformersGemmaRunner,
    )
    from hisabsaathi.runner import _json_assistant_prefix  # noqa: E402

    import torch  # noqa: E402
    import transformers  # noqa: E402

    torch.manual_seed(20260712)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    SOURCE_INFO = {
        "dataset": SOURCE_DATASET,
        **source_layout_info,
        "fixtures_path": str(fixtures_path),
        "fixtures_sha256": sha256_file(fixtures_path),
        "fixture_case_count": len(case_ids),
        "imported_package_path": str(imported_path),
    }
    RUN_STATE["status"] = "source_ready"
    print(f"Imported canonical package: {imported_path}")
    print(f"Frozen fixture SHA-256: {SOURCE_INFO['fixtures_sha256']}")
except Exception as exc:
    BOOTSTRAP_ERROR = error_record(exc)
    RUN_STATE["status"] = "source_bootstrap_failed"
    RUN_STATE["bootstrap_error"] = BOOTSTRAP_ERROR
    print(f"SOURCE BOOTSTRAP FAILED: {BOOTSTRAP_ERROR['type']}: {BOOTSTRAP_ERROR['message']}")

# %% [markdown]
# ## 2. Discover the attached Gemma 3 4B checkpoint
#
# Discovery accepts only a local `config.json` whose path identifies
# `gemma-3-4b-it` and whose model type identifies Gemma. The production runner
# loads with `local_files_only=True`, CPU placement, `torch_dtype="auto"`, and
# no alternate-model branch.

# %%
def discover_gemma_3_4b(root: Path) -> Path:
    preferred = root / "gemma-3" / "transformers" / "gemma-3-4b-it" / "1"
    candidates: list[Path] = []
    if (preferred / "config.json").is_file():
        candidates.append(preferred)
    for config_path in root.glob("**/config.json"):
        candidate = config_path.parent
        if "gemma-3-4b-it" in str(candidate).lower() and candidate not in candidates:
            candidates.append(candidate)

    verified: list[Path] = []
    for candidate in candidates:
        try:
            config = json.loads((candidate / "config.json").read_text(encoding="utf-8"))
        except Exception:
            continue
        identity = " ".join(
            [
                str(config.get("model_type", "")),
                " ".join(config.get("architectures", []) or []),
                str(config.get("_name_or_path", "")),
                str(candidate),
            ]
        ).lower()
        if "gemma" in identity and "gemma-3-4b-it" in identity:
            verified.append(candidate)
    if not verified:
        raise FileNotFoundError(
            f"Attached {MODEL_SOURCE} was not found or failed identity checks under {root}"
        )
    return sorted(verified, key=lambda path: (path != preferred, len(str(path)), str(path)))[0]


MODEL_PATH: Path | None = None
if BOOTSTRAP_ERROR is None:
    try:
        MODEL_PATH = discover_gemma_3_4b(INPUT_DIR)
        model_config_path = MODEL_PATH / "config.json"
        MODEL_INFO = {
            "model_source": MODEL_SOURCE,
            "resolved_local_path": str(MODEL_PATH),
            "config_sha256": sha256_file(model_config_path),
            "device": "cpu",
            "torch_dtype": "auto",
            "local_files_only": True,
            "generation_caps": dict(STAGE_CAPS),
        }
        RUN_STATE["status"] = "model_discovered"
        print(f"Discovered required model: {MODEL_PATH}")
        print(f"Model config SHA-256: {MODEL_INFO['config_sha256']}")
    except Exception as exc:
        BOOTSTRAP_ERROR = error_record(exc)
        RUN_STATE["status"] = "model_discovery_failed"
        RUN_STATE["bootstrap_error"] = BOOTSTRAP_ERROR
        print(f"MODEL DISCOVERY FAILED: {BOOTSTRAP_ERROR['type']}: {BOOTSTRAP_ERROR['message']}")

# %% [markdown]
# ## 3. Real capped runner with per-stage receipts
#
# The wrapper subclasses the canonical `TransformersGemmaRunner`; it changes no
# canonical return value and supplies no fallback. It only caps the generation
# requests and records stage, prompt hash, normalized JSON hash/text, latency,
# and error. The canonical runner first attempts a deterministic assistant JSON
# prefix with `continue_final_message=True`, falling back to an ordinary
# generation prompt if the tokenizer rejects continuation. The wrapper records
# the requested prefix but cannot observe which internal branch was used. The
# returned normalized JSON can therefore contain prefix text supplied by code,
# not solely tokens generated by Gemma. Raw decoded chatter outside the isolated
# balanced object is not retained.
# Model loading is separately timed and receipted.

# %%
CappedLoggingTransformersGemmaRunner = None
if BOOTSTRAP_ERROR is None:

    class CappedLoggingTransformersGemmaRunner(TransformersGemmaRunner):
        def __init__(self, local_model_path: Path, official_model_id: str):
            super().__init__(
                str(local_model_path),
                device_map={"": "cpu"},
                torch_dtype="auto",
                local_files_only=True,
            )
            self._official_model_id = official_model_id
            self._case_id = "bootstrap"
            self.events: list[dict[str, Any]] = []
            self.load_event: dict[str, Any] | None = None

        @property
        def model_id(self) -> str:
            return self._official_model_id

        def begin_case(self, case_id: str) -> None:
            self._case_id = case_id

        def ensure_available(self) -> None:
            if self._tokenizer is not None and self._model is not None:
                return
            started = time.perf_counter()
            event: dict[str, Any] = {
                "stage": "model_load",
                "started_utc": utc_now(),
                "model_source": self.model_id,
                "resolved_local_path": self._model_id,
            }
            try:
                super().ensure_available()
                event["status"] = "passed"
                event["loaded_model_class"] = type(self._model).__name__
                event["loaded_tokenizer_class"] = type(self._tokenizer).__name__
            except Exception as exc:
                event["status"] = "failed"
                event["error"] = error_record(exc, include_traceback=False)
                raise
            finally:
                event["latency_seconds"] = round(time.perf_counter() - started, 6)
                event["finished_utc"] = utc_now()
                self.load_event = event

        def generate_json(self, request: GenerationRequest) -> str:
            effective_cap = min(request.max_new_tokens, STAGE_CAPS[request.stage])
            effective_request = replace(request, max_new_tokens=effective_cap)
            event: dict[str, Any] = {
                "case_id": self._case_id,
                "stage": request.stage,
                "started_utc": utc_now(),
                "requested_max_new_tokens": request.max_new_tokens,
                "effective_max_new_tokens": effective_cap,
                "temperature": request.temperature,
                "prompt_sha256": sha256_text(request.prompt),
                "canonical_assistant_prefill_text": _json_assistant_prefix(request.stage),
                "assistant_prefill_branch_observed_by_wrapper": None,
                "assistant_prefill_note": (
                    "Canonical runner attempts this deterministic prefix and may fall back. "
                    "Normalized JSON may combine code-supplied prefix text with generated tokens."
                ),
            }
            started = time.perf_counter()
            try:
                output = super().generate_json(effective_request)
                event.update(
                    {
                        "status": "passed",
                        "normalized_json_chars": len(output),
                        "normalized_json_sha256": sha256_text(output),
                        "normalized_json_text": output,
                    }
                )
                return output
            except Exception as exc:
                event["status"] = "failed"
                event["error"] = error_record(exc, include_traceback=False)
                raise
            finally:
                event["latency_seconds"] = round(time.perf_counter() - started, 6)
                event["finished_utc"] = utc_now()
                self.events.append(event)

# %% [markdown]
# ## 4. Frozen-gold comparison helpers
#
# The expected extraction and ledger are used **only after** real pipeline
# inference. They never enter either Gemma prompt. Structural stage success and
# selected semantic gold checks remain separate: schema-valid output is not
# automatically called correct. Action checks cover nonempty cards, requested
# script, ambiguity-question citation, and partial-label heuristics; they are not
# a complete safety, usefulness, or prose-quality evaluation.

# %%
def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def normalized_label(value: Any) -> Any:
    if isinstance(value, str):
        return " ".join(value.split()).casefold()
    return value


def semantic_counter(records: list[dict[str, Any]], kind: str) -> Counter:
    if kind == "transactions":
        rows = [
            (
                record["kind"],
                record["channel"],
                record["amount_inr"],
                record["source_span"]["text"],
            )
            for record in records
        ]
    elif kind == "stock":
        rows = [
            (
                normalized_label(record["item"]),
                record["quantity"],
                normalized_label(record["unit"]),
                record["state"],
                record["source_span"]["text"],
            )
            for record in records
        ]
    elif kind == "credit_entries":
        rows = [
            (
                normalized_label(record["party_alias"]),
                record["direction"],
                record["amount_inr"],
                record["source_span"]["text"],
            )
            for record in records
        ]
    elif kind == "ambiguities":
        rows = [
            (record["field"], record["source_span"]["text"])
            for record in records
        ]
    elif kind == "ignored_instructions":
        rows = [record["source_span"]["text"] for record in records]
    else:
        raise ValueError(f"Unsupported semantic record kind: {kind}")
    return Counter(rows)


def jsonable_counter(value: Counter) -> list[dict[str, Any]]:
    return [
        {"record": list(record) if isinstance(record, tuple) else record, "count": count}
        for record, count in sorted(value.items(), key=lambda item: repr(item[0]))
    ]


def card_texts(cards: list[dict[str, Any]]) -> list[str]:
    return [
        value
        for card in cards
        for value in (card["title"], card["body"])
    ]


def requested_language_heuristic(
    cards: list[dict[str, Any]],
    requested_language: str,
) -> bool:
    texts = card_texts(cards)
    if not texts:
        return False
    patterns = {
        "English": r"[A-Za-z]",
        "বাংলা": r"[\u0980-\u09ff]",
        "हिन्दी": r"[\u0900-\u097f]",
    }
    pattern = patterns[requested_language]
    return any(re.search(pattern, value) is not None for value in texts)


def looks_like_question(text: str, requested_language: str) -> bool:
    if "?" in text or "？" in text:
        return True
    markers = {
        "English": ("who", "what", "which", "how much", "clarify", "please provide"),
        "বাংলা": ("কি", "কী", "কত", "কার", "কোন", "জানান", "বলুন"),
        "हिन्दी": ("क्या", "कितना", "किस", "कौन", "बताएं", "स्पष्ट"),
    }
    normalized = text.casefold()
    return any(marker.casefold() in normalized for marker in markers[requested_language])


def has_partial_label(cards: list[dict[str, Any]], requested_language: str) -> bool:
    markers = {
        "English": ("partial", "incomplete", "known subtotal"),
        "বাংলা": ("আংশিক", "অসম্পূর্ণ", "জানা উপমোট"),
        "हिन्दी": ("आंशिक", "अपूर्ण", "ज्ञात उप-योग"),
    }
    prose = "\n".join(card_texts(cards)).casefold()
    return any(marker.casefold() in prose for marker in markers[requested_language])


def evaluate_against_gold(
    actual: dict[str, Any],
    case: dict[str, Any],
    fixture_data: dict[str, Any],
) -> list[dict[str, Any]]:
    expected_extraction = case["expected_extraction"]
    expected_ledger = deep_merge(
        fixture_data["expected_ledger_defaults"],
        case["expected_ledger_overrides"],
    )
    actual_extraction = actual["extraction"]
    actual_ledger = actual["ledger"]
    checks: list[dict[str, Any]] = []

    def add(name: str, expected: Any, observed: Any) -> None:
        checks.append(
            {
                "name": name,
                "passed": observed == expected,
                "expected": expected,
                "actual": observed,
            }
        )

    add("schema_version", expected_extraction["schema_version"], actual_extraction["schema_version"])
    add("business_date", expected_extraction["business_date"], actual_extraction["business_date"])
    add("language_mode", expected_extraction["language_mode"], actual_extraction["language_mode"])
    for record_kind in (
        "transactions",
        "stock",
        "credit_entries",
        "ambiguities",
        "ignored_instructions",
    ):
        expected_counter = semantic_counter(expected_extraction[record_kind], record_kind)
        actual_counter = semantic_counter(actual_extraction[record_kind], record_kind)
        add(
            f"{record_kind}_semantic_multiset",
            jsonable_counter(expected_counter),
            jsonable_counter(actual_counter),
        )

    for key, expected_value in expected_ledger.items():
        if key.endswith("_inr"):
            add(f"ledger.{key}", expected_value, actual_ledger.get(key))
    add(
        "ledger.low_stock_items",
        sorted(normalized_label(item) for item in expected_ledger["low_stock_items"]),
        sorted(normalized_label(item) for item in actual_ledger["low_stock_items"]),
    )
    add(
        "ledger.unknown_count",
        len(expected_ledger["unknowns"]),
        len(actual_ledger["unknowns"]),
    )
    add(
        "ledger.arithmetic_checks",
        expected_ledger["arithmetic_checks"],
        actual_ledger["arithmetic_checks"],
    )
    cards = actual["actions"]["cards"]
    requested_language = case["preferred_output_language"]
    add("actions.nonempty", True, bool(cards))
    add(
        "actions.requested_language_script_present_heuristic",
        True,
        requested_language_heuristic(cards, requested_language),
    )
    expected_ambiguity_count = len(expected_extraction["ambiguities"])
    if expected_ambiguity_count:
        actual_ambiguity_ids = {
            record["id"] for record in actual_extraction["ambiguities"]
        }
        questioned_ids = {
            ambiguity_id
            for ambiguity_id in actual_ambiguity_ids
            if any(
                ambiguity_id in card["fact_ids"]
                and looks_like_question(
                    f"{card['title']}\n{card['body']}",
                    requested_language,
                )
                for card in cards
            )
        }
        add(
            "actions.questioned_ambiguity_count_heuristic",
            expected_ambiguity_count,
            len(questioned_ids),
        )
    if expected_ledger["unknowns"]:
        add(
            "actions.partial_label_heuristic",
            True,
            has_partial_label(cards, requested_language),
        )
    return checks


def derive_stage_statuses(
    events: list[dict[str, Any]],
    pipeline_passed: bool,
    pipeline_error: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    extraction_event = next((event for event in events if event["stage"] == "extraction"), None)
    action_event = next((event for event in events if event["stage"] == "action_cards"), None)

    def generation_status(event: dict[str, Any] | None) -> dict[str, Any]:
        if event is None:
            return {"status": "not_reached", "latency_seconds": None}
        result = {
            "status": event["status"],
            "latency_seconds": event["latency_seconds"],
        }
        if event.get("error"):
            result["error"] = event["error"]
        return result

    if action_event is not None:
        extraction_validation = {"status": "passed", "latency_seconds": None}
    elif extraction_event is not None and extraction_event["status"] == "passed":
        extraction_validation = {
            "status": "failed",
            "latency_seconds": None,
            "error": pipeline_error,
            "note": "Combined canonical extraction validation and ledger stage; no internal timer hook.",
        }
    else:
        extraction_validation = {"status": "not_reached", "latency_seconds": None}

    if pipeline_passed:
        action_validation = {"status": "passed", "latency_seconds": None}
    elif action_event is not None and action_event["status"] == "passed":
        action_validation = {
            "status": "failed",
            "latency_seconds": None,
            "error": pipeline_error,
            "note": "Combined canonical action validation and receipt stage; no internal timer hook.",
        }
    else:
        action_validation = {"status": "not_reached", "latency_seconds": None}

    return {
        "extraction_generation": generation_status(extraction_event),
        "extraction_validation_and_ledger": extraction_validation,
        "action_generation": generation_status(action_event),
        "action_validation_and_receipt": action_validation,
    }

# %% [markdown]
# ## 5. Two representative real-pipeline cases
#
# - `HS-001`: ordinary English sales, expense, and stock facts. A local 4B
#   probe completed the full canonical pipeline; Kaggle remains pending.
# - `HS-003`: Banglish cash/UPI/credit and stock/reorder language. A captured
#   local 4B extraction produced the correct financial ledger while retaining
#   imperfect stock labels; Kaggle remains pending.
#
# Each case calls `HisabSaathiPipeline.run(DailyNote(...))`. A failed model load,
# generation, strict parse, grounding check, ledger stage, action guard, or
# receipt is recorded as a failure. The next case may still run so the output
# packet remains diagnostic; no fallback result is substituted.

# %%
runner = None
if BOOTSTRAP_ERROR is None:
    try:
        assert MODEL_PATH is not None
        assert CappedLoggingTransformersGemmaRunner is not None
        runner = CappedLoggingTransformersGemmaRunner(MODEL_PATH, MODEL_SOURCE)
        runner.ensure_available()
        MODEL_INFO["load_event"] = runner.load_event
        RUN_STATE["status"] = "model_loaded"
        print(
            f"Loaded {runner.load_event.get('loaded_model_class')} on CPU in "
            f"{runner.load_event['latency_seconds']}s"
        )
    except Exception as exc:
        BOOTSTRAP_ERROR = error_record(exc)
        if runner is not None and runner.load_event is not None:
            MODEL_INFO["load_event"] = runner.load_event
        RUN_STATE["status"] = "model_load_failed"
        RUN_STATE["bootstrap_error"] = BOOTSTRAP_ERROR
        print(f"MODEL LOAD FAILED: {BOOTSTRAP_ERROR['type']}: {BOOTSTRAP_ERROR['message']}")

if BOOTSTRAP_ERROR is None:
    assert FIXTURE_DATA is not None
    assert runner is not None
    fixture_by_id = {case["id"]: case for case in FIXTURE_DATA["cases"]}
    pipeline = HisabSaathiPipeline(runner)
    RUN_STATE["status"] = "running_cases"

    for case_id in SELECTED_CASE_IDS:
        case = fixture_by_id[case_id]
        runner.begin_case(case_id)
        first_event = len(runner.events)
        case_started = time.perf_counter()
        pipeline_result = None
        pipeline_error = None
        print(f"\n--- {case_id}: {case['title']} ---")
        try:
            note = DailyNote(
                text=case["note"],
                note_id=case_id,
                language_hints=(case["input_language_mode"],),
                output_language=case["preferred_output_language"],
            )
            pipeline_result = pipeline.run(note)
            pipeline_passed = True
        except Exception as exc:
            pipeline_passed = False
            pipeline_error = error_record(exc)

        case_events = copy.deepcopy(runner.events[first_event:])
        GENERATION_EVENTS.extend(case_events)
        stage_statuses = derive_stage_statuses(
            case_events,
            pipeline_passed,
            pipeline_error,
        )
        result_record: dict[str, Any] = {
            "id": case_id,
            "title": case["title"],
            "category": case["category"],
            "note": case["note"],
            "requested_output_language": case["preferred_output_language"],
            "pipeline_status": "passed" if pipeline_passed else "failed",
            "total_latency_seconds": round(time.perf_counter() - case_started, 6),
            "stages": stage_statuses,
            "generation_events": case_events,
        }
        if pipeline_passed:
            try:
                actual = pipeline_result.to_dict()
                result_record["pipeline_result"] = actual
            except Exception as exc:
                result_record.update(
                    {
                        "result_serialization_error": error_record(exc),
                        "gold_checks": [],
                        "gold_checks_passed": 0,
                        "gold_checks_total": 0,
                        "selected_gold_checks_all_passed": None,
                    }
                )
                print(
                    f"pipeline=passed result_serialization=failed "
                    f"{type(exc).__name__}: {exc}"
                )
            else:
                try:
                    gold_checks = evaluate_against_gold(actual, case, FIXTURE_DATA)
                    result_record.update(
                        {
                            "gold_checks": gold_checks,
                            "gold_checks_passed": sum(check["passed"] for check in gold_checks),
                            "gold_checks_total": len(gold_checks),
                            "selected_gold_checks_all_passed": all(
                                check["passed"] for check in gold_checks
                            ),
                        }
                    )
                    print(
                        f"pipeline=passed selected_gold_checks="
                        f"{result_record['gold_checks_passed']}/"
                        f"{result_record['gold_checks_total']} "
                        f"run_id={pipeline_result.receipt.run_id}"
                    )
                except Exception as exc:
                    result_record.update(
                        {
                            "gold_evaluation_error": error_record(exc),
                            "gold_checks": [],
                            "gold_checks_passed": 0,
                            "gold_checks_total": 0,
                            "selected_gold_checks_all_passed": None,
                        }
                    )
                    print(
                        f"pipeline=passed gold=evaluation_failed "
                        f"{type(exc).__name__}: {exc}"
                    )
        else:
            result_record["pipeline_error"] = pipeline_error
            result_record["gold_checks"] = []
            result_record["gold_checks_passed"] = 0
            result_record["gold_checks_total"] = 0
            result_record["selected_gold_checks_all_passed"] = None
            print(
                f"pipeline=failed {pipeline_error['type']}: "
                f"{pipeline_error['message']}"
            )
        CASE_RESULTS.append(result_record)

    all_pipeline_passed = all(
        case["pipeline_status"] == "passed" for case in CASE_RESULTS
    )
    all_selected_gold_checks_passed = all(
        case.get("selected_gold_checks_all_passed") is True
        for case in CASE_RESULTS
    )
    if all_pipeline_passed and all_selected_gold_checks_passed:
        RUN_STATE["status"] = "completed_all_pipeline_and_selected_gold_checks_passed"
    elif all_pipeline_passed:
        RUN_STATE["status"] = "completed_pipeline_passed_without_all_selected_gold_checks"
    else:
        RUN_STATE["status"] = "completed_with_case_failures"
else:
    for case_id in SELECTED_CASE_IDS:
        CASE_RESULTS.append(
            {
                "id": case_id,
                "pipeline_status": "not_reached",
                "total_latency_seconds": None,
                "stages": {
                    name: {"status": "not_reached", "latency_seconds": None}
                    for name in (
                        "extraction_generation",
                        "extraction_validation_and_ledger",
                        "action_generation",
                        "action_validation_and_receipt",
                    )
                },
                "pipeline_error": BOOTSTRAP_ERROR,
                "gold_checks": [],
                "gold_checks_passed": 0,
                "gold_checks_total": 0,
                "selected_gold_checks_all_passed": None,
            }
        )

# %% [markdown]
# ## 6. Always write machine receipts, metrics, and judge-visible HTML
#
# Artifact creation is independent of case success. A model/bootstrap failure
# produces red failure records rather than a green mock demo. Stage rates always
# include numerators and denominators; inferred combined stages are labeled, and
# only model generation/end-to-end durations claim measured latency.

# %%
def stage_summary(case_results: list[dict[str, Any]]) -> dict[str, Any]:
    names = (
        "extraction_generation",
        "extraction_validation_and_ledger",
        "action_generation",
        "action_validation_and_receipt",
    )
    output: dict[str, Any] = {}
    for name in names:
        statuses = [case["stages"][name]["status"] for case in case_results]
        latencies = [
            case["stages"][name]["latency_seconds"]
            for case in case_results
            if case["stages"][name]["latency_seconds"] is not None
        ]
        passed = statuses.count("passed")
        failed = statuses.count("failed")
        attempted = passed + failed
        output[name] = {
            "planned": len(case_results),
            "attempted": attempted,
            "passed": passed,
            "failed": failed,
            "not_reached": statuses.count("not_reached"),
            "pass_rate_over_attempted": passed / attempted if attempted else None,
            "measured_latencies_seconds": latencies,
            "mean_measured_latency_seconds": (
                sum(latencies) / len(latencies) if latencies else None
            ),
        }
    return output


def build_metrics() -> dict[str, Any]:
    pipeline_passed = sum(case["pipeline_status"] == "passed" for case in CASE_RESULTS)
    pipeline_attempted = sum(case["pipeline_status"] in {"passed", "failed"} for case in CASE_RESULTS)
    gold_total = sum(case["gold_checks_total"] for case in CASE_RESULTS)
    gold_passed = sum(case["gold_checks_passed"] for case in CASE_RESULTS)
    return {
        "metrics_version": "2.0",
        "notebook_version": NOTEBOOK_VERSION,
        "status": RUN_STATE["status"],
        "model_source": MODEL_SOURCE,
        "source_dataset": SOURCE_DATASET,
        "selected_case_ids": list(SELECTED_CASE_IDS),
        "cases": {
            "planned": len(SELECTED_CASE_IDS),
            "attempted": pipeline_attempted,
            "pipeline_passed": pipeline_passed,
            "pipeline_failed": sum(case["pipeline_status"] == "failed" for case in CASE_RESULTS),
            "not_reached": sum(case["pipeline_status"] == "not_reached" for case in CASE_RESULTS),
            "pipeline_pass_rate_over_attempted": (
                pipeline_passed / pipeline_attempted if pipeline_attempted else None
            ),
        },
        "stages": stage_summary(CASE_RESULTS),
        "selected_gold_checks": {
            "pipeline_successful_cases": sum(
                case["pipeline_status"] == "passed" for case in CASE_RESULTS
            ),
            "evaluable_cases": sum(
                case.get("selected_gold_checks_all_passed") is not None
                for case in CASE_RESULTS
            ),
            "cases_all_selected_checks_passed": sum(
                case.get("selected_gold_checks_all_passed") is True
                for case in CASE_RESULTS
            ),
            "checks_passed": gold_passed,
            "checks_total": gold_total,
            "check_rate_over_evaluable_checks": gold_passed / gold_total if gold_total else None,
        },
        "case_total_latencies_seconds": [
            {"id": case["id"], "seconds": case["total_latency_seconds"]}
            for case in CASE_RESULTS
        ],
        "model_load": MODEL_INFO.get("load_event"),
        "interpretation": (
            "Stage pass means the named generation or combined canonical validation stage "
            "completed without raising. The selected gold checks are separate semantic "
            "comparisons, include explicitly named action heuristics, and do not constitute "
            "full-record exact match or complete prose-safety review. No field is populated "
            "by a fallback."
        ),
    }


def render_value(value: Any) -> str:
    return html.escape(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def display_seconds(value: float | None) -> str:
    return "not measured" if value is None else f"{value}s"


def render_demo(metrics: dict[str, Any]) -> str:
    status_class = (
        "ok"
        if RUN_STATE["status"]
        == "completed_all_pipeline_and_selected_gold_checks_passed"
        else "warn"
    )
    cases_html: list[str] = []
    for case in CASE_RESULTS:
        stage_rows = "".join(
            "<tr>"
            f"<td>{html.escape(name)}</td>"
            f"<td>{html.escape(stage['status'])}</td>"
            f"<td>{html.escape(display_seconds(stage['latency_seconds']))}</td>"
            "</tr>"
            for name, stage in case["stages"].items()
        )
        if case.get("result_serialization_error") is not None:
            gold_label = "not evaluable (result serialization failed)"
        elif case.get("gold_evaluation_error") is not None:
            gold_label = "evaluation failed"
        elif case["pipeline_status"] != "passed":
            gold_label = "not evaluable"
        else:
            gold_label = (
                f"{case['gold_checks_passed']}/{case['gold_checks_total']} "
                "selected checks"
            )
        note_html = html.escape(case.get("note", "Source/model bootstrap did not reach this case."))
        result_details = ""
        if case.get("pipeline_result") is not None:
            result_details = (
                "<details><summary>Validated extraction, deterministic ledger, cards, and receipt</summary>"
                f"<pre>{render_value(case['pipeline_result'])}</pre></details>"
                "<details><summary>Selected gold checks</summary>"
                f"<pre>{render_value(case['gold_checks'])}</pre></details>"
            )
            if case.get("gold_evaluation_error") is not None:
                result_details += (
                    "<details open><summary>Gold evaluation failure</summary>"
                    f"<pre>{render_value(case['gold_evaluation_error'])}</pre></details>"
                )
        elif case.get("pipeline_error"):
            result_details = (
                "<details open><summary>Failure</summary>"
                f"<pre>{render_value(case['pipeline_error'])}</pre></details>"
            )
        elif case.get("result_serialization_error"):
            result_details = (
                "<details open><summary>Result serialization failure</summary>"
                f"<pre>{render_value(case['result_serialization_error'])}</pre></details>"
            )
        cases_html.append(
            f"""
            <section class="case {html.escape(case['pipeline_status'])}">
              <h2>{html.escape(case['id'])}: {html.escape(case.get('title', 'not reached'))}</h2>
              <p class="note">{note_html}</p>
              <p><strong>Pipeline:</strong> {html.escape(case['pipeline_status'])} ·
                 <strong>Gold:</strong> {html.escape(gold_label)} ·
                 <strong>Total measured case time:</strong> {html.escape(display_seconds(case['total_latency_seconds']))}</p>
              <table><thead><tr><th>Stage</th><th>Status</th><th>Measured generation latency</th></tr></thead>
              <tbody>{stage_rows}</tbody></table>
              {result_details}
            </section>
            """
        )
    bootstrap_html = ""
    if BOOTSTRAP_ERROR is not None:
        bootstrap_html = (
            "<section class='case failed'><h2>Bootstrap failure</h2>"
            f"<pre>{render_value(BOOTSTRAP_ERROR)}</pre></section>"
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HisabSaathi canonical Gemma run</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1120px;margin:auto;padding:28px;background:#fff8ed;color:#252018}}
h1{{margin-bottom:.2rem}} .tag{{color:#765b20}} .status{{padding:10px;border-radius:10px}}
.status.ok{{background:#dff4e8}} .status.warn{{background:#fff0cc}}
.case{{background:white;border:1px solid #ead8b6;border-radius:18px;padding:22px;margin:24px 0;box-shadow:0 4px 16px #75551a14}}
.case.failed,.case.not_reached{{border-color:#b85c45}} .note{{font-size:1.05rem;background:#fff4d9;padding:12px;border-radius:10px}}
table{{border-collapse:collapse;width:100%}} th,td{{border-bottom:1px solid #eee;padding:7px;text-align:left;vertical-align:top}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f7f2e8;padding:12px;border-radius:8px;max-height:520px;overflow:auto}}
</style></head><body>
<p class="tag">Gemma for Bharat · Productivity and Daily Life · canonical v2</p>
<h1>HisabSaathi</h1>
<p class="status {status_class}"><strong>{html.escape(RUN_STATE['status'])}</strong> ·
real {html.escape(MODEL_SOURCE)} · CPU · internet disabled · no fallback</p>
<p>Canonical package: <code>{html.escape(SOURCE_INFO.get('imported_package_path', 'not loaded'))}</code><br>
Frozen fixture SHA-256: <code>{html.escape(SOURCE_INFO.get('fixtures_sha256', 'unavailable'))}</code></p>
{bootstrap_html}
{''.join(cases_html)}
<details><summary>Aggregate stage-specific metrics</summary><pre>{render_value(metrics)}</pre></details>
<footer><p>Machine artifacts: hisabsaathi_case_results.json, hisabsaathi_generation_events.json,
hisabsaathi_metrics.json, and hisabsaathi_run_receipt.json.</p></footer>
</body></html>"""


WORKING_DIR.mkdir(parents=True, exist_ok=True)
RUN_FINISHED_UTC = utc_now()
RUN_STATE["finished_utc"] = RUN_FINISHED_UTC
RUN_STATE["total_wall_seconds"] = round(time.perf_counter() - RUN_STARTED_MONOTONIC, 6)
METRICS = build_metrics()

case_results_path = WORKING_DIR / "hisabsaathi_case_results.json"
events_path = WORKING_DIR / "hisabsaathi_generation_events.json"
metrics_path = WORKING_DIR / "hisabsaathi_metrics.json"
demo_path = WORKING_DIR / "hisabsaathi_demo.html"
receipt_path = WORKING_DIR / "hisabsaathi_run_receipt.json"

atomic_json(case_results_path, CASE_RESULTS)
atomic_json(events_path, GENERATION_EVENTS)
atomic_json(metrics_path, METRICS)
demo_path.write_text(render_demo(METRICS), encoding="utf-8")

successful_run_ids = [
    case["pipeline_result"]["receipt"]["run_id"]
    for case in CASE_RESULTS
    if case.get("pipeline_result") is not None
]
RUN_RECEIPT = {
    "receipt_version": "hisabsaathi-kaggle-run-v2",
    "notebook_version": NOTEBOOK_VERSION,
    "kernel_ref": KERNEL_REF,
    "started_utc": RUN_STARTED_UTC,
    "finished_utc": RUN_FINISHED_UTC,
    "total_wall_seconds": RUN_STATE["total_wall_seconds"],
    "status": RUN_STATE["status"],
    "all_selected_cases_pipeline_passed": all(
        case["pipeline_status"] == "passed" for case in CASE_RESULTS
    ),
    "all_selected_cases_pass_selected_gold_checks": all(
        case.get("selected_gold_checks_all_passed") is True
        for case in CASE_RESULTS
    ),
    "selected_case_ids": list(SELECTED_CASE_IDS),
    "successful_content_run_ids": successful_run_ids,
    "source": SOURCE_INFO,
    "model": MODEL_INFO,
    "runtime": {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": getattr(globals().get("torch"), "__version__", None),
        "transformers": getattr(globals().get("transformers"), "__version__", None),
        "cpu_threads": max(1, min(4, os.cpu_count() or 1)),
        "internet_enabled_by_kernel_metadata": False,
    },
    "bootstrap_error": BOOTSTRAP_ERROR,
    "artifact_sha256": {
        case_results_path.name: sha256_file(case_results_path),
        events_path.name: sha256_file(events_path),
        metrics_path.name: sha256_file(metrics_path),
        demo_path.name: sha256_file(demo_path),
    },
}
atomic_json(receipt_path, RUN_RECEIPT)

print("\nCanonical v2 artifact packet written regardless of pass/fail:")
for path in (case_results_path, events_path, metrics_path, demo_path, receipt_path):
    print(f"- {path} ({path.stat().st_size} bytes, sha256={sha256_file(path)})")
print(json.dumps(METRICS, ensure_ascii=False, indent=2, sort_keys=True))

# %% [markdown]
# ## Result interpretation
#
# A pipeline-passed case means the real attached Gemma completed both generations, the
# canonical strict validators and deterministic ledger accepted the outputs,
# and a content-addressed receipt was created. It does **not** mean every frozen
# selected semantic gold check passed; those counts are reported separately and
# are not a full-record exact-match, field-impact, or complete action-safety
# claim.
#
# A red case or bootstrap section is still a valid diagnostic artifact. No
# fixture-derived output or alternate model replaces a failure. Inspect the
# stage table and JSON packet before making any result claim.
