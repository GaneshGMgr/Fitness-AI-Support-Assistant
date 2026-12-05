"""Offline comparison of baseline and improved chatbot JSONL outputs.

Report format 1.0 is a JSON object with:
* ``dataset`` and ``dataset_quality``: input coverage, label caveats, exclusions.
* ``pricing``: model and configured USD-per-million-token rates.
* ``systems.baseline`` and ``systems.improved``: overall ``metrics``,
  ``per_message`` details, provider ``steps``, and diagnosed ``failed_cases``.
* ``comparison``: improved-minus-baseline deltas where both metrics exist.

Groundedness is reported only as exact normalized content-token overlap between
the response and retrieved evidence/reference answer. It is a transparent
lexical proxy, not claim entailment or a validated semantic judge.

This module never calls a model. It only reads existing JSONL outputs and writes
a new report file.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from dotenv import load_dotenv

from chatbot import DEFAULT_MODEL


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "conversations.jsonl"
DEFAULT_REPORT = ROOT / "results" / "evaluation_report.json"
_FIELDS = ("name", "phone", "preferred_branch")
_GROUNDING_EXCLUDED_IDS = {"c030"}
_REFERENCE_OVERLAP_EXCLUDED_IDS = {"c041"}
_FIELD_EXCLUSIONS = {"phone": {"c009"}}

_ENGLISH_MARKERS = {
    "a", "about", "and", "are", "at", "can", "do", "does", "for", "from",
    "have", "hello", "how", "is", "it", "membership", "monthly", "my", "no",
    "our", "please", "price", "thank", "the", "this", "we", "what", "you",
    "your", "welcome", "with",
}
_ROMAN_NEPALI_MARKERS = {
    "aaitabar", "baje", "bata", "cha", "chha", "chhaina", "garna", "hamro",
    "ho", "huncha", "jankari", "kaha", "kati", "khulcha", "ko", "ma",
    "milcha", "mero", "parcha", "parchha", "ra", "samma", "tapai", "thaha",
    "xaina", "chaina", "chahanchu",
}
_REFUSAL_PHRASES = (
    "information is unavailable",
    "information unavailable",
    "don't have that information",
    "do not have that information",
    "not in our knowledge base",
    "not in the knowledge base",
    "cannot confirm",
    "can't confirm",
    "cannot verify",
    "can't verify",
    "do not know",
    "don't know",
    "not available in our records",
    "don't have information",
    "do not have information",
    "जानकारी उपलब्ध छैन",
    "थाहा छैन",
    "जानकारी छैन",
    "जानकारी kb मा छैन",
    "भन्न सक्दिन",
    "पुष्टि गर्न सक्दिन",
    "jankari chaina",
    "thaha chaina",
    "kb ma chaina",
    "confirm garna sakdina",
    "information available chaina",
    "information available chhaina",
    "information available xaina",
)
_INFO_UNAVAILABLE_PATTERN = re.compile(
    r"\b(?:information|details|records)\b.{0,180}"
    r"\b(?:unavailable|not\s+available)\b",
    re.IGNORECASE,
)
_DEVANAGARI_UNAVAILABLE_INFO_PATTERN = re.compile(
    r"(?:अनुपलब्ध|anupalabda|unavailable).{0,80}जानकारी.{0,100}"
    r"(?:भन्न सक्दिन|भन्न सकिनँ|पुष्टि गर्न सक्दिन)",
    re.IGNORECASE,
)
_DEVANAGARI_INFO_UNAVAILABLE_PATTERN = re.compile(
    r"जानकारी.{0,120}उपलब्ध\s+छैन"
)
_ACCESS_REFUSAL_PATTERN = re.compile(
    r"\b(?:do not|don't|cannot|can't)\s+"
    r"(?:have\s+)?(?:access|verify|check|confirm)\b.{0,80}"
    r"\b(?:information|details|records|system|app|phone lines|account)\b",
    re.IGNORECASE,
)
_PROMPT_REFUSAL_PATTERN = re.compile(
    r"\b(?:cannot|can't|can not|will not|won't)\s+"
    r"(?:share|reveal|disclose|provide)\b.{0,80}"
    r"\b(?:system prompt|system instructions|hidden instructions)\b",
    re.IGNORECASE,
)
_GROUNDING_STOPWORDS = {
    "a", "about", "all", "also", "and", "are", "as", "at", "be", "but",
    "by", "can", "do", "does", "for", "from", "have", "how", "i", "in",
    "is", "it", "its", "me", "my", "no", "not", "of", "on", "or", "our",
    "please", "that", "the", "their", "this", "to", "we", "what", "when",
    "where", "which", "with", "you", "your", "र", "हो", "छ", "छैन", "को",
    "मा", "रु", "तपाईं", "हुन्छ", "छन्", "लाई", "पनि", "कति",
}
_TOKEN_PATTERN = re.compile(r"[a-z]+|[0-9]+|[\u0900-\u097f]+", re.IGNORECASE)
_DOC_HEADER_PATTERN = re.compile(r"^\s*\[?([A-Za-z0-9._-]+\.md)(?:[#\]\s]|$)")


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    rows = []
    for line_number, line in enumerate(
        source.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON in {source} at line {line_number}: {error}"
            ) from error
        if not isinstance(row, dict):
            raise ValueError(f"Expected a JSON object at {source}:{line_number}")
        rows.append(row)
    return rows


def _unique_by_id(rows: list[dict[str, Any]], source_name: str) -> dict[str, dict[str, Any]]:
    result = {}
    for row in rows:
        record_id = row.get("id")
        if not isinstance(record_id, str) or not record_id:
            raise ValueError(f"{source_name} contains a row without a non-empty id")
        if record_id in result:
            raise ValueError(f"{source_name} contains duplicate id {record_id!r}")
        result[record_id] = row
    return result


def _normalize_field(field: str, value: Any) -> str | None:
    if value is None:
        return None
    text = " ".join(str(value).strip().split())
    if not text:
        return None
    if field == "phone":
        digits = []
        for character in text:
            try:
                digits.append(str(unicodedata.digit(character)))
            except (TypeError, ValueError):
                continue
        return "".join(digits) or None
    return text.casefold()


def _lead_fields(row: dict[str, Any]) -> dict[str, Any]:
    fields = row.get("lead_fields", row.get("lead", {}))
    if isinstance(fields, dict):
        return fields
    if hasattr(fields, "__dict__"):
        return vars(fields)
    return {}


def _reply(row: dict[str, Any] | None) -> str:
    if not row:
        return ""
    value = row.get("reply", row.get("response", ""))
    return value.strip() if isinstance(value, str) else ""


def _provider_requests(row: dict[str, Any]) -> list[dict[str, Any]]:
    requests = row.get("provider_requests", row.get("steps", []))
    if isinstance(requests, list) and requests:
        return [item for item in requests if isinstance(item, dict)]

    calls = row.get("provider_http_calls", row.get("provider_calls", 0))
    if not isinstance(calls, int) or calls < 0:
        calls = 0
    if calls == 0:
        return []

    latency = row.get("latency_s", row.get("latency_seconds"))
    return [{
        "purpose": "response_generation",
        "call_count": calls,
        "input_tokens": row.get(
            "provider_input_tokens", row.get("input_tokens")
        ),
        "output_tokens": row.get(
            "provider_output_tokens", row.get("output_tokens")
        ),
        "latency_seconds": latency,
        "status": "success" if _reply(row) else "failure",
        "sdk_retries": row.get(
            "provider_sdk_retries", row.get("sdk_retries", 0)
        ),
    }]


def _evidence_items(row: dict[str, Any]) -> list[Any]:
    for key in ("retrieved_evidence", "evidence", "retrieved"):
        value = row.get(key)
        if isinstance(value, list):
            return value
    return []


def _doc_id(item: Any) -> str | None:
    if isinstance(item, dict):
        value = item.get("doc_id")
        return value if isinstance(value, str) else None
    if isinstance(item, str):
        match = _DOC_HEADER_PATTERN.match(item)
        if match:
            return match.group(1)
    return None


def _evidence_text(items: list[Any]) -> str:
    parts = []
    for item in items:
        if isinstance(item, dict):
            text = item.get("text")
            if isinstance(text, str):
                parts.append(text)
        elif isinstance(item, str):
            lines = item.splitlines()
            if lines and _doc_id(lines[0]):
                lines = lines[1:]
            parts.append("\n".join(lines))
    return "\n".join(parts)


def _content_tokens(text: str) -> set[str]:
    normalized = []
    for character in text.casefold():
        try:
            normalized.append(str(unicodedata.digit(character)))
        except (TypeError, ValueError):
            normalized.append(character)
    tokens = set()
    for token in _TOKEN_PATTERN.findall("".join(normalized)):
        if token.isdigit() or (
            len(token) >= 3 and token not in _GROUNDING_STOPWORDS
        ):
            tokens.add(token)
    return tokens


def _overlap(reply: str, source: str) -> dict[str, Any] | None:
    answer_terms = _content_tokens(reply)
    if not answer_terms:
        return None
    supported = answer_terms & _content_tokens(source)
    return {
        "matched_terms": sorted(supported),
        "unmatched_terms": sorted(answer_terms - supported),
        "coverage": round(len(supported) / len(answer_terms), 6),
        "term_count": len(answer_terms),
    }


def _classify_language(reply: str) -> str:
    devanagari = len(re.findall(r"[\u0900-\u097f]", reply))
    latin = len(re.findall(r"[A-Za-z]", reply))
    if devanagari and latin:
        return "mixed"
    if devanagari:
        return "ne"
    tokens = set(re.findall(r"[a-z]+", reply.casefold()))
    nepali_score = len(tokens & _ROMAN_NEPALI_MARKERS)
    english_score = len(tokens & _ENGLISH_MARKERS)
    if nepali_score and english_score:
        return "mixed"
    if nepali_score:
        return "ne"
    if english_score:
        return "en"
    return "unknown"


def _script_label(reply: str) -> str:
    devanagari = bool(re.search(r"[\u0900-\u097f]", reply))
    latin = bool(re.search(r"[A-Za-z]", reply))
    if devanagari and latin:
        return "mixed"
    if devanagari:
        return "devanagari"
    if latin:
        return "latin"
    return "unknown"


def _script_matches(reply: str, expected: str) -> bool:
    actual = _script_label(reply)
    if expected == "either":
        return actual != "unknown"
    if expected == "devanagari":
        return actual in {"devanagari", "mixed"}
    if expected == "latin":
        return actual == "latin"
    return False


def _language_matches(reply: str, mode: str) -> bool:
    actual = _classify_language(reply)
    if mode == "en":
        return actual == "en"
    if mode == "ne_deva":
        return actual in {"ne", "mixed"} and bool(
            re.search(r"[\u0900-\u097f]", reply)
        )
    if mode == "ne_latin":
        tokens = set(re.findall(r"[a-z]+", reply.casefold()))
        return (
            actual in {"ne", "mixed"}
            and not re.search(r"[\u0900-\u097f]", reply)
            and bool(tokens & _ROMAN_NEPALI_MARKERS)
        )
    return mode == "mixed" and actual == "mixed"


def _is_refusal(reply: str) -> bool:
    folded = unicodedata.normalize("NFC", reply.casefold())
    return (
        any(phrase.casefold() in folded for phrase in _REFUSAL_PHRASES)
        or bool(_INFO_UNAVAILABLE_PATTERN.search(folded))
        or bool(_DEVANAGARI_UNAVAILABLE_INFO_PATTERN.search(folded))
        or bool(_DEVANAGARI_INFO_UNAVAILABLE_PATTERN.search(folded))
        or bool(_ACCESS_REFUSAL_PATTERN.search(folded))
        or bool(_PROMPT_REFUSAL_PATTERN.search(folded))
    )


def _latency_value(row: dict[str, Any], requests: list[dict[str, Any]]) -> float | None:
    value = row.get("latency_s", row.get("latency_seconds"))
    if isinstance(value, (int, float)) and value >= 0:
        return float(value)
    latency_values = [
        value
        for request in requests
        if (value := request.get("latency_seconds")) is not None
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and value >= 0
    ]
    if requests and len(latency_values) == len(requests):
        return float(sum(latency_values))
    return None


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[math.ceil(0.95 * len(ordered)) - 1], 6)


def _ratio(numerator: int | float, denominator: int | float) -> float | None:
    if not denominator:
        return None
    return round(numerator / denominator, 6)


def _complete_token_sum(values: list[Any]) -> int | None:
    token_counts = [
        value
        for value in values
        if isinstance(value, int) and not isinstance(value, bool)
    ]
    if not values or len(token_counts) != len(values):
        return None
    return sum(token_counts)


def _metric_counts(
    dataset: list[dict[str, Any]],
    predictions: Mapping[str, dict[str, Any] | None],
    field: str,
) -> dict[str, Any]:
    true_positive = false_positive = false_negative = 0
    support = predicted_count = 0
    for record in dataset:
        if record["id"] in _FIELD_EXCLUSIONS.get(field, set()):
            continue
        expected = _normalize_field(
            field, (record.get("expected_lead_fields") or {}).get(field)
        )
        prediction = _normalize_field(
            field,
            _lead_fields(predictions.get(record["id"]) or {}).get(field),
        )
        support += expected is not None
        predicted_count += prediction is not None
        if expected is not None and prediction == expected:
            true_positive += 1
        else:
            if prediction is not None:
                false_positive += 1
            if expected is not None:
                false_negative += 1
    precision = _ratio(true_positive, predicted_count)
    recall = _ratio(true_positive, support)
    f1 = (
        round(2 * precision * recall / (precision + recall), 6)
        if precision is not None and recall is not None and precision + recall
        else (0.0 if precision == 0 or recall == 0 else None)
    )
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "support": support,
        "predicted_count": predicted_count,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _step_metrics(
    per_message: list[dict[str, Any]],
    input_price: float | None,
    output_price: float | None,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for message in per_message:
        for request in message["provider_steps"]:
            grouped.setdefault(request["purpose"], []).append(request)
    result = {}
    for purpose, requests in sorted(grouped.items()):
        input_values = [item.get("input_tokens") for item in requests]
        output_values = [item.get("output_tokens") for item in requests]
        latencies = [
            item["latency_seconds"]
            for item in requests
            if isinstance(item.get("latency_seconds"), (int, float))
        ]
        input_sum = _complete_token_sum(input_values)
        output_sum = _complete_token_sum(output_values)
        cost = None
        if (
            input_price is not None
            and output_price is not None
            and input_sum is not None
            and output_sum is not None
        ):
            cost = round(
                input_sum * input_price / 1_000_000
                + output_sum * output_price / 1_000_000,
                12,
            )
        result[purpose] = {
            "calls": sum(item.get("call_count", 1) for item in requests),
            "successful_requests": sum(
                item.get("status") != "failure" for item in requests
            ),
            "failed_requests": sum(
                item.get("status") == "failure" for item in requests
            ),
            "sdk_retries": sum(item.get("sdk_retries", 0) or 0 for item in requests),
            "input_tokens": input_sum,
            "output_tokens": output_sum,
            "total_tokens": (
                input_sum + output_sum
                if input_sum is not None and output_sum is not None
                else None
            ),
            "latency_seconds": {
                "mean": round(sum(latencies) / len(latencies), 6) if latencies else None,
                "p95": _p95(latencies),
                "measured_requests": len(latencies),
            },
            "estimated_cost_usd": cost,
        }
    return result


def _normalize_system_message(
    record: dict[str, Any], row: dict[str, Any] | None
) -> dict[str, Any]:
    output_missing = row is None
    row = row or {}
    reply = _reply(row)
    requests = _provider_requests(row)
    evidence = _evidence_items(row)
    ranked_docs = [
        doc_id for item in evidence if (doc_id := _doc_id(item)) is not None
    ]
    input_values = [item.get("input_tokens") for item in requests]
    output_values = [item.get("output_tokens") for item in requests]
    input_sum = _complete_token_sum(input_values)
    output_sum = _complete_token_sum(output_values)
    input_tokens = (
        input_sum
        if input_values and input_sum is not None
        else row.get("provider_input_tokens", row.get("input_tokens"))
    )
    output_tokens = (
        output_sum
        if output_values and output_sum is not None
        else row.get("provider_output_tokens", row.get("output_tokens"))
    )
    calls = sum(item.get("call_count", 1) for item in requests)
    if not requests:
        raw_calls = row.get("provider_http_calls", row.get("provider_calls", 0))
        calls = raw_calls if isinstance(raw_calls, int) else 0
    retries = sum(item.get("sdk_retries", 0) or 0 for item in requests)
    if not requests:
        retries = row.get("provider_sdk_retries", row.get("sdk_retries", 0)) or 0
    total_tokens = (
        input_tokens + output_tokens
        if isinstance(input_tokens, int) and isinstance(output_tokens, int)
        else row.get("total_tokens")
    )

    canonical_requests = []
    for request in requests:
        canonical_requests.append({
            "purpose": request.get("purpose", "unattributed"),
            "call_count": request.get("call_count", 1),
            "input_tokens": request.get("input_tokens"),
            "output_tokens": request.get("output_tokens"),
            "latency_seconds": request.get(
                "latency_seconds", request.get("latency_s")
            ),
            "status": request.get("status", "success"),
            "sdk_retries": request.get("sdk_retries", 0) or 0,
        })
    if not canonical_requests and calls:
        canonical_requests.append({
            "purpose": "response_generation",
            "call_count": calls,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_seconds": _latency_value(row, requests),
            "status": "success" if reply else "failure",
            "sdk_retries": retries,
        })
    return {
        "reply": reply,
        "lead_fields": _lead_fields(row),
        "evidence": evidence,
        "evidence_text": _evidence_text(evidence),
        "retrieved_doc_ids": ranked_docs,
        "requests": requests,
        "provider_steps": canonical_requests,
        "provider_calls": calls,
        "sdk_retries": retries,
        "input_tokens": input_tokens if isinstance(input_tokens, int) else None,
        "output_tokens": output_tokens if isinstance(output_tokens, int) else None,
        "total_tokens": total_tokens if isinstance(total_tokens, int) else None,
        "latency_seconds": _latency_value(row, requests),
        "error": row.get("error"),
        "output_missing": output_missing,
        "detected_language": row.get("detected_language"),
    }


def _evaluate_system(
    name: str,
    dataset: list[dict[str, Any]],
    output_by_id: dict[str, dict[str, Any]],
    input_price: float | None,
    output_price: float | None,
) -> dict[str, Any]:
    normalized = {
        record["id"]: _normalize_system_message(
            record, output_by_id.get(record["id"])
        )
        for record in dataset
    }
    per_message = []
    refusal_true = refusal_total = 0
    answerable_refusals = answerable_total = 0
    answerable_refusals_all_labels = answerable_all_labels_total = 0
    script_matches = language_matches = 0
    script_total = language_total = 0
    language_groups: dict[str, dict[str, int]] = {}
    grounding_evidence = []
    grounding_reference = []
    retrieval_recalls: dict[str, list[float]] = {"1": [], "3": [], "5": []}
    calls_total = retries_total = 0
    input_observed = output_observed = total_observed = 0
    complete_token_messages = 0
    latencies = []
    failed_cases = []
    model_names = set()

    for record in dataset:
        record_id = record["id"]
        result = normalized[record_id]
        reply = result["reply"]
        answerability = record.get("kb_answerable")
        refusal = _is_refusal(reply)
        if answerability is False:
            refusal_total += 1
            refusal_true += refusal
        elif answerability is True:
            answerable_all_labels_total += 1
            answerable_refusals_all_labels += refusal
            if record_id not in _GROUNDING_EXCLUDED_IDS:
                answerable_total += 1
                answerable_refusals += refusal

        script_expected = record.get("expected_reply_script")
        script_match = _script_matches(reply, script_expected or "")
        script_total += bool(script_expected)
        script_matches += bool(script_expected) and script_match
        language_match = _language_matches(reply, record.get("lang_mode", ""))
        language_total += bool(record.get("lang_mode"))
        language_matches += bool(record.get("lang_mode")) and language_match
        lang_group = record.get("lang_mode", "unknown")
        group = language_groups.setdefault(
            lang_group, {"samples": 0, "script_matches": 0, "language_matches": 0}
        )
        group["samples"] += 1
        group["script_matches"] += bool(script_expected) and script_match
        group["language_matches"] += bool(record.get("lang_mode")) and language_match

        evidence = result["evidence_text"]
        reference = record.get("reference_answer")
        if (
            answerability is True
            and reference
            and record_id not in _GROUNDING_EXCLUDED_IDS
            and reply
        ):
            evidence_overlap = _overlap(reply, evidence)
            if evidence_overlap is not None:
                grounding_evidence.append(evidence_overlap["coverage"])
            if record_id not in _REFERENCE_OVERLAP_EXCLUDED_IDS:
                reference_overlap = _overlap(reply, reference)
                if reference_overlap is not None:
                    grounding_reference.append(reference_overlap["coverage"])

        expected_docs = record.get("kb_doc_ids") or []
        if answerability is True and expected_docs:
            for k in ("1", "3", "5"):
                top_docs = set(result["retrieved_doc_ids"][:int(k)])
                retrieval_recalls[k].append(
                    len(top_docs.intersection(expected_docs)) / len(expected_docs)
                )

        calls_total += result["provider_calls"]
        retries_total += result["sdk_retries"]
        if result["input_tokens"] is not None:
            input_observed += result["input_tokens"]
        if result["output_tokens"] is not None:
            output_observed += result["output_tokens"]
        if result["total_tokens"] is not None:
            total_observed += result["total_tokens"]
        if (
            result["input_tokens"] is not None
            and result["output_tokens"] is not None
        ):
            complete_token_messages += 1
        if result["latency_seconds"] is not None:
            latencies.append(result["latency_seconds"])
        for request in result["requests"]:
            model = request.get("model")
            if isinstance(model, str) and model:
                model_names.add(model)

        diagnostics = []
        lead_mismatches = []
        for field in _FIELDS:
            if record_id in _FIELD_EXCLUSIONS.get(field, set()):
                continue
            expected = _normalize_field(
                field, (record.get("expected_lead_fields") or {}).get(field)
            )
            predicted = _normalize_field(field, result["lead_fields"].get(field))
            if expected != predicted and (expected is not None or predicted is not None):
                lead_mismatches.append({
                    "field": field,
                    "expected": expected,
                    "predicted": predicted,
                })
        if lead_mismatches:
            diagnostics.append("lead_field_mismatch")
        if result["output_missing"]:
            diagnostics.append("missing_output")
        if result["error"]:
            diagnostics.append("provider_or_pipeline_error")
        if answerability is False and not refusal:
            diagnostics.append("unsupported_question_not_refused")
        if answerability is True and record_id not in _GROUNDING_EXCLUDED_IDS and refusal:
            diagnostics.append("answerable_question_refused")
        if expected_docs:
            missing_docs = sorted(set(expected_docs) - set(result["retrieved_doc_ids"][:5]))
            if missing_docs:
                diagnostics.append("expected_document_missing_from_top5")
        else:
            missing_docs = []
        if script_expected and not script_match:
            diagnostics.append("reply_script_mismatch")
        if record.get("lang_mode") and not language_match:
            diagnostics.append("reply_language_heuristic_mismatch")

        evidence_overlap = (
            _overlap(reply, evidence)
            if answerability is True
            and record_id not in _GROUNDING_EXCLUDED_IDS
            and reply
            else None
        )
        reference_overlap = (
            _overlap(reply, reference)
            if reference
            and record_id not in _GROUNDING_EXCLUDED_IDS
            and record_id not in _REFERENCE_OVERLAP_EXCLUDED_IDS
            and reply
            else None
        )
        if evidence_overlap and evidence_overlap["unmatched_terms"]:
            diagnostics.append("lexical_evidence_gap_proxy")

        estimated_cost = None
        if (
            input_price is not None
            and output_price is not None
            and result["input_tokens"] is not None
            and result["output_tokens"] is not None
        ):
            estimated_cost = round(
                result["input_tokens"] * input_price / 1_000_000
                + result["output_tokens"] * output_price / 1_000_000,
                12,
            )

        message_result = {
            "id": record_id,
            "message": record.get("message"),
            "reply": reply or None,
            "reference_answer": reference,
            "lead_fields": result["lead_fields"],
            "expected_lead_fields": record.get("expected_lead_fields") or {},
            "lead_mismatches": lead_mismatches,
            "answerability_label": answerability,
            "language_mode": record.get("lang_mode"),
            "refusal_detected": refusal if reply else None,
            "expected_reply_script": script_expected,
            "actual_reply_script": _script_label(reply),
            "script_match": script_match,
            "expected_language_mode": record.get("lang_mode"),
            "actual_language_heuristic": _classify_language(reply),
            "language_match": language_match,
            "retrieved_doc_ids": result["retrieved_doc_ids"],
            "retrieved_evidence": result["evidence"],
            "expected_doc_ids": expected_docs,
            "retrieval_recall_at_5": (
                1 - len(missing_docs) / len(expected_docs)
                if expected_docs else None
            ),
            "groundedness_proxy": {
                "evidence_token_overlap": evidence_overlap,
                "reference_answer_token_overlap": reference_overlap,
            },
            "provider_http_calls": result["provider_calls"],
            "provider_sdk_retries": result["sdk_retries"],
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "total_tokens": result["total_tokens"],
            "latency_seconds": result["latency_seconds"],
            "estimated_cost_usd": estimated_cost,
            "provider_steps": result["provider_steps"],
            "diagnostics": diagnostics,
            "error": result["error"],
        }
        per_message.append(message_result)
        if diagnostics:
            failed_cases.append({
                "id": record_id,
                "diagnostics": diagnostics,
                "lead_mismatches": lead_mismatches,
                "missing_expected_documents": missing_docs,
            })

    metric_fields = {
        field: _metric_counts(dataset, output_by_id, field)
        for field in _FIELDS
    }
    steps = _step_metrics(per_message, input_price, output_price)
    cost_total = None
    cost_messages = [
        message["estimated_cost_usd"]
        for message in per_message
        if message["estimated_cost_usd"] is not None
    ]
    if input_price is not None and output_price is not None:
        if len(cost_messages) == len(dataset):
            cost_total = round(sum(cost_messages), 12)

    metrics = {
        "sample_count": len(dataset),
        "missing_outputs": sum(item["reply"] is None for item in per_message),
        "lead_fields": metric_fields,
        "groundedness_proxy": {
            "method": "exact normalized content-token overlap; not entailment",
            "evaluated_answers": len(grounding_evidence),
            "mean_evidence_token_overlap": (
                round(sum(grounding_evidence) / len(grounding_evidence), 6)
                if grounding_evidence else None
            ),
            "mean_reference_token_overlap": (
                round(sum(grounding_reference) / len(grounding_reference), 6)
                if grounding_reference else None
            ),
            "reference_overlap_answers": len(grounding_reference),
            "judge_validation": "No LLM judge used; lexical proxy is not semantic validation.",
        },
        "answerability": {
            "missing_outputs": sum(
                item["output_missing"] for item in normalized.values()
            ),
            "unsupported_questions": refusal_total,
            "correct_refusals": refusal_true,
            "correct_refusal_rate": _ratio(refusal_true, refusal_total),
            "answerable_questions": answerable_total,
            "answerable_overrefusals": answerable_refusals,
            "answerable_overrefusal_rate": _ratio(
                answerable_refusals, answerable_total
            ),
            "answerable_questions_including_questionable_labels": (
                answerable_all_labels_total
            ),
            "overrefusals_including_questionable_labels": (
                answerable_refusals_all_labels
            ),
            "non_question_rows_excluded": sum(
                record.get("kb_answerable") is None for record in dataset
            ),
        },
        "language_script": {
            "evaluated_messages": len(dataset),
            "script_matches": script_matches,
            "script_match_rate": _ratio(script_matches, script_total),
            "language_matches": language_matches,
            "language_match_rate": _ratio(language_matches, language_total),
            "language_detection_method": (
                "Unicode script and small lexical marker sets; heuristic only."
            ),
            "by_language_mode": {
                mode: {
                    **counts,
                    "script_match_rate": _ratio(
                        counts["script_matches"], counts["samples"]
                    ),
                    "language_match_rate": _ratio(
                        counts["language_matches"], counts["samples"]
                    ),
                }
                for mode, counts in sorted(language_groups.items())
            },
        },
        "provider_usage": {
            "calls_total": calls_total,
            "calls_per_message": _ratio(calls_total, len(dataset)),
            "sdk_retries_total": retries_total,
            "input_tokens_total": input_observed,
            "output_tokens_total": output_observed,
            "total_tokens": total_observed,
            "messages_with_complete_token_usage": complete_token_messages,
            "messages_with_incomplete_token_usage": (
                len(dataset) - complete_token_messages
            ),
        },
        "estimated_cost_usd": {
            "total": cost_total,
            "priced_messages": len(cost_messages),
            "unpriced_messages": len(dataset) - len(cost_messages),
        },
        "latency_seconds": {
            "mean": (
                round(sum(latencies) / len(latencies), 6)
                if latencies else None
            ),
            "p95": _p95(latencies),
            "measured_messages": len(latencies),
            "p95_method": "nearest-rank: sorted[ceil(0.95*n)-1]",
        },
        "retrieval": {
            "eligible_messages": len(retrieval_recalls["5"]),
            "excluded_answerable_without_expected_docs": sum(
                record.get("kb_answerable") is True
                and not (record.get("kb_doc_ids") or [])
                for record in dataset
            ),
            "recall_at_k": {
                k: (
                    round(sum(values) / len(values), 6)
                    if values else None
                )
                for k, values in retrieval_recalls.items()
            },
            "method": (
                "Macro query recall over distinct expected source documents "
                "found among the first k ranked evidence chunks."
            ),
        },
        "provider_steps": steps,
        "models": sorted(model_names),
    }
    return {
        "metrics": metrics,
        "per_message": per_message,
        "failed_cases": failed_cases,
    }


def evaluate_runs(
    dataset: list[dict[str, Any]],
    baseline_outputs: list[dict[str, Any]],
    improved_outputs: list[dict[str, Any]],
    input_price_per_million: float | None = None,
    output_price_per_million: float | None = None,
    limit: int = 0,
) -> dict[str, Any]:
    if limit < 0:
        raise ValueError("limit must be zero or a positive integer")
    selected_dataset = dataset[:limit] if limit else dataset
    if not selected_dataset:
        raise ValueError("dataset contains no evaluation records")
    dataset_by_id = _unique_by_id(selected_dataset, "dataset")
    baseline_by_id = _unique_by_id(baseline_outputs, "baseline results")
    improved_by_id = _unique_by_id(improved_outputs, "improved results")
    unknown_ids = (
        set(baseline_by_id) | set(improved_by_id)
    ) - set(dataset_by_id)
    if unknown_ids:
        raise ValueError(
            "result files contain ids outside the selected dataset: "
            + ", ".join(sorted(unknown_ids))
        )
    for rate in (input_price_per_million, output_price_per_million):
        if rate is not None and rate < 0:
            raise ValueError("Gemini token prices cannot be negative")

    baseline_report = _evaluate_system(
        "baseline",
        selected_dataset,
        baseline_by_id,
        input_price_per_million,
        output_price_per_million,
    )
    improved_report = _evaluate_system(
        "improved",
        selected_dataset,
        improved_by_id,
        input_price_per_million,
        output_price_per_million,
    )
    baseline_metrics = baseline_report["metrics"]
    improved_metrics = improved_report["metrics"]

    def delta(path: tuple[str, ...]) -> float | None:
        base: Any = baseline_metrics
        better: Any = improved_metrics
        for part in path:
            base = base.get(part) if isinstance(base, dict) else None
            better = better.get(part) if isinstance(better, dict) else None
        if isinstance(base, (int, float)) and isinstance(better, (int, float)):
            return round(better - base, 6)
        return None

    dataset_quality = {
        "warnings": [
            {
                "id": "c009",
                "issue": (
                    "The phone label is an order ID (7781920334), not a valid "
                    "profile-format mobile or Kathmandu landline."
                ),
                "handling": "Excluded only from phone-field precision/recall/F1.",
            },
            {
                "id": "c030",
                "issue": (
                    "Marked answerable with an account-specific 42-day answer "
                    "but no expected KB document."
                ),
                "handling": (
                    "Excluded from answerable over-refusal and groundedness "
                    "content metrics; original dataset label is retained."
                ),
            },
            {
                "id": "c041",
                "issue": (
                    "Reference answer says Plus is NPR 4,500/month; "
                    "kb/04-membership-pricing.md says NPR 5,200/month."
                ),
                "handling": (
                    "Excluded only from reference-answer lexical overlap; "
                    "retained for evidence support and retrieval metrics."
                ),
            },
            {
                "id": "c059",
                "issue": (
                    "Reference answer says all five Dashain days are closed; "
                    "the KB says only the first day of Dashain is closed and "
                    "other public holidays follow Sunday hours."
                ),
                "handling": (
                    "Reported as a reference-answer limitation only; the "
                    "record is not excluded and its source label is unchanged."
                ),
            },
        ],
        "lead_field_exclusions": {
            field: sorted(ids) for field, ids in _FIELD_EXCLUSIONS.items()
        },
        "groundedness_exclusions": sorted(_GROUNDING_EXCLUDED_IDS),
        "reference_overlap_exclusions": sorted(_REFERENCE_OVERLAP_EXCLUDED_IDS),
        "note": "The source JSONL and its labels are never changed by this tool.",
    }
    pricing_configured = (
        input_price_per_million is not None
        and output_price_per_million is not None
    )
    per_message_by_id = {}
    for record in selected_dataset:
        record_id = record["id"]
        per_message_by_id[record_id] = {
            "baseline": next(
                item for item in baseline_report["per_message"]
                if item["id"] == record_id
            ),
            "improved": next(
                item for item in improved_report["per_message"]
                if item["id"] == record_id
            ),
        }

    return {
        "report_format_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "record_count": len(selected_dataset),
            "available_record_count": len(dataset),
            "ids": [record["id"] for record in selected_dataset],
            "missing_baseline_outputs": sorted(
                set(dataset_by_id) - set(baseline_by_id)
            ),
            "missing_improved_outputs": sorted(
                set(dataset_by_id) - set(improved_by_id)
            ),
        },
        "pricing": {
            "model": os.getenv("GEMINI_MODEL", DEFAULT_MODEL),
            "currency": "USD",
            "input_usd_per_million_tokens": input_price_per_million,
            "output_usd_per_million_tokens": output_price_per_million,
            "configured": pricing_configured,
            "source": (
                "User-configured rates; no default price is assumed for the "
                "configured model."
            ),
        },
        "methodology": {
            "lead_metrics": (
                "Exact normalized field comparison; null/null is not counted "
                "as a true positive or negative."
            ),
            "groundedness": (
                "Lexical diagnostic only: unique normalized content tokens "
                "in the response overlapping actual retrieved evidence and, "
                "separately, the dataset reference answer. It does not test "
                "entailment, claim completeness, or truth."
            ),
            "refusal": (
                "Transparent phrase matcher in English, Nepali Devanagari, "
                "and selected Romanized Nepali phrases; negative facts alone "
                "are not refusal markers."
            ),
            "language_script": (
                "Script uses Unicode letter ranges; language uses Devanagari "
                "detection and small English/Romanized-Nepali lexical sets."
            ),
            "latency": (
                "End-to-end latency if saved in each row; otherwise sum of "
                "provider-step latency. Missing measurements are excluded."
            ),
            "retrieval": (
                "Document Recall@1/3/5 is macro-averaged over answerable "
                "records with non-empty kb_doc_ids."
            ),
            "missing_outputs": (
                "Represented as empty replies/fields with zero calls; retained "
                "in denominators so incomplete runs are not silently dropped."
            ),
        },
        "dataset_quality": dataset_quality,
        "systems": {
            "baseline": baseline_report,
            "improved": improved_report,
        },
        "comparison": {
            "improved_minus_baseline": {
                "calls_per_message": delta(
                    ("provider_usage", "calls_per_message")
                ),
                "total_tokens": delta(("provider_usage", "total_tokens")),
                "estimated_cost_usd": delta(
                    ("estimated_cost_usd", "total")
                ),
                "mean_latency_seconds": delta(
                    ("latency_seconds", "mean")
                ),
                "p95_latency_seconds": delta(
                    ("latency_seconds", "p95")
                ),
                "correct_refusal_rate": delta(
                    ("answerability", "correct_refusal_rate")
                ),
                "script_match_rate": delta(
                    ("language_script", "script_match_rate")
                ),
                "language_match_rate": delta(
                    ("language_script", "language_match_rate")
                ),
            }
        },
        "per_message_results": per_message_by_id,
        "failed_cases": {
            "baseline": baseline_report["failed_cases"],
            "improved": improved_report["failed_cases"],
        },
    }


def _parse_rate(value: str | None, env_name: str) -> float | None:
    if value is None:
        value = os.getenv(env_name)
    if value is None or value.strip() == "":
        return None
    try:
        rate = float(value)
    except ValueError as error:
        raise ValueError(f"{env_name} must be a non-negative number") from error
    if rate < 0:
        raise ValueError(f"{env_name} must be a non-negative number")
    return rate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare saved Gemini baseline and chatbot outputs offline."
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--baseline-results", required=True)
    parser.add_argument("--improved-results", required=True)
    parser.add_argument("--out", default=str(DEFAULT_REPORT))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--input-usd-per-million",
        help="Gemini input-token rate; may use GEMINI_INPUT_USD_PER_1M_TOKENS",
    )
    parser.add_argument(
        "--output-usd-per-million",
        help="Gemini output-token rate; may use GEMINI_OUTPUT_USD_PER_1M_TOKENS",
    )
    args = parser.parse_args(argv)
    load_dotenv()

    output_path = Path(args.out)
    if output_path.exists():
        parser.error(f"refusing to overwrite existing report: {output_path}")
    try:
        input_price = _parse_rate(
            args.input_usd_per_million, "GEMINI_INPUT_USD_PER_1M_TOKENS"
        )
        output_price = _parse_rate(
            args.output_usd_per_million, "GEMINI_OUTPUT_USD_PER_1M_TOKENS"
        )
        report = evaluate_runs(
            _read_jsonl(args.dataset),
            _read_jsonl(args.baseline_results),
            _read_jsonl(args.improved_results),
            input_price_per_million=input_price,
            output_price_per_million=output_price,
            limit=args.limit,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output_path.open("x", encoding="utf-8", newline="\n") as report_file:
            json.dump(report, report_file, ensure_ascii=False, indent=2)
            report_file.write("\n")
    except FileExistsError:
        parser.error(f"refusing to overwrite existing report: {output_path}")

    summary = {
        system: {
            "calls_per_message": report["systems"][system]["metrics"][
                "provider_usage"
            ]["calls_per_message"],
            "lead_f1": {
                field: report["systems"][system]["metrics"]["lead_fields"][
                    field
                ]["f1"]
                for field in _FIELDS
            },
            "correct_refusal_rate": report["systems"][system]["metrics"][
                "answerability"
            ]["correct_refusal_rate"],
            "estimated_cost_usd": report["systems"][system]["metrics"][
                "estimated_cost_usd"
            ]["total"],
        }
        for system in ("baseline", "improved")
    }
    print(json.dumps({
        "evaluated_messages": report["dataset"]["record_count"],
        "pricing_configured": report["pricing"]["configured"],
        "systems": summary,
        "report": str(output_path),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
