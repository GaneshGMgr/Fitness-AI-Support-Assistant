from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, cast

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

import baseline
import rate_limiter
from chatbot import DEFAULT_MODEL


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "results" / "baseline_gemini_eval.jsonl"


class MissingGeminiAPIKeyError(RuntimeError):
    pass


class GeminiRequestError(RuntimeError):
    def __init__(self, status_code: int | None) -> None:
        self.status_code = status_code
        detail = f"HTTP {status_code}" if status_code else "transport/SDK error"
        super().__init__(f"Gemini request failed ({detail}).")


def _purpose(prompt: str) -> str:
    prompt = prompt.lstrip()
    if prompt.startswith(baseline.EXTRACT_PROMPT.splitlines()[0]):
        return "lead_extraction"
    if prompt.startswith(baseline.LANGUAGE_PROMPT.splitlines()[0]):
        return "language_detection"
    if prompt.startswith(baseline.REPLY_PROMPT.splitlines()[0]):
        return "reply_generation"
    if prompt.startswith(baseline.TRANSLATE_PROMPT.split("%s", 1)[0].strip()):
        return "translation"
    if prompt.startswith(baseline.SHORTEN_PROMPT.split("%s", 1)[0].strip()):
        return "shortening"
    return "other"


class GeminiBaselineProvider(baseline.Provider):
    """Gemini implementation of the original baseline Provider interface."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: Any = None,
    ) -> None:
        self.api_key = (
            os.getenv("GEMINI_API_KEY", "") if api_key is None else api_key
        ).strip()
        if not self.api_key:
            raise MissingGeminiAPIKeyError(
                "GEMINI_API_KEY is required to run the Gemini baseline adapter."
            )
        self.name = "gemini"
        self.model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
        self.client = client
        self.requests: list[dict[str, Any]] = []

    def _get_client(self) -> Any:
        if self.client is None:
            self.client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(
                    retry_options=types.HttpRetryOptions(attempts=1)
                ),
            )
        return self.client

    def complete(
        self,
        prompt: str,
        usage: baseline.Usage,
        temperature: float = 0.7,
    ) -> str:
        request_record: dict[str, Any] = {
            "purpose": _purpose(prompt),
            "model": self.model,
            "input_tokens": None,
            "output_tokens": None,
            "latency_seconds": 0.0,
            "status": "failure",
            "sdk_retries": 0,
            "error": None,
        }
        request_slot = rate_limiter.gemini_request_slot()
        started = time.perf_counter()
        try:
            with request_slot:
                response = self._get_client().models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config={
                        "temperature": temperature,
                        "max_output_tokens": 1024,
                    },
                )
            request_record["status"] = "success"
            usage_metadata = getattr(response, "usage_metadata", None)
            input_tokens = getattr(usage_metadata, "prompt_token_count", None)
            output_tokens = getattr(
                usage_metadata, "candidates_token_count", None
            )
            request_record["input_tokens"] = input_tokens
            request_record["output_tokens"] = output_tokens
            usage.add((input_tokens or 0) + (output_tokens or 0))
            response_text = getattr(response, "text", None)
            return response_text.strip() if isinstance(response_text, str) else ""
        except Exception as error:
            usage.add(0)
            status_code = error.code if isinstance(error, errors.APIError) else None
            request_record["error"] = {
                "type": type(error).__name__,
                "status_code": status_code,
            }
            raise GeminiRequestError(status_code) from error
        finally:
            request_record["latency_seconds"] = round(
                time.perf_counter() - started, 6
            )
            self.requests.append(request_record)


def _token_total(
    requests: list[dict[str, Any]], field: str
) -> int | None:
    values = [request[field] for request in requests]
    if not values or not all(isinstance(value, int) for value in values):
        return None
    return sum(values)


def _evaluation_row(
    record: dict[str, Any],
    conversation: baseline.Conversation,
    result: dict[str, Any] | None,
    request_records: list[dict[str, Any]],
    retrieved_evidence: list[str],
    elapsed: float,
    error: GeminiRequestError | None = None,
) -> dict[str, Any]:
    if result is None:
        result = {
            "reply": None,
            "lead_fields": {
                "name": conversation.contact.name,
                "phone": conversation.contact.phone,
                "preferred_branch": conversation.contact.preferred_branch,
            },
            "detected_language": None,
            "retrieved": [
                chunk.split("\n", 1)[0] for chunk in retrieved_evidence
            ],
            "total_tokens": sum(
                (request["input_tokens"] or 0)
                + (request["output_tokens"] or 0)
                for request in request_records
            ),
            "provider_calls": len(request_records),
            "latency_s": round(elapsed, 3),
        }
    row: dict[str, Any] = {
        **result,
        "id": record["id"],
        "message": record["message"],
        "history": list(record.get("history") or []),
        "retrieved_evidence": retrieved_evidence,
        "provider_requests": request_records,
        "provider_http_calls": len(request_records),
        "provider_sdk_retries": sum(
            request["sdk_retries"] for request in request_records
        ),
        "provider_input_tokens": _token_total(request_records, "input_tokens"),
        "provider_output_tokens": _token_total(
            request_records, "output_tokens"
        ),
    }
    if error is not None:
        row["error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "status_code": error.status_code,
        }
    return row


def _completed_ids(
    output: Path, records: list[dict[str, Any]], resume: bool
) -> set[str]:
    if output.exists() and not resume:
        raise FileExistsError(
            f"Output file already exists; refusing to overwrite: {output}"
        )
    if resume and not output.exists():
        raise FileNotFoundError(f"resume output does not exist: {output}")
    if not output.exists():
        return set()

    record_ids = {record.get("id") for record in records}
    completed: set[str] = set()
    for line_number, line in enumerate(
        output.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON in resume output {output} at line {line_number}"
            ) from error
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise ValueError(
                f"Expected a result object with an id in {output}:{line_number}"
            )
        record_id = row["id"]
        if record_id not in record_ids:
            raise ValueError(
                f"Resume output contains unknown dataset id {record_id!r}"
            )
        if record_id in completed:
            raise ValueError(
                f"Resume output contains duplicate successful id {record_id!r}"
            )
        if row.get("error") or not isinstance(row.get("reply"), str):
            raise ValueError(
                f"Resume output contains an incomplete row for {record_id!r}; "
                "use a new output path to avoid duplicate IDs."
            )
        completed.add(record_id)
    return completed


def run_evaluation(
    provider: GeminiBaselineProvider | None = None,
    records_path: str | Path = baseline.CONVERSATIONS,
    output_path: str | Path = DEFAULT_OUTPUT,
    limit: int = 0,
    resume: bool = False,
) -> list[dict[str, Any]]:
    output = Path(output_path)
    if not output.is_absolute():
        output = ROOT / output
    if limit < 0:
        raise ValueError("limit must be zero (all records) or a positive integer")
    if output.exists() and not resume:
        raise FileExistsError(
            f"Output file already exists; refusing to overwrite: {output}"
        )
    if resume and not output.exists():
        raise FileNotFoundError(f"resume output does not exist: {output}")

    records: list[dict[str, Any]] = [
        json.loads(line)
        for line in Path(records_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit:
        records = records[:limit]
    record_ids = [record.get("id") for record in records]
    if any(not isinstance(record_id, str) or not record_id for record_id in record_ids):
        raise ValueError("Every dataset record must have a non-empty id")
    if len(record_ids) != len(set(record_ids)):
        raise ValueError("Dataset contains duplicate record IDs")
    completed = _completed_ids(output, records, resume)
    gemini_provider = provider or GeminiBaselineProvider()
    kb = baseline.load_kb()
    rows: list[dict[str, Any]] = []

    output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if resume else "x"
    with output.open(mode, encoding="utf-8", newline="\n") as result_file:
        for record in records:
            if record["id"] in completed:
                continue
            conversation = baseline.Conversation(
                history=cast(
                    list[dict[str, Any]], list(record.get("history") or [])
                )
            )
            retrieved_evidence = baseline.retrieve(record["message"], kb)
            first_request = len(gemini_provider.requests)
            started = time.perf_counter()
            try:
                handler = cast(
                    Callable[
                        [
                            baseline.Provider,
                            list[tuple[str, str]],
                            baseline.Conversation,
                            str,
                        ],
                        dict[str, Any],
                    ],
                    getattr(baseline, "handle_message"),
                )
                result = handler(
                    gemini_provider,
                    kb,
                    conversation,
                    record["message"],
                )
            except GeminiRequestError:
                print(
                    f"Stopping after Gemini request failure for {record['id']}; "
                    "completed rows are saved and can be resumed.",
                    file=sys.stderr,
                )
                raise

            request_records = gemini_provider.requests[first_request:]
            row = _evaluation_row(
                record,
                conversation,
                result,
                request_records,
                retrieved_evidence,
                time.perf_counter() - started,
            )
            result_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            result_file.flush()
            rows.append(row)

    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the original baseline pipeline with Gemini."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="evaluate only the first N messages (default: all 60)",
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUTPUT),
        help="new JSONL output path; existing files are never overwritten",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="append successful results to an existing output, skipping completed IDs",
    )
    args = parser.parse_args(argv)
    load_dotenv()

    try:
        rows = run_evaluation(
            limit=args.limit,
            output_path=args.out,
            resume=args.resume,
        )
    except MissingGeminiAPIKeyError as error:
        parser.error(str(error))
    except FileExistsError as error:
        parser.error(str(error))
    except (FileNotFoundError, ValueError, GeminiRequestError) as error:
        parser.error(str(error))

    call_count = sum(row["provider_http_calls"] for row in rows)
    token_count = sum(row["total_tokens"] for row in rows)
    print(
        f"Gemini model: {os.getenv('GEMINI_MODEL', DEFAULT_MODEL)}\n"
        f"Messages: {len(rows)}\n"
        f"Provider HTTP attempts: {call_count}\n"
        f"SDK retries: 0 (one attempt configured per request)\n"
        f"Tokens: {token_count}\n"
        f"Output: {Path(args.out)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
