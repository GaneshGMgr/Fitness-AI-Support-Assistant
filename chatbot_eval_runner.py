"""Run the improved chatbot over the conversation dataset.

The runner only persists successful messages. If a provider request fails,
already completed JSONL rows remain available for an explicit ``--resume``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from dotenv import load_dotenv

from chatbot import Chatbot, ChatbotError, GeminiAPIError


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "conversations.jsonl"
DEFAULT_OUTPUT = ROOT / "results" / "chatbot_gemini_eval.jsonl"


def _read_records(path: str | Path, limit: int) -> list[dict[str, Any]]:
    source = Path(path)
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        source.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            parsed: Any = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON in dataset {source} at line {line_number}"
            ) from error
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected a dataset object at {source}:{line_number}")
        record = cast(dict[str, Any], parsed)
        if not isinstance(record.get("id"), str) or not record["id"]:
            raise ValueError(f"Dataset record at {source}:{line_number} has no id")
        if not isinstance(record.get("message"), str):
            raise ValueError(
                f"Dataset record {record['id']!r} has no string message"
            )
        records.append(record)
    if limit:
        records = records[:limit]
    ids = [record["id"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Dataset contains duplicate record IDs")
    return records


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

    record_ids = {record["id"] for record in records}
    completed: set[str] = set()
    for line_number, line in enumerate(
        output.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            parsed: Any = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON in resume output {output} at line {line_number}"
            ) from error
        if not isinstance(parsed, dict):
            raise ValueError(
                f"Expected a result object with an id in {output}:{line_number}"
            )
        row = cast(dict[str, Any], parsed)
        if not isinstance(row.get("id"), str):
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
        if row.get("error") or not isinstance(row.get("response"), str):
            raise ValueError(
                f"Resume output contains an incomplete row for {record_id!r}; "
                "use a new output path to avoid duplicate IDs."
            )
        completed.add(record_id)
    return completed


def run_evaluation(
    chatbot: Chatbot | None = None,
    records_path: str | Path = DEFAULT_DATASET,
    output_path: str | Path = DEFAULT_OUTPUT,
    limit: int = 0,
    resume: bool = False,
) -> list[dict[str, Any]]:
    if limit < 0:
        raise ValueError("limit must be zero (all records) or a positive integer")
    output = Path(output_path)
    if not output.is_absolute():
        output = ROOT / output
    if output.exists() and not resume:
        raise FileExistsError(
            f"Output file already exists; refusing to overwrite: {output}"
        )
    if resume and not output.exists():
        raise FileNotFoundError(f"resume output does not exist: {output}")
    records = _read_records(records_path, limit)
    completed = _completed_ids(output, records, resume)
    bot = chatbot or Chatbot()

    output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if resume else "x"
    rows: list[dict[str, Any]] = []
    with output.open(mode, encoding="utf-8", newline="\n") as result_file:
        for record in records:
            if record["id"] in completed:
                continue
            history = list(record.get("history") or [])
            started = time.perf_counter()
            try:
                result = bot.process_message(record["message"], history=history)
            except GeminiAPIError:
                print(
                    f"Stopping after Gemini request failure for {record['id']}; "
                    "completed rows are saved and can be resumed.",
                    file=sys.stderr,
                )
                raise

            input_tokens = result.input_tokens
            output_tokens = result.output_tokens
            row = {
                "id": record["id"],
                "message": record["message"],
                "response": result.response,
                "lead_fields": asdict(result.lead),
                "retrieved_evidence": result.evidence,
                "provider_http_calls": result.provider_http_calls,
                "provider_sdk_retries": result.sdk_retries,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": (
                    input_tokens + output_tokens
                    if input_tokens is not None and output_tokens is not None
                    else None
                ),
                "latency_s": round(time.perf_counter() - started, 6),
            }
            result_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            result_file.flush()
            rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the improved chatbot over conversations.jsonl."
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="evaluate only the first N records (default: all)",
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUTPUT),
        help="new JSONL output path; existing files require --resume",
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
            records_path=args.dataset,
            output_path=args.out,
            limit=args.limit,
            resume=args.resume,
        )
    except (ChatbotError, FileExistsError, FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    print(
        f"Messages completed: {len(rows)}\n"
        f"Provider HTTP attempts: "
        f"{sum(row['provider_http_calls'] for row in rows)}\n"
        "SDK retries: 0 (one attempt configured per request)\n"
        f"Output: {Path(args.out)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
