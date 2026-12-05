import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from chatbot import GeminiAPIError, Lead
from chatbot_eval_runner import run_evaluation


@dataclass
class FakeResult:
    response: str
    lead: Lead
    evidence: list[dict]
    provider_http_calls: int = 1
    input_tokens: int = 10
    output_tokens: int = 4
    sdk_retries: int = 0


class FakeChatbot:
    def __init__(self, fail_on_call=None, error=None):
        self.fail_on_call = fail_on_call
        self.error = error
        self.calls = []

    def process_message(self, message, *, history):
        self.calls.append({"message": message, "history": history})
        if len(self.calls) == self.fail_on_call:
            raise self.error
        return FakeResult(
            response=f"Reply to {message}",
            lead=Lead(name="Maya", phone=None, preferred_branch="Thamel"),
            evidence=[{
                "doc_id": "04-membership-pricing.md",
                "chunk_id": "04-membership-pricing.md#0",
                "text": "Basic costs NPR 3,500 monthly.",
                "score": 0.4,
            }],
        )


def _write_dataset(path: Path):
    records = [
        {
            "id": "c001",
            "message": "First message",
            "history": [{"role": "customer", "text": "Earlier turn"}],
        },
        {"id": "c002", "message": "Second message", "history": []},
        {"id": "c003", "message": "Third message"},
    ]
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    return records


def test_runner_writes_expected_fields_and_keeps_histories_independent(tmp_path):
    dataset_path = tmp_path / "conversations.jsonl"
    records = _write_dataset(dataset_path)
    output_path = tmp_path / "chatbot.jsonl"
    chatbot = FakeChatbot()

    rows = run_evaluation(
        chatbot=chatbot,
        records_path=dataset_path,
        output_path=output_path,
    )

    assert [row["id"] for row in rows] == ["c001", "c002", "c003"]
    assert chatbot.calls == [
        {"message": record["message"], "history": record.get("history", [])}
        for record in records
    ]
    saved = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert len(saved) == 3
    assert {
        "id",
        "message",
        "response",
        "lead_fields",
        "retrieved_evidence",
        "provider_http_calls",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "latency_s",
    } <= set(saved[0])
    assert saved[0]["lead_fields"] == {
        "name": "Maya",
        "phone": None,
        "preferred_branch": "Thamel",
    }
    assert saved[0]["retrieved_evidence"][0]["doc_id"] == "04-membership-pricing.md"
    assert saved[0]["total_tokens"] == 14


def test_incremental_successes_survive_provider_failure_and_resume_skips_them(tmp_path):
    dataset_path = tmp_path / "conversations.jsonl"
    _write_dataset(dataset_path)
    output_path = tmp_path / "chatbot.jsonl"
    interrupted = FakeChatbot(
        fail_on_call=2,
        error=GeminiAPIError(429),
    )

    with pytest.raises(GeminiAPIError):
        run_evaluation(
            chatbot=interrupted,
            records_path=dataset_path,
            output_path=output_path,
        )

    persisted = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["id"] for row in persisted] == ["c001"]

    resumed = FakeChatbot()
    rows = run_evaluation(
        chatbot=resumed,
        records_path=dataset_path,
        output_path=output_path,
        resume=True,
    )

    assert [row["id"] for row in rows] == ["c002", "c003"]
    assert [call["message"] for call in resumed.calls] == [
        "Second message",
        "Third message",
    ]
    all_rows = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["id"] for row in all_rows] == ["c001", "c002", "c003"]


def test_runner_does_not_overwrite_existing_output_without_resume(tmp_path):
    dataset_path = tmp_path / "conversations.jsonl"
    _write_dataset(dataset_path)
    output_path = tmp_path / "chatbot.jsonl"
    output_path.write_text('{"keep": true}\n', encoding="utf-8")
    chatbot = FakeChatbot()

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        run_evaluation(
            chatbot=chatbot,
            records_path=dataset_path,
            output_path=output_path,
        )

    assert chatbot.calls == []
    assert output_path.read_text(encoding="utf-8") == '{"keep": true}\n'


def test_runner_requires_existing_output_for_resume(tmp_path):
    dataset_path = tmp_path / "conversations.jsonl"
    _write_dataset(dataset_path)

    with pytest.raises(FileNotFoundError, match="resume output does not exist"):
        run_evaluation(
            chatbot=FakeChatbot(),
            records_path=dataset_path,
            output_path=tmp_path / "missing.jsonl",
            resume=True,
        )


def test_runner_stops_at_quota_error_without_processing_later_records(tmp_path):
    dataset_path = tmp_path / "conversations.jsonl"
    _write_dataset(dataset_path)
    output_path = tmp_path / "chatbot.jsonl"
    chatbot = FakeChatbot(fail_on_call=2, error=GeminiAPIError(429))

    with pytest.raises(GeminiAPIError) as error:
        run_evaluation(
            chatbot=chatbot,
            records_path=dataset_path,
            output_path=output_path,
        )

    assert error.value.status_code == 429
    assert len(chatbot.calls) == 2
    assert [
        json.loads(line)["id"]
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ] == ["c001"]
