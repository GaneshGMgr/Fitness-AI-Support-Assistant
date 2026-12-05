import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import errors, types

import baseline
import baseline_gemini_adapter as adapter_module
from baseline_gemini_adapter import (
    GeminiBaselineProvider,
    GeminiRequestError,
    MissingGeminiAPIKeyError,
    run_evaluation,
)


ROOT = Path(__file__).resolve().parents[1]


class FakeModels:
    def __init__(self, responses=None, error=None):
        self.responses = list(responses or [])
        self.error = error
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        text = self.responses.pop(0)
        return SimpleNamespace(
            text=text,
            usage_metadata=SimpleNamespace(
                prompt_token_count=11,
                candidates_token_count=5,
            ),
        )


class FakeClient:
    def __init__(self, models):
        self.models = models


class DatasetFakeModels:
    def __init__(self):
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        prompt = kwargs["contents"]
        if prompt.startswith(baseline.EXTRACT_PROMPT.splitlines()[0]):
            text = '{"name": null, "phone": null, "preferred_branch": null}'
        elif prompt.startswith(baseline.LANGUAGE_PROMPT.splitlines()[0]):
            text = "english"
        elif prompt.startswith(baseline.REPLY_PROMPT.splitlines()[0]):
            text = "Mock answer."
        else:
            text = "Shortened mock answer."
        return SimpleNamespace(
            text=text,
            usage_metadata=SimpleNamespace(
                prompt_token_count=2,
                candidates_token_count=1,
            ),
        )


def test_provider_implements_baseline_interface_and_logs_each_call():
    models = FakeModels(["english"])
    provider = GeminiBaselineProvider(
        api_key="test-key",
        model="gemini-test",
        client=FakeClient(models),
    )
    usage = baseline.Usage()

    result = provider.complete(baseline.LANGUAGE_PROMPT % "Hi", usage)

    assert result == "english"
    assert usage.calls == 1
    assert usage.total_tokens == 16
    assert len(provider.requests) == 1
    assert provider.requests[0]["purpose"] == "language_detection"
    assert provider.requests[0]["input_tokens"] == 11
    assert provider.requests[0]["output_tokens"] == 5
    assert provider.requests[0]["status"] == "success"
    assert provider.requests[0]["latency_seconds"] >= 0
    assert models.calls[0]["model"] == "gemini-test"
    assert models.calls[0]["config"]["temperature"] == 0.7


def test_provider_waits_for_shared_rate_limiter_before_request(monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    events = []
    models = FakeModels(["english"])
    original_generate_content = models.generate_content

    def generate_content(**kwargs):
        events.append("generate_content")
        return original_generate_content(**kwargs)

    models.generate_content = generate_content

    @contextmanager
    def request_slot():
        events.append("rate_limit")
        yield

    monkeypatch.setattr(
        adapter_module,
        "rate_limiter",
        SimpleNamespace(gemini_request_slot=request_slot),
        raising=False,
    )
    provider = GeminiBaselineProvider(
        api_key="test-key",
        client=FakeClient(models),
    )

    provider.complete("request", baseline.Usage())

    assert events == ["rate_limit", "generate_content"]


def test_provider_records_failed_request_and_counts_the_attempt():
    models = FakeModels(error=errors.APIError(429, {"message": "rate limited"}))
    provider = GeminiBaselineProvider(
        api_key="test-key",
        client=FakeClient(models),
    )
    usage = baseline.Usage()

    with pytest.raises(GeminiRequestError, match="HTTP 429"):
        provider.complete("request", usage)

    assert usage.calls == 1
    assert len(provider.requests) == 1
    assert provider.requests[0]["purpose"] == "other"
    assert provider.requests[0]["status"] == "failure"
    assert provider.requests[0]["error"]["status_code"] == 429
    assert provider.requests[0]["input_tokens"] is None


def test_provider_configures_one_sdk_attempt(monkeypatch):
    from google import genai

    captured = {}

    def fake_client(**kwargs):
        captured.update(kwargs)
        return FakeClient(FakeModels(["english"]))

    monkeypatch.setattr(genai, "Client", fake_client)
    provider = GeminiBaselineProvider(api_key="test-key")

    provider._get_client()

    assert isinstance(captured["http_options"], types.HttpOptions)
    assert captured["http_options"].retry_options.attempts == 1


def test_original_handler_still_uses_baseline_shortening_branch():
    models = FakeModels([
        '{"name": null, "phone": null, "preferred_branch": null}',
        "x" * (baseline.MAX_REPLY_CHARS + 1),
        "english",
        "short response",
    ])
    provider = GeminiBaselineProvider(
        api_key="test-key",
        client=FakeClient(models),
    )
    conversation = baseline.Conversation()

    result = baseline.handle_message(
        provider,
        baseline.load_kb(),
        conversation,
        "What are your membership plans?",
    )

    assert result["reply"] == "short response"
    assert [request["purpose"] for request in provider.requests] == [
        "lead_extraction",
        "reply_generation",
        "language_detection",
        "shortening",
    ]


def test_evaluation_reuses_baseline_pipeline_history_and_saves_evidence(tmp_path):
    source_record = next(
        json.loads(line)
        for line in (ROOT / "conversations.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if json.loads(line)["id"] == "c040"
    )
    source = tmp_path / "conversations.jsonl"
    source.write_text(json.dumps(source_record, ensure_ascii=False) + "\n", encoding="utf-8")
    output = tmp_path / "baseline_gemini_eval.jsonl"
    models = FakeModels([
        '{"name": null, "phone": null, "preferred_branch": null}',
        "We can help with that.",
        "nepali",
        "हामी सहयोग गर्न सक्छौँ।",
    ])
    provider = GeminiBaselineProvider(
        api_key="test-key",
        client=FakeClient(models),
    )

    rows = run_evaluation(
        provider=provider,
        records_path=source,
        output_path=output,
    )

    assert len(rows) == 1
    assert [call["purpose"] for call in provider.requests] == [
        "lead_extraction",
        "reply_generation",
        "language_detection",
        "translation",
    ]
    assert rows[0]["id"] == "c040"
    assert rows[0]["reply"] == "हामी सहयोग गर्न सक्छौँ।"
    assert rows[0]["provider_calls"] == 4
    assert rows[0]["provider_input_tokens"] == 44
    assert rows[0]["provider_output_tokens"] == 20
    assert rows[0]["history"] == source_record["history"]
    assert "customer:" in models.calls[0]["contents"]
    assert models.calls[1]["config"]["temperature"] == 0.7
    assert rows[0]["retrieved_evidence"]
    assert json.loads(output.read_text(encoding="utf-8").splitlines()[0]) == rows[0]


def test_default_evaluation_processes_all_60_records_with_mock_responses(tmp_path):
    models = DatasetFakeModels()
    provider = GeminiBaselineProvider(
        api_key="test-key",
        client=FakeClient(models),
    )
    output = tmp_path / "baseline_gemini_eval.jsonl"

    rows = run_evaluation(provider=provider, output_path=output)

    expected_records = [
        json.loads(line)
        for line in (ROOT / "conversations.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert len(rows) == 60
    assert [row["id"] for row in rows] == [
        record["id"] for record in expected_records
    ]
    assert len(models.calls) == sum(row["provider_http_calls"] for row in rows)
    assert len(models.calls) == 180
    c040 = next(row for row in rows if row["id"] == "c040")
    assert c040["history"] == expected_records[39]["history"]
    assert expected_records[39]["history"][0]["text"] in models.calls[117]["contents"]
    assert len(output.read_text(encoding="utf-8").splitlines()) == 60


def test_evaluation_does_not_overwrite_existing_output(tmp_path):
    output = tmp_path / "existing.jsonl"
    output.write_text("keep this\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        run_evaluation(
            provider=GeminiBaselineProvider(
                api_key="test-key",
                client=FakeClient(FakeModels()),
            ),
            records_path=tmp_path / "not-read.jsonl",
            output_path=output,
        )

    assert output.read_text(encoding="utf-8") == "keep this\n"


def test_baseline_persists_success_before_failure_and_resume_skips_it(tmp_path):
    source = tmp_path / "conversations.jsonl"
    source.write_text(
        "\n".join([
            json.dumps({"id": "one", "message": "First", "history": []}),
            json.dumps({"id": "two", "message": "Second", "history": []}),
        ]) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "baseline.jsonl"

    class FailOnFourthRequest:
        def __init__(self):
            self.calls = []

        def generate_content(self, **kwargs):
            self.calls.append(kwargs)
            if len(self.calls) == 4:
                raise errors.APIError(429, {"message": "rate limited"})
            prompt = kwargs["contents"]
            if prompt.startswith(baseline.EXTRACT_PROMPT.splitlines()[0]):
                text = '{"name": null, "phone": null, "preferred_branch": null}'
            elif prompt.startswith(baseline.LANGUAGE_PROMPT.splitlines()[0]):
                text = "english"
            else:
                text = "A short answer."
            return SimpleNamespace(
                text=text,
                usage_metadata=SimpleNamespace(
                    prompt_token_count=2,
                    candidates_token_count=1,
                ),
            )

    first_models = FailOnFourthRequest()
    first_provider = GeminiBaselineProvider(
        api_key="test-key",
        client=FakeClient(first_models),
    )
    with pytest.raises(GeminiRequestError, match="HTTP 429"):
        run_evaluation(
            provider=first_provider,
            records_path=source,
            output_path=output,
        )

    first_rows = [
        json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["id"] for row in first_rows] == ["one"]
    assert len(first_models.calls) == 4

    second_provider = GeminiBaselineProvider(
        api_key="test-key",
        client=FakeClient(DatasetFakeModels()),
    )
    rows = run_evaluation(
        provider=second_provider,
        records_path=source,
        output_path=output,
        resume=True,
    )

    assert [row["id"] for row in rows] == ["two"]
    assert len(second_provider.client.models.calls) == 3
    assert [
        json.loads(line)["id"] for line in output.read_text(encoding="utf-8").splitlines()
    ] == ["one", "two"]


def test_baseline_resume_requires_explicit_flag_and_existing_output(tmp_path):
    source = tmp_path / "conversations.jsonl"
    source.write_text(json.dumps({"id": "one", "message": "Hello"}) + "\n", encoding="utf-8")
    output = tmp_path / "baseline.jsonl"
    output.write_text("preserve\n", encoding="utf-8")
    provider = GeminiBaselineProvider(
        api_key="test-key",
        client=FakeClient(FakeModels()),
    )

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        run_evaluation(
            provider=provider,
            records_path=source,
            output_path=output,
        )
    assert output.read_text(encoding="utf-8") == "preserve\n"

    with pytest.raises(FileNotFoundError, match="resume output does not exist"):
        run_evaluation(
            provider=provider,
            records_path=source,
            output_path=tmp_path / "missing.jsonl",
            resume=True,
        )
    assert provider.requests == []


def test_cli_explains_when_gemini_api_key_is_missing(monkeypatch, capsys):
    from baseline_gemini_adapter import main

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("baseline_gemini_adapter.load_dotenv", lambda: None)

    with pytest.raises(SystemExit) as error:
        main(["--limit", "1", "--out", "results/sample.jsonl"])

    assert error.value.code == 2
    assert "GEMINI_API_KEY" in capsys.readouterr().err
