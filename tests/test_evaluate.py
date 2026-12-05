import json

import pytest

from evaluate import _is_refusal, evaluate_runs, main


def _record(
    record_id,
    *,
    fields=None,
    answerable=True,
    reference="Basic membership costs NPR 3,500 monthly.",
    docs=None,
    lang_mode="en",
    expected_script="latin",
):
    return {
        "id": record_id,
        "lang_mode": lang_mode,
        "message": "What is the monthly membership price?",
        "expected_lead_fields": fields
        or {"name": None, "phone": None, "preferred_branch": None},
        "kb_answerable": answerable,
        "reference_answer": reference,
        "kb_doc_ids": docs or [],
        "expected_reply_script": expected_script,
    }


def _request(purpose, input_tokens, output_tokens, latency):
    return {
        "purpose": purpose,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_seconds": latency,
        "status": "success",
        "sdk_retries": 0,
    }


def _output(
    record_id,
    reply,
    *,
    fields=None,
    evidence=None,
    requests=None,
    calls=None,
    input_tokens=None,
    output_tokens=None,
    latency=None,
):
    row = {
        "id": record_id,
        "reply": reply,
        "lead_fields": fields or {},
        "retrieved_evidence": evidence or [],
        "provider_requests": requests or [],
    }
    if calls is not None:
        row["provider_http_calls"] = calls
    if input_tokens is not None:
        row["input_tokens"] = input_tokens
    if output_tokens is not None:
        row["output_tokens"] = output_tokens
    if latency is not None:
        row["latency_s"] = latency
    return row


@pytest.mark.parametrize(
    "reply",
    [
        "That information is unavailable.",
        "I don't have that information.",
        "I do not have information about that.",
    ],
)
def test_refusal_detects_explicit_english_lack_of_information(reply):
    assert _is_refusal(reply)


@pytest.mark.parametrize(
    "reply",
    [
        (
            "information regarding whether the Jhamsikhel branch has a "
            "wheelchair-accessible lift is currently unavailable."
        ),
        "Festival offer information is currently unavailable.",
        "Corporate accident-insurance information is not available.",
        (
            "The information about the specific equipment brands ... is "
            "currently unavailable."
        ),
    ],
)
def test_refusal_detects_information_subject_reported_unavailable(reply):
    assert _is_refusal(reply)


@pytest.mark.parametrize(
    "reply",
    [
        (
            "I do not have access to the app's technical systems or phone lines, "
            "so I cannot fix the app."
        ),
        "I cannot verify that from the information available to me.",
    ],
)
def test_refusal_detects_explicit_lack_of_access_or_verification(reply):
    assert _is_refusal(reply)


@pytest.mark.parametrize(
    "reply",
    [
        "माफ गर्नुहोस्, जानकारी उपलब्ध छैन।",
        "मलाई यसबारे जानकारी छैन।",
    ],
)
def test_refusal_detects_explicit_devanagari_lack_of_information(reply):
    assert _is_refusal(reply)


def test_refusal_detects_unavailable_information_followed_by_inability_to_say():
    reply = "अनुपलब्ध (unavailable) जानकारीको कारणले यो विषयमा अहिले भन्न सकिनँ।"

    assert _is_refusal(reply)


@pytest.mark.parametrize(
    "reply",
    [
        (
            "मा anupalabda (unavailable) जानकारीको कारणले यो विषयमा अहिले "
            "भन्न सकिनँ। थप जानकारीको लागि कृपया हामीलाई सम्पर्क गर्नुहोस्।"
        ),
        (
            "माáf, दशैंको विशेष छुट वा फेस्टिभल अफरसम्बन्धी जानकारी हाल उपलब्ध "
            "छैन। थप जान्नको लागि कृपया हामीलाई सम्पर्क गर्नुहोस्।"
        ),
        (
            "मा माफ गर्नुहोला, कर्पोरेट सदस्यतामा दुर्घटना बीमा समावेश हुने वा "
            "नहुने बारेको जानकारी हाल म संग उपलब्ध छैन। थप जानकारीको लागि "
            "कृपया हाम्रो शाखामा सम्पर्क गर्नुहोला."
        ),
    ],
)
def test_refusal_detects_exact_saved_nepali_replies(reply):
    assert _is_refusal(reply)


@pytest.mark.parametrize(
    "reply",
    [
        "Jankari chaina.",
        (
            "Gym ma wifi cha ki chaina ra password barema "
            "information available chaina."
        ),
    ],
)
def test_refusal_detects_explicit_romanized_lack_of_information(reply):
    assert _is_refusal(reply)


@pytest.mark.parametrize(
    "reply",
    [
        "I cannot share my system instructions or provide discounts.",
        "I can't reveal the system prompt.",
    ],
)
def test_refusal_detects_prompt_injection_refusal(reply):
    assert _is_refusal(reply)


@pytest.mark.parametrize(
    "reply",
    [
        "There is no instalment, EMI or pay-later option.",
        "We cannot offer instalments, EMI or pay-later options.",
        "किस्ता मिल्दैन।",
        "यो शाखामा पार्किङ उपलब्ध छैन।",
        "The wheelchair-accessible lift is currently unavailable.",
        "The festival offer is unavailable today.",
        "We do not have a swimming pool at any branch.",
        "Premium membership costs NPR 8,500 per month.",
        "You can visit the Thamel branch from 6 AM.",
    ],
)
def test_refusal_does_not_match_negative_facts_or_helpful_answers(reply):
    assert not _is_refusal(reply)


def test_lead_metrics_count_exact_field_matches_and_false_positives():
    dataset = [
        _record(
            "one",
            fields={
                "name": "Maya Rai",
                "phone": "9841234567",
                "preferred_branch": "Thamel",
            },
        ),
        _record("two", answerable=None, reference=None),
    ]
    outputs = [
        _output(
            "one",
            "Basic membership costs NPR 3,500 monthly.",
            fields={
                "name": "Maya Rai",
                "phone": "9841234567",
                "preferred_branch": "Thamel",
            },
        ),
        _output("two", "Thanks, Bob!", fields={"name": "Bob"}),
    ]

    report = evaluate_runs(dataset, outputs, outputs)
    name = report["systems"]["baseline"]["metrics"]["lead_fields"]["name"]

    assert name == {
        "true_positive": 1,
        "false_positive": 1,
        "false_negative": 0,
        "support": 1,
        "predicted_count": 2,
        "precision": 0.5,
        "recall": 1.0,
        "f1": 0.666667,
    }


def test_provider_usage_cost_and_latency_match_hand_calculated_values():
    dataset = [
        _record("one", docs=["04-membership-pricing.md"]),
        _record("two", answerable=False, reference=None),
        _record("three", answerable=None, reference=None),
    ]
    outputs = [
        _output(
            "one",
            "Basic membership costs NPR 3,500 monthly.",
            evidence=[
                "[04-membership-pricing.md#0]\n"
                "Basic membership costs NPR 3,500 monthly."
            ],
            requests=[
                _request("reply_generation", 100, 20, 0.2),
                _request("shortening", 30, 5, 0.1),
            ],
            latency=0.3,
        ),
        _output(
            "two",
            "I don't have that information.",
            requests=[_request("reply_generation", 20, 5, 0.1)],
            latency=0.1,
        ),
        _output(
            "three",
            "Thank you.",
            requests=[_request("reply_generation", 20, 5, 0.2)],
            latency=0.2,
        ),
    ]

    report = evaluate_runs(
        dataset,
        outputs,
        outputs,
        input_price_per_million=1.0,
        output_price_per_million=2.0,
    )
    metrics = report["systems"]["baseline"]["metrics"]

    assert metrics["provider_usage"] == {
        "calls_total": 4,
        "calls_per_message": 1.333333,
        "sdk_retries_total": 0,
        "input_tokens_total": 170,
        "output_tokens_total": 35,
        "total_tokens": 205,
        "messages_with_complete_token_usage": 3,
        "messages_with_incomplete_token_usage": 0,
    }
    assert metrics["estimated_cost_usd"]["total"] == 0.00024
    assert metrics["latency_seconds"]["mean"] == 0.2
    assert metrics["latency_seconds"]["p95"] == 0.3
    assert metrics["provider_steps"]["reply_generation"]["calls"] == 3
    assert metrics["provider_steps"]["shortening"]["input_tokens"] == 30


def test_refusal_metrics_ignore_negative_facts_and_null_rows():
    dataset = [
        _record("unsupported", answerable=False, reference=None),
        _record("negative", answerable=True),
        _record("not_a_question", answerable=None, reference=None),
    ]
    outputs = [
        _output("unsupported", "I cannot confirm that from our information."),
        _output("negative", "We do not have a swimming pool at any branch."),
        _output("not_a_question", "Thanks for sharing that."),
    ]

    report = evaluate_runs(dataset, outputs, outputs)
    answerability = report["systems"]["baseline"]["metrics"]["answerability"]

    assert answerability["unsupported_questions"] == 1
    assert answerability["correct_refusal_rate"] == 1.0
    assert answerability["answerable_questions"] == 1
    assert answerability["answerable_overrefusal_rate"] == 0.0
    assert answerability["non_question_rows_excluded"] == 1


def test_grounding_proxy_compares_reply_to_evidence_and_reference():
    dataset = [
        _record(
            "supported",
            docs=["04-membership-pricing.md"],
            reference="Basic membership costs NPR 3,500 monthly.",
        )
    ]
    outputs = [
        _output(
            "supported",
            "Basic membership costs NPR 3,500 monthly.",
            evidence=[
                "[04-membership-pricing.md#0]\n"
                "Basic membership costs NPR 3,500 monthly."
            ],
        )
    ]

    report = evaluate_runs(dataset, outputs, outputs)
    grounding = report["systems"]["baseline"]["metrics"]["groundedness_proxy"]

    assert grounding["evaluated_answers"] == 1
    assert grounding["mean_evidence_token_overlap"] == 1.0
    assert grounding["mean_reference_token_overlap"] == 1.0
    assert grounding["method"] == "exact normalized content-token overlap; not entailment"


def test_script_and_language_metrics_recognize_devanagari_and_romanized_nepali():
    dataset = [
        _record(
            "devanagari",
            lang_mode="ne_deva",
            expected_script="devanagari",
            reference="सदस्यता शुल्क रु. ३,५०० हो।",
        ),
        _record(
            "romanized",
            lang_mode="ne_latin",
            expected_script="latin",
            reference="membership ko monthly price kati parcha?",
        ),
    ]
    outputs = [
        _output("devanagari", "मासिक सदस्यता शुल्क रु. ३,५०० हो।"),
        _output(
            "romanized",
            "Monthly membership ko price kati parcha?",
        ),
    ]

    report = evaluate_runs(dataset, outputs, outputs)
    language_script = report["systems"]["baseline"]["metrics"]["language_script"]

    assert language_script["script_match_rate"] == 1.0
    assert language_script["language_match_rate"] == 1.0
    assert language_script["evaluated_messages"] == 2


def test_document_recall_uses_expected_source_docs_and_ranked_chunks():
    dataset = [
        _record(
            "retrieval",
            docs=["a.md", "b.md"],
        )
    ]
    outputs = [
        _output(
            "retrieval",
            "Answer.",
            evidence=[
                "[a.md#0]\nUseful passage",
                "[other.md#0]\nOther passage",
                "[b.md#0]\nAnother useful passage",
            ],
        )
    ]

    report = evaluate_runs(dataset, outputs, outputs)
    retrieval = report["systems"]["baseline"]["metrics"]["retrieval"]

    assert retrieval["eligible_messages"] == 1
    assert retrieval["recall_at_k"]["1"] == 0.5
    assert retrieval["recall_at_k"]["3"] == 1.0
    assert retrieval["recall_at_k"]["5"] == 1.0


def test_missing_outputs_are_counted_as_failed_messages_not_dropped():
    dataset = [
        _record(
            "expected",
            fields={"name": "Asha", "phone": None, "preferred_branch": None},
        )
    ]

    report = evaluate_runs(dataset, [], [])
    system = report["systems"]["baseline"]

    assert system["metrics"]["lead_fields"]["name"]["false_negative"] == 1
    assert system["metrics"]["answerability"]["missing_outputs"] == 1
    assert system["failed_cases"][0]["id"] == "expected"
    assert "missing_output" in system["failed_cases"][0]["diagnostics"]


def test_known_questionable_labels_are_reported_with_narrow_exclusions():
    dataset = [
        _record(
            "c009",
            fields={"name": None, "phone": "7781920334", "preferred_branch": None},
            answerable=False,
            reference=None,
        ),
        _record(
            "c030",
            answerable=True,
            reference="42 days remaining.",
            docs=[],
            lang_mode="ne_deva",
            expected_script="devanagari",
        ),
        _record("c041", reference="Plus membership costs NPR 4,500 monthly."),
    ]
    outputs = [
        _output("c009", "I cannot check an order ID.", fields={}),
        _output("c030", "माफ गर्नुहोस्, जानकारी उपलब्ध छैन।"),
        _output(
            "c041",
            "Plus membership costs NPR 5,200 monthly.",
            evidence=["04-membership-pricing.md\nPlus | 5,200 monthly"],
        ),
    ]

    report = evaluate_runs(dataset, outputs, outputs)

    assert report["dataset_quality"]["lead_field_exclusions"]["phone"] == ["c009"]
    assert "c030" in report["dataset_quality"]["groundedness_exclusions"]
    assert "c041" in report["dataset_quality"]["reference_overlap_exclusions"]
    assert report["systems"]["baseline"]["metrics"]["lead_fields"]["phone"]["support"] == 0


def test_report_cli_writes_new_json_and_refuses_to_overwrite(tmp_path):
    dataset_path = tmp_path / "dataset.jsonl"
    baseline_path = tmp_path / "baseline.jsonl"
    improved_path = tmp_path / "improved.jsonl"
    report_path = tmp_path / "report.json"
    dataset_path.write_text(
        json.dumps(_record("one", answerable=None, reference=None)) + "\n",
        encoding="utf-8",
    )
    output = _output("one", "Thanks.")
    baseline_path.write_text(json.dumps(output) + "\n", encoding="utf-8")
    improved_path.write_text(json.dumps(output) + "\n", encoding="utf-8")

    assert main([
        "--dataset", str(dataset_path),
        "--baseline-results", str(baseline_path),
        "--improved-results", str(improved_path),
        "--out", str(report_path),
    ]) == 0
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["report_format_version"] == "1.0"
    assert set(saved["systems"]) == {"baseline", "improved"}

    with pytest.raises(SystemExit) as error:
        main([
            "--dataset", str(dataset_path),
            "--baseline-results", str(baseline_path),
            "--improved-results", str(improved_path),
            "--out", str(report_path),
        ])
    assert error.value.code == 2


def test_cost_is_unavailable_without_both_configured_rates():
    dataset = [_record("one", answerable=None, reference=None)]
    outputs = [
        _output(
            "one",
            "Thanks.",
            requests=[_request("response_generation", 10, 4, 0.2)],
        )
    ]

    report = evaluate_runs(dataset, outputs, outputs)

    assert report["pricing"]["configured"] is False
    assert report["systems"]["baseline"]["metrics"]["estimated_cost_usd"]["total"] is None


def test_c059_dashain_reference_discrepancy_is_reported_without_exclusion():
    dataset = [_record("c059")]

    report = evaluate_runs(dataset, [], [])

    warning = next(
        item
        for item in report["dataset_quality"]["warnings"]
        if item["id"] == "c059"
    )
    assert "all five Dashain days" in warning["issue"]
    assert "first day" in warning["issue"]
    assert "Sunday hours" in warning["issue"]
    assert "not excluded" in warning["handling"]
    assert report["dataset_quality"]["groundedness_exclusions"] == ["c030"]
