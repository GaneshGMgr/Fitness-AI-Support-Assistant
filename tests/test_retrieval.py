import json
from pathlib import Path

import pytest

from retrieval import DEFAULT_MIN_SIGNAL_THRESHOLD, LocalRetriever


ROOT = Path(__file__).resolve().parents[1]
DATASET = {
    record["id"]: record
    for record in (
        json.loads(line)
        for line in (ROOT / "conversations.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    )
}


def test_search_abstains_when_both_retrieval_signals_are_below_threshold():
    retriever = LocalRetriever(ROOT / "kb")

    results = retriever.search(
        "unrelated query about quantum telescope warranties",
        min_signal_threshold=0.25,
    )

    assert results == []


def test_retriever_loads_all_knowledge_base_documents():
    retriever = LocalRetriever(ROOT / "kb")

    retrieved_doc_ids = {chunk["doc_id"] for chunk in retriever.chunks}
    expected_doc_ids = {path.name for path in (ROOT / "kb").glob("*.md")}

    assert len(expected_doc_ids) == 25
    assert retrieved_doc_ids == expected_doc_ids


def test_membership_price_table_stays_in_one_evidence_chunk():
    retriever = LocalRetriever(ROOT / "kb")

    pricing_chunk = next(
        chunk
        for chunk in retriever.chunks
        if chunk["doc_id"] == "04-membership-pricing.md"
        and "| Basic" in chunk["text"]
    )

    assert "| Plus" in pricing_chunk["text"]
    assert "| Premium" in pricing_chunk["text"]
    assert "3,500" in pricing_chunk["text"]


def test_nepali_membership_price_query_retrieves_table_and_branch_context():
    retriever = LocalRetriever(ROOT / "kb")
    query = (
        "\u0925\u092e\u0947\u0932 \u0936\u093e\u0916\u093e\u092e\u093e "
        "\u0967 \u092e\u0939\u093f\u0928\u093e\u0915\u094b, "
        "\u096c \u092e\u0939\u093f\u0928\u093e\u0915\u094b \u0930 "
        "\u0967\u0968 \u092e\u0939\u093f\u0928\u093e\u0915\u094b "
        "\u0938\u0926\u0938\u094d\u092f\u0924\u093e "
        "\u0936\u0941\u0932\u094d\u0915 \u0915\u0924\u093f \u091b?"
    )

    results = retriever.search(query, top_k=5)

    assert any(
        result["doc_id"] == "05-mulya-suchi-ne.md"
        and "## \u092f\u094b\u091c\u0928\u093e \u0930 "
        "\u0936\u0941\u0932\u094d\u0915" in result["text"]
        for result in results
    )
    assert any(
        result["doc_id"] == "05-mulya-suchi-ne.md"
        and "\u0924\u0940\u0928\u0948 \u0936\u093e\u0916\u093e\u092e\u093e "
        "\u092e\u0942\u0932\u094d\u092f \u090f\u0909\u091f\u0948 \u0939\u094b"
        in result["text"]
        for result in results
    )


@pytest.mark.parametrize(
    "query",
    [
        "Hi, how much is the monthly membership?",
        "What is the monthly membership price?",
        "How much does membership cost per month?",
        "membership kati parcha monthly?",
    ],
)
def test_broad_membership_price_query_retrieves_plan_price_table(query):
    retriever = LocalRetriever(ROOT / "kb")

    results = retriever.search(query, top_k=5)

    assert any(
        result["doc_id"] == "04-membership-pricing.md"
        and "| Basic" in result["text"]
        and "| Plus" in result["text"]
        and "| Premium" in result["text"]
        for result in results
    )


def test_search_preserves_ranked_candidates_and_component_scores():
    retriever = LocalRetriever(ROOT / "kb")

    results = retriever.search(
        "How much is monthly membership?",
        top_k=5,
        min_signal_threshold=0,
    )

    assert results
    assert "04-membership-pricing.md" in {result["doc_id"] for result in results}
    assert results[0]["score"] > 0
    assert results[0]["bm25_score"] > 0
    assert results[0]["char_score"] > 0


def test_common_romanized_query_terms_do_not_force_false_abstention():
    retriever = LocalRetriever(ROOT / "kb")

    results = retriever.search(
        "Jhamsikhel ma Premium kati parcha monthly?",
        top_k=5,
        min_signal_threshold=DEFAULT_MIN_SIGNAL_THRESHOLD,
    )

    assert results
    assert "04-membership-pricing.md" in {result["doc_id"] for result in results}


def test_devanagari_amenity_query_finds_english_only_evidence():
    retriever = LocalRetriever(ROOT / "kb")

    results = retriever.search(
        "\u0938\u094c\u0928\u093e \u0915\u0941\u0928 \u0936\u093e\u0916\u093e\u092e\u093e \u091b?",
        top_k=5,
        min_signal_threshold=0,
    )

    assert "19-amenities.md" in {result["doc_id"] for result in results}


@pytest.mark.parametrize(
    ("query", "expected_doc_id"),
    [
        ("How much is monthly membership?", "04-membership-pricing.md"),
        (
            "\u092e\u093e\u0938\u093f\u0915 \u0938\u0926\u0938\u094d\u092f\u0924\u093e "
            "\u0936\u0941\u0932\u094d\u0915 \u0915\u0924\u093f \u0939\u094b?",
            "05-mulya-suchi-ne.md",
        ),
        ("membership kati parcha monthly?", "04-membership-pricing.md"),
        ("What is the one-time registration fee?", "04-membership-pricing.md"),
        (
            "Jhamsikhel ma Premium kati parcha monthly?",
            "04-membership-pricing.md",
        ),
        ("What time does Thamel open on Sunday?", "03-opening-hours.md"),
    ],
)
def test_required_query_types_retrieve_expected_kb_document(query, expected_doc_id):
    retriever = LocalRetriever(ROOT / "kb", min_signal_threshold=0)

    results = retriever.search(query, top_k=5)

    assert expected_doc_id in {result["doc_id"] for result in results}


def test_unsupported_equipment_brand_query_abstains_at_calibrated_threshold():
    retriever = LocalRetriever(ROOT / "kb")

    results = retriever.search(
        "gym ma kun brand ko equipment chha? technogym ki life fitness?"
    )

    assert results == []


@pytest.mark.parametrize(
    ("query", "expected_doc_id"),
    [
        (
            "\u0906\u0907\u0924\u092c\u093e\u0930 \u092c\u093e\u0932\u0941"
            "\u0935\u093e\u091f\u093e\u0930 \u0936\u093e\u0916\u093e "
            "\u0916\u0941\u0932\u094d\u091b?",
            "06-samaya-ne.md",
        ),
        (
            "Dashain ma gym khulcha? "
            "\u092a\u0939\u093f\u0932\u094b \u0926\u093f\u0928 "
            "\u092c\u0928\u094d\u0926 \u0939\u0941\u0928\u094d\u091b "
            "\u092d\u0928\u0947\u0915\u094b \u0938\u0941\u0928\u0947\u0915\u094b "
            "\u0925\u093f\u090f\u0901",
            "03-opening-hours.md",
        ),
    ],
)
def test_supported_non_english_hours_queries_survive_abstention(
    query, expected_doc_id
):
    retriever = LocalRetriever(ROOT / "kb")

    results = retriever.search(query, top_k=5)

    assert expected_doc_id in {result["doc_id"] for result in results}


@pytest.mark.parametrize(
    ("record_id", "expected_doc_id"),
    [
        ("c001", "04-membership-pricing.md"),
        ("c002", "04-membership-pricing.md"),
        ("c004", "01-about.md"),
        ("c005", "19-amenities.md"),
        ("c018", "20-parking.md"),
        ("c021", "05-mulya-suchi-ne.md"),
        ("c023", "06-samaya-ne.md"),
        ("c025", "19-amenities.md"),
        ("c034", "19-amenities.md"),
        ("c041", "04-membership-pricing.md"),
        ("c044", "03-opening-hours.md"),
        ("c046", "19-amenities.md"),
        ("c051", "03-opening-hours.md"),
        ("c052", "09-group-classes.md"),
        ("c056", "04-membership-pricing.md"),
        ("c056", "09-group-classes.md"),
        ("c016", "24-referral-corporate.md"),
        ("c039", "21-age-health-policy.md"),
    ],
)
def test_dataset_queries_retrieve_expected_document_at_default_threshold(
    record_id, expected_doc_id
):
    retriever = LocalRetriever(ROOT / "kb")
    record = DATASET[record_id]

    assert record["kb_answerable"] is True
    assert expected_doc_id in record["kb_doc_ids"]
    results = retriever.search(record["message"], top_k=5)

    assert expected_doc_id in {result["doc_id"] for result in results}


@pytest.mark.parametrize("record_id", ["c012", "c049"])
def test_dataset_unsupported_queries_with_kb_vocabulary_abstain(record_id):
    retriever = LocalRetriever(ROOT / "kb")
    record = DATASET[record_id]

    assert record["kb_answerable"] is False
    assert record["kb_doc_ids"] == []

    assert retriever.search(record["message"], top_k=5) == []
