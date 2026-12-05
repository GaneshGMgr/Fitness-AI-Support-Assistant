import json
from pathlib import Path

from retrieval import DEFAULT_MIN_SIGNAL_THRESHOLD, LocalRetriever
from retrieval_eval import evaluate_records, score_records, select_threshold


ROOT = Path(__file__).resolve().parents[1]


def test_evaluator_reports_doc_recall_and_abstention_rates_separately():
    records = [
        {
            "id": "answerable",
            "lang_mode": "ne_latin",
            "kb_answerable": True,
            "kb_doc_ids": ["one.md", "two.md"],
        },
        {
            "id": "unsupported",
            "lang_mode": "mixed",
            "kb_answerable": False,
            "kb_doc_ids": [],
        },
    ]
    scored = {
        "answerable": {
            "bm25_signal": 0.8,
            "char_signal": 0.6,
            "results": [{"doc_id": "one.md"}, {"doc_id": "two.md"}],
        },
        "unsupported": {
            "bm25_signal": 0.1,
            "char_signal": 0.2,
            "results": [{"doc_id": "one.md"}],
        },
    }

    metrics = evaluate_records(records, scored, threshold=0.5)

    assert metrics["sample_count"] == 2
    assert metrics["by_language"]["ne_latin"]["sample_count"] == 1
    assert metrics["by_language"]["mixed"]["sample_count"] == 1
    assert metrics["document_recall_at_3"] == 1
    assert metrics["document_recall_at_5"] == 1
    assert abs(metrics["document_precision_at_3"] - (2 / 3)) < 1e-9
    assert abs(metrics["document_precision_at_5"] - (2 / 5)) < 1e-9
    assert metrics["false_abstention_rate"] == 0
    assert metrics["unsupported_abstention_rate"] == 1
    assert metrics["unsupported_candidate_rate"] == 0
    assert metrics["false_abstention_ids"] == []
    assert metrics["unsupported_accepted_ids"] == []
    assert metrics["by_language"]["ne_latin"]["false_abstention_rate"] == 0
    assert metrics["by_language"]["mixed"]["unsupported_abstention_rate"] == 1


def test_duplicate_chunks_and_document_deduplication_effect_are_reported():
    records = [
        {
            "id": "answerable",
            "lang_mode": "en",
            "kb_answerable": True,
            "kb_doc_ids": ["one.md", "two.md", "three.md"],
        }
    ]
    scored = {
        "answerable": {
            "bm25_signal": 0.8,
            "char_signal": 0.6,
            "results": [
                {"doc_id": "one.md"},
                {"doc_id": "one.md"},
                {"doc_id": "two.md"},
                {"doc_id": "three.md"},
            ],
        }
    }

    metrics = evaluate_records(records, scored, threshold=0.5)

    assert abs(metrics["document_recall_at_3"] - (2 / 3)) < 1e-9
    assert metrics["document_deduplicated_recall_at_3"] == 1
    assert metrics["document_deduplicated_recall_at_5"] == 1
    assert metrics["duplicate_chunk_top5_query_count"] == 1
    assert metrics["duplicate_chunk_top5_slot_count"] == 1


def test_threshold_selection_maximizes_balanced_accuracy_on_labeled_items():
    records = [
        {"id": "a1", "kb_answerable": True, "kb_doc_ids": ["one.md"]},
        {"id": "a2", "kb_answerable": True, "kb_doc_ids": ["two.md"]},
        {"id": "u1", "kb_answerable": False},
        {"id": "u2", "kb_answerable": False},
    ]
    scored = {
        "a1": {"bm25_signal": 0.7, "char_signal": 0.4, "results": []},
        "a2": {"bm25_signal": 0.8, "char_signal": 0.3, "results": []},
        "u1": {"bm25_signal": 0.1, "char_signal": 0.1, "results": []},
        "u2": {"bm25_signal": 0.2, "char_signal": 0.1, "results": []},
    }

    threshold = select_threshold(records, scored)

    assert abs(threshold - 0.45) < 1e-9


def test_candidate_signal_restores_supported_but_rejects_unsupported():
    records = [
        {
            "id": "supported",
            "lang_mode": "en",
            "kb_answerable": True,
            "kb_doc_ids": ["one.md"],
        },
        {
            "id": "unsupported",
            "lang_mode": "en",
            "kb_answerable": False,
            "kb_doc_ids": [],
        },
    ]
    scored = {
        "supported": {
            "bm25_signal": 0.1,
            "char_signal": 0.1,
            "candidate_signal": 0.6,
            "results": [{"doc_id": "one.md"}],
        },
        "unsupported": {
            "bm25_signal": 0.1,
            "char_signal": 0.1,
            "candidate_signal": 0.1,
            "results": [{"doc_id": "other.md"}],
        },
    }

    metrics = evaluate_records(records, scored, threshold=0.5)

    assert metrics["document_recall_at_3"] == 1
    assert metrics["false_abstention_rate"] == 0
    assert metrics["unsupported_abstention_rate"] == 1
    assert metrics["unsupported_candidate_rate"] == 0


def test_answerable_labels_without_source_docs_are_excluded_and_reported():
    records = [
        {
            "id": "valid",
            "lang_mode": "en",
            "kb_answerable": True,
            "kb_doc_ids": ["one.md"],
        },
        {
            "id": "inconsistent",
            "lang_mode": "en",
            "kb_answerable": True,
            "kb_doc_ids": [],
        },
        {
            "id": "unsupported",
            "lang_mode": "en",
            "kb_answerable": False,
            "kb_doc_ids": [],
        },
    ]
    scored = {
        "valid": {
            "bm25_signal": 0.8,
            "char_signal": 0.6,
            "results": [{"doc_id": "one.md"}],
        },
        "inconsistent": {
            "bm25_signal": 0.1,
            "char_signal": 0.1,
            "results": [],
        },
        "unsupported": {
            "bm25_signal": 0.1,
            "char_signal": 0.1,
            "results": [],
        },
    }

    metrics = evaluate_records(records, scored, threshold=0.5)

    assert metrics["answerable_count"] == 1
    assert metrics["false_abstention_rate"] == 0
    assert metrics["answerable_without_doc_labels"] == ["inconsistent"]


def test_default_cutoff_matches_full_dataset_calibration():
    records = [
        json.loads(line)
        for line in (ROOT / "conversations.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    scored = score_records(records, LocalRetriever(ROOT / "kb", 0))

    assert select_threshold(records, scored) == DEFAULT_MIN_SIGNAL_THRESHOLD
