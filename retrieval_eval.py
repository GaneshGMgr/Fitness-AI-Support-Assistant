"""Measure local retrieval against the labeled conversation set."""

import json
from pathlib import Path

from retrieval import LocalRetriever


ROOT = Path(__file__).parent
CONVERSATIONS_PATH = ROOT / "conversations.jsonl"


def score_records(records, retriever):
    scored = {}
    for record in records:
        results = retriever.search(
            record["message"],
            top_k=len(retriever.chunks),
            min_signal_threshold=0,
        )
        scored[record["id"]] = {
            "bm25_signal": results[0]["bm25_signal"] if results else 0,
            "char_signal": results[0]["char_signal"] if results else 0,
            "candidate_signal": (
                results[0]["candidate_signal"] if results else 0
            ),
            "results": results,
        }
    return scored


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def _evaluate_subset(records, scored, threshold):
    answerable = [
        record
        for record in records
        if record["kb_answerable"] is True and record.get("kb_doc_ids")
    ]
    unsupported = [record for record in records if record["kb_answerable"] is False]
    answerable_without_doc_labels = [
        record["id"]
        for record in records
        if record["kb_answerable"] is True and not record.get("kb_doc_ids")
    ]
    recall_records = answerable

    def results_for(record):
        score = scored[record["id"]]
        if (
            score["bm25_signal"] < threshold
            and score["char_signal"] < threshold
            and score.get("candidate_signal", 0) < threshold
        ):
            return []
        return score["results"]

    def unique_document_ids(results):
        return list(dict.fromkeys(result["doc_id"] for result in results))

    def recall_at(k, deduplicate=False):
        recalls = []
        for record in recall_records:
            expected = set(record["kb_doc_ids"])
            results = results_for(record)
            retrieved = (
                unique_document_ids(results)[:k]
                if deduplicate
                else unique_document_ids(results[:k])
            )
            recalls.append(len(expected & set(retrieved)) / len(expected))
        return sum(recalls) / len(recalls) if recalls else None

    def precision_at(k):
        precisions = []
        for record in recall_records:
            expected = set(record["kb_doc_ids"])
            retrieved = unique_document_ids(results_for(record)[:k])
            precisions.append(len(expected & set(retrieved)) / k)
        return sum(precisions) / len(precisions) if precisions else None

    duplicate_chunk_counts = [
        len(results_for(record)[:5])
        - len(unique_document_ids(results_for(record)[:5]))
        for record in records
    ]
    abstained = {
        record["id"]: not results_for(record)
        for record in answerable + unsupported
    }

    return {
        "sample_count": len(records),
        "answerable_count": len(answerable),
        "answerable_label_count": sum(
            record["kb_answerable"] is True for record in records
        ),
        "unsupported_count": len(unsupported),
        "recall_labeled_count": len(recall_records),
        "answerable_without_doc_labels": answerable_without_doc_labels,
        "document_recall_at_3": recall_at(3),
        "document_recall_at_5": recall_at(5),
        "document_precision_at_3": precision_at(3),
        "document_precision_at_5": precision_at(5),
        "document_deduplicated_recall_at_3": recall_at(3, deduplicate=True),
        "document_deduplicated_recall_at_5": recall_at(5, deduplicate=True),
        "duplicate_chunk_top5_query_count": sum(
            duplicate_count > 0 for duplicate_count in duplicate_chunk_counts
        ),
        "duplicate_chunk_top5_slot_count": sum(duplicate_chunk_counts),
        "false_abstention_rate": _rate(
            sum(abstained[record["id"]] for record in answerable),
            len(answerable),
        ),
        "false_abstention_ids": [
            record["id"] for record in answerable if abstained[record["id"]]
        ],
        "unsupported_abstention_rate": _rate(
            sum(abstained[record["id"]] for record in unsupported),
            len(unsupported),
        ),
        "unsupported_candidate_rate": _rate(
            sum(not abstained[record["id"]] for record in unsupported),
            len(unsupported),
        ),
        "unsupported_accepted_ids": [
            record["id"] for record in unsupported if not abstained[record["id"]]
        ],
    }


def evaluate_records(records, scored, threshold):
    metrics = _evaluate_subset(records, scored, threshold)
    metrics["by_language"] = {
            language: _evaluate_subset(
                [record for record in records if record["lang_mode"] == language],
                scored,
                threshold,
            )
            for language in sorted({record["lang_mode"] for record in records})
    }
    return metrics


def select_threshold(records, scored):
    """Choose the lowest cutoff maximizing labeled balanced accuracy."""
    labeled = [
        record
        for record in records
        if (
            record["kb_answerable"] is False
            or (
                record["kb_answerable"] is True
                and record.get("kb_doc_ids")
            )
        )
    ]
    signals = sorted({
        max(scored[record["id"]]["bm25_signal"],
            scored[record["id"]]["char_signal"])
        for record in labeled
    })
    candidates = [0.0]
    candidates.extend((left + right) / 2 for left, right in zip(signals, signals[1:]))
    if signals and signals[-1] < 1:
        candidates.append((signals[-1] + 1) / 2)

    def balanced_accuracy(threshold):
        answerable = [
            record for record in labeled if record["kb_answerable"] is True
        ]
        unsupported = [
            record for record in labeled if record["kb_answerable"] is False
        ]
        answerable_recall = _rate(
            sum(
                max(scored[record["id"]]["bm25_signal"],
                    scored[record["id"]]["char_signal"]) >= threshold
                for record in answerable
            ),
            len(answerable),
        )
        unsupported_recall = _rate(
            sum(
                max(scored[record["id"]]["bm25_signal"],
                    scored[record["id"]]["char_signal"]) < threshold
                for record in unsupported
            ),
            len(unsupported),
        )
        return (answerable_recall + unsupported_recall) / 2

    return max(candidates, key=lambda threshold: (balanced_accuracy(threshold), -threshold))


def _format_rate(value):
    return "n/a" if value is None else f"{value:.1%}"


def main():
    records = [
        json.loads(line)
        for line in CONVERSATIONS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    retriever = LocalRetriever(ROOT / "kb", min_signal_threshold=0)
    scored = score_records(records, retriever)
    threshold = select_threshold(records, scored)
    metrics = evaluate_records(records, scored, threshold)

    print(f"Messages: {len(records)}")
    print(f"Selected minimum signal threshold: {threshold:.6f}")
    print("Selection objective: maximum balanced accuracy on true/false labels; ties choose the lower threshold.")
    print(
        "Signal rule: accept when normalized BM25 or character TF-IDF reaches "
        "the threshold, or when a top-five RRF candidate reaches it with at "
        "least two focused query-concept matches covering at least 50% of "
        "those concepts."
    )
    print(
        "The candidate-aware path uses the existing calibrated threshold; "
        "it does not alter threshold selection or treat retrieved evidence as "
        "proof that the query is answerable."
    )
    print(
        "Document Recall@k is macro source-document ID recall over answerable "
        "rows with non-empty kb_doc_ids. It does not measure fact-level "
        "groundedness."
    )
    print(
        "Document Precision@k counts distinct retrieved source-document IDs "
        "matching kb_doc_ids among the first k ranked chunks; missing slots "
        "count as non-relevant. Labels may omit supporting documents."
    )
    print()
    print(
        f"Overall (n={metrics['sample_count']}): "
        f"document Recall@3={_format_rate(metrics['document_recall_at_3'])}, "
        f"Recall@5={_format_rate(metrics['document_recall_at_5'])}, "
        f"Precision@3={_format_rate(metrics['document_precision_at_3'])}, "
        f"Precision@5={_format_rate(metrics['document_precision_at_5'])}, "
        f"false-abstention={_format_rate(metrics['false_abstention_rate'])} "
        f"({metrics['answerable_count']} answerable), "
        f"unsupported-abstention="
        f"{_format_rate(metrics['unsupported_abstention_rate'])} "
        f"({metrics['unsupported_count']} unsupported), "
        f"unsupported-candidate="
        f"{_format_rate(metrics['unsupported_candidate_rate'])}"
    )
    print(
        "Answerable labels without expected doc IDs (excluded from "
        f"answerability metrics): {metrics['answerable_without_doc_labels']}"
    )
    print(f"False-abstention IDs: {metrics['false_abstention_ids']}")
    print(f"Unsupported-query IDs with retrieved candidates: {metrics['unsupported_accepted_ids']}")
    print(
        "Top-five duplicate chunks: "
        f"{metrics['duplicate_chunk_top5_slot_count']} duplicate slots across "
        f"{metrics['duplicate_chunk_top5_query_count']} queries"
    )
    print(
        "Deduplication simulation only (ranking unchanged): "
        f"document Recall@3={_format_rate(metrics['document_deduplicated_recall_at_3'])}, "
        f"Recall@5={_format_rate(metrics['document_deduplicated_recall_at_5'])}"
    )
    print(f"Unlabeled/no-question messages (excluded from threshold objective): "
          f"{sum(record['kb_answerable'] is None for record in records)}")
    print()
    print("By language mode:")
    for language, group in metrics["by_language"].items():
        print(
            f"  {language} (n={group['sample_count']}): "
            f"document Recall@3={_format_rate(group['document_recall_at_3'])}, "
            f"Recall@5={_format_rate(group['document_recall_at_5'])}, "
            f"Precision@3={_format_rate(group['document_precision_at_3'])}, "
            f"Precision@5={_format_rate(group['document_precision_at_5'])}, "
            f"false-abstention={_format_rate(group['false_abstention_rate'])}, "
            f"unsupported-abstention="
            f"{_format_rate(group['unsupported_abstention_rate'])}"
        )
    print()
    print(
        "Caution: threshold selection and reported metrics use the same small "
        "labeled set; these are calibration results, not an unbiased holdout."
    )


if __name__ == "__main__":
    main()
