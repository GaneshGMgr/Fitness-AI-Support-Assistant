# Engineering Notes — Pulse Fitness Nepal

## 1. Approach and architecture

The improved chatbot uses a lightweight, single-request architecture to keep provider usage within the assignment's limit.

- **Lead extraction:** Deterministic local extraction captures customer names, validates phone numbers, and normalizes `preferred_branch` against the tenant's three allowed branches: Thamel, Baluwatar, and Jhamsikhel. It handles English, Romanized Nepali, Devanagari, mixed scripts, and common phone-number formatting.
- **Retrieval:** A local retriever combines BM25 and character-level TF-IDF signals, reciprocal-rank fusion (RRF), and source document/chunk IDs. It uses a calibrated threshold and a candidate-aware fallback for relevant low-signal queries. Retrieval can abstain rather than supply unsupported information.
- **Response generation:** One Gemini request generates a response using the retrieved knowledge-base evidence and conversation context. The prompt instructs the model to answer only from supplied evidence and to acknowledge unavailable information.
- **Provider usage:** SDK retries are disabled. The improved pipeline makes one configured provider request attempt per inbound message. Indexing is local and is not counted as an inbound-message request.

The original `baseline.py` was left unchanged. `baseline_gemini_adapter.py` adapts its provider interface for the same Gemini model used by the improved chatbot.

## 2. Evaluation results

Both systems were evaluated against the same 60 dataset messages. The saved end-to-end outputs were compared using `evaluate.py`.

| Metric | Baseline | Improved |
|---|---:|---:|
| Provider request attempts | 253 | 60 |
| Attempts per message | 4.22 | 1.00 |
| Total tokens | 100,045 | 55,324 |
| Mean latency | 24.80 s | 5.20 s |
| P95 latency | 35.35 s | 12.00 s |
| Name extraction F1 | 0.00 | 1.00 |
| Phone extraction F1 | 0.00 | 1.00 |
| Preferred-branch extraction F1 | 0.00 | 1.00 |
| Language match | 68.33% | 93.33% |
| Script match | 73.33% | 98.33% |
| Evidence-token overlap | 0.477 | 0.627 |

The improved system uses 76.3% fewer provider request attempts and satisfies the assignment's maximum of two attempts per inbound message. Its measured mean and P95 latency were also lower.

Estimated cost was **$0.0649 for the baseline** and **$0.0242 for the improved system**, approximately 62.6% lower. This estimate uses $0.30 per million input tokens and $2.50 per million output tokens. It is an illustrative paid-tier estimate, not a claim about actual free-tier billing.

The lead-field scores are from the corrected saved evaluation output. The Devanagari branch-extraction correction for message `c035` was applied offline to its deterministic lead fields; no additional Gemini request was made.

## 3. Retrieval evaluation

The separate offline retrieval evaluation uses the 60 labeled messages. The final candidate-aware retriever achieved:

- Document Recall@3: **75.8%**
- Document Recall@5: **76.7%**
- False-abstention rate on answerable retrieval examples: **2.5%** (1 of 40)
- Abstention on unsupported questions: **84.6%** (11 of 13)

Recall is measured against labeled source-document IDs, not individual facts. The candidate-aware fallback considers focused query-concept matches among the top-five RRF candidates. It does not prove that a question is answerable.

These retrieval figures come from the latest offline retriever evaluation. The saved end-to-end chatbot comparison predates the latest candidate-aware retrieval change; the full 60-message Gemini run was not repeated after that change.

## 4. Evaluation methodology and limitations

The evaluator aligns outputs by dataset record ID and reports lead-field precision/recall/F1, answerability and refusal diagnostics, language/script matching, token usage, request attempts, latency, and estimated cost.

Groundedness is measured using normalized content-token overlap with retrieved evidence and reference answers. This is a lexical proxy, not an entailment test or proof of factual correctness. Language and script matching use deterministic heuristics. Refusal classification also uses phrase and pattern matching; it is not a semantic model judge. No model-as-judge evaluation was used.

Manual inspection found dataset inconsistencies:

- `c030` is labeled answerable and has a reference answer containing account-specific membership information, but that information is absent from the supplied knowledge base. It should be treated as unsupported.
- `c041` has a reference price that conflicts with the knowledge base's Plus plan price.
- `c059` has a reference claiming all five Dashain days are closed, while the knowledge base specifies that only the first day is closed.

Manual inspection also identified answerable questions `c016` and `c039` that the saved improved chatbot run refused because relevant evidence was not retrieved. The latest candidate-aware retrieval change was tested offline and recovers their expected source documents, but its effect on generated answers has not been verified with another Gemini run.

The threshold and fallback were evaluated on the supplied small labeled dataset, not an independent holdout set. Results should therefore be treated as take-home benchmark measurements rather than production guarantees.

## 5. Reproduction

Run the test suite:

```powershell
uv run python -m pytest -q
```

Run the offline retrieval evaluation:

```powershell
uv run python retrieval_eval.py
```

Run the offline baseline-versus-improved comparison using the saved outputs:

```powershell
uv run python evaluate.py --dataset conversations.jsonl --baseline-results results\baseline_gemini_eval.jsonl --improved-results results\chatbot_gemini_eval_after_branch_fix.jsonl --out results\evaluation_report_reproduced.json --input-usd-per-million 0.30 --output-usd-per-million 2.50
```

The comparison command reads saved outputs and does not call Gemini. Reproducing the chatbot outputs requires a configured Gemini API key and running the respective batch runners.