# Engineering Notes — Pulse Fitness Nepal

## 1. Approach and architecture

The improved chatbot uses a lightweight, single-request architecture to keep provider usage within the assignment's limit.

- **Lead extraction:** The system extracts customer names, validates phone numbers, and matches `preferred_branch` against the tenant's three allowed branches: Thamel, Baluwatar, and Jhamsikhel. It supports English, Romanized Nepali, Devanagari, mixed languages and scripts, and common phone-number formats.

- **Retrieval:** The system searches the local knowledge base using BM25 and character-level TF-IDF. It combines their results using reciprocal-rank fusion (RRF) and keeps track of the source document and chunk IDs. It uses a calibrated threshold and an additional check for promising results with low scores. If it cannot find enough relevant evidence, it can refuse to answer rather than provide unsupported information.

- **Response generation:** The system uses one Gemini request to generate each response. It provides the retrieved knowledge-base information and conversation context to the model. The prompt tells the model to answer only from the provided information and to say when an answer is not available.

- **Provider usage:** The chatbot sends one request to Gemini to generate a reply for each incoming customer message. Automatic retries are disabled, so the SDK does not automatically send another request if the first one fails. The knowledge base is processed and indexed locally, without calling Gemini, so this work does not count towards the provider request limit.

The original `baseline.py` was left unchanged. `baseline_gemini_adapter.py` adapts its provider interface for the same Gemini model used by the improved chatbot.

## 2. Evaluation results

Both systems were evaluated against the same 60 dataset messages. The saved end-to-end outputs were compared using `evaluate.py`.

| Metric | Baseline | Improved |
| :--- | ---: | ---: |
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

The estimated cost was $0.0649 for the baseline and $0.0242 for the improved system, which is approximately 62.6% lower. The calculation uses rates of $0.30 per million input tokens and $2.50 per million output tokens. These are example rates for a paid plan, not actual charges from the free tier.

The saved improved-system results include a manual correction to the extracted branch for message `c035`. The correction was made locally and did not require another Gemini request. Therefore, the reported lead-extraction scores include this correction and should not be interpreted as measurements from an entirely unmodified evaluation run.

## 3. Retrieval evaluation

The retrieval system was tested separately using the 60 labeled messages. The latest version of the retriever, which also checks promising search results with low scores, achieved:

- Document Recall@3: **75.8%**
- Document Recall@5: **76.7%**
- False-abstention rate on answerable questions: **2.5%** (1 out of 40)
- Abstention rate on unsupported questions: **84.6%** (11 out of 13)

Recall is calculated using the labeled source-document IDs, not individual facts. When the initial search scores are low, the system checks the top five RRF results for matches with important concepts in the question. This extra check helps find relevant documents, but it does not guarantee that the question can be answered from the knowledge base.

These results are from the latest offline retrieval test. However, the saved comparison between the baseline and improved chatbot was run before the latest retrieval change. The improved chatbot has not been rerun with Gemini across all 60 messages after this change. Therefore, the saved end-to-end comparison does not measure the latest retrieval implementation.

The manual review also found two answerable questions, `c016` and `c039`, that the improved chatbot refused to answer because it did not retrieve the relevant information. The latest retrieval update successfully found the expected source documents for both questions in the offline retrieval test. However, we have not run the chatbot with Gemini again to check whether this improves the final answers.

## 4. Evaluation methodology and limitations

The evaluator matches the chatbot outputs using each message's dataset ID. It reports lead-field precision, recall and F1 scores, answerability and refusal results, language and script matching, token usage, provider request attempts, latency, and estimated cost.

Groundedness is measured by checking how much the words in the chatbot's answer overlap with the retrieved evidence and reference answer. This is a word-based comparison, not a test of whether the answer actually follows from the evidence or is factually correct. Language and script matching are checked using predefined rules. Refusals are also identified using specific words and patterns rather than a model that understands the meaning of each response. No model-as-judge evaluation was used.

A manual review found some inconsistencies in the dataset:

- `c030` is marked as answerable, and its reference answer includes membership information specific to a customer account. However, this information is not available in the supplied knowledge base, so the question should be treated as unsupported.
- `c041` has a reference price that does not match the Plus plan price in the knowledge base.
- `c059` has a reference answer saying that all five Dashain days are closed, while the knowledge base says that only the first day is closed.

The retrieval threshold and fallback were tested using the supplied small labeled dataset, not a separate set of test data. Therefore, these results show how the system performed on this take-home dataset and should not be treated as a guarantee of production performance.

The approach can fail when a customer uses wording or concepts that do not match the knowledge-base chunks, even when the answer exists in the knowledge base. It can also retrieve relevant documents without finding enough information to answer every part of a question. The current lexical groundedness metric cannot reliably detect these cases.

The evaluation workflow still requires separate commands for the baseline run, improved chatbot run, and offline comparison. A single command to orchestrate the complete evaluation was not implemented within the available time.

## 5. What I would improve with another week

With another week, I would:

- Build a single evaluation command that runs both systems and produces the comparison report.
- Validate retrieval changes using a separate test set rather than tuning and evaluating on the same small dataset.
- Rerun the improved chatbot after retrieval updates to measure their effect on final answers.
- Improve groundedness evaluation beyond lexical overlap so it can better detect unsupported claims and incomplete answers.
- Test more variations of Romanized Nepali, Devanagari, and mixed-language customer messages.

## 6. Reproduction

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
uv run python evaluate.py --dataset conversations.jsonl --baseline-results results\baseline_gemini_eval.jsonl --improved-results results\chatbot_gemini_eval.jsonl --out results\evaluation_report_reproduced.json --input-usd-per-million 0.30 --output-usd-per-million 2.50
```

The comparison command reads saved outputs and does not call Gemini. Reproducing the chatbot outputs requires a configured Gemini API key and running the respective batch runners.