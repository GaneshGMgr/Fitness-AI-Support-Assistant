# Pulse Fitness AI Support Assistant

A multilingual customer-support assistant for Pulse Fitness Nepal. It answers customer questions using a local knowledge base and captures lead details in English, Nepali (Devanagari), Romanized Nepali, and mixed-language messages.

The system uses local lead extraction and hybrid retrieval, with one Gemini request to generate each reply.

## Features

- **Multilingual support:** Handles English, Nepali, Romanized Nepali, and mixed-language messages.
- **Lead extraction:** Extracts customer names, validates phone numbers, and identifies preferred branches.
- **Hybrid retrieval:** Combines BM25 and character-level TF-IDF using Reciprocal Rank Fusion (RRF).
- **Grounded replies:** Provides retrieved knowledge-base information to Gemini and instructs it not to invent answers.
- **Safe responses:** Can refuse questions when the available information does not support an answer.
- **Low provider usage:** Uses one Gemini request per incoming customer message. Lead extraction and retrieval run locally.
- **Evaluation:** Compares the baseline and improved chatbot using lead extraction, answer quality, retrieval, language, latency, token usage, and estimated cost metrics.

## Project structure

```text
.
├── kb/                         # Knowledge-base documents
├── tests/                      # Automated tests
├── results/                    # Saved evaluation outputs
├── baseline.py                 # Original baseline implementation
├── baseline_gemini_adapter.py   # Gemini adapter for baseline
├── chatbot.py                  # Improved chatbot
├── chatbot_eval_runner.py      # Runs chatbot evaluation
├── retrieval.py                # Hybrid retrieval implementation
├── retrieval_eval.py            # Offline retrieval evaluation
├── evaluate.py                 # Baseline vs. improved comparison
├── rate_limiter.py              # Gemini request rate limiting
├── conversations.jsonl         # Labeled evaluation dataset
├── business_profile.json       # Business and lead-field configuration
├── README.md
├── NOTES.md
├── pyproject.toml
├── requirements.txt
└── uv.lock
```

## Requirements

- Python 3.10 or newer
- [uv](https://docs.astral.sh/uv/) for installing the locked dependencies
- A Gemini API key for chatbot responses and full provider evaluations

## Setup

Install the project dependencies:

```powershell
uv sync
```

Create your environment file:

```powershell
Copy-Item .env.example .env
```

Add your Gemini API key to `.env`:

```env
GEMINI_API_KEY=your_api_key_here
```

You can optionally set the model:

```env
GEMINI_MODEL=gemini-3.5-flash-lite
```

Never commit `.env` or expose your API key.

## How the chatbot works

Each incoming customer message follows this process:

1. **Lead extraction:** Python extracts customer names, checks phone numbers, and matches preferred branches against Thamel, Baluwatar, and Jhamsikhel. It supports common phone-number formats, Devanagari digits, and different language and script combinations.
2. **Retrieval:** The local retriever searches the knowledge base using BM25 and character-level TF-IDF. It combines the results using RRF and keeps the source document and chunk information.
3. **Evidence checking:** The retriever uses a calibrated threshold and an additional check for promising candidates with low scores. If it cannot find enough relevant evidence, the chatbot can abstain instead of relying on unsupported information.
4. **Response generation:** The chatbot sends the current message, conversation history, existing lead details, and retrieved evidence to Gemini in one request. The prompt instructs Gemini to answer only from the supplied evidence and match the customer's language and script.

Lead extraction and retrieval run locally. They do not require separate Gemini requests.

## Run the chatbot

To process one customer message:

```powershell
uv run python chatbot.py --message "How much is monthly membership?"
```

The output includes the reply, extracted lead fields, and usage information.

A successful response uses one provider HTTP request attempt. Automatic SDK retries are disabled, so a failed request does not silently create additional attempts. Input and output token counts are reported when the SDK provides usage information.

The default request interval is four seconds. You can change it using:

```env
GEMINI_MIN_REQUEST_INTERVAL_SECONDS=4
```

Set it to `0` only for local testing.

Missing credentials and Gemini API errors are reported. The chatbot does not automatically switch to another provider.

### Use the chatbot from Python

You can also use the chatbot directly:

```python
from chatbot import Chatbot

chatbot = Chatbot()

result = chatbot.process_message(
    message="How much is monthly membership?",
    history=[],
    existing_lead={}
)

print(result)
```

When using the Python API directly, make sure `GEMINI_API_KEY` is available in the process environment. You can load it from `.env` using `python-dotenv`'s `load_dotenv()`.

The returned conversation history includes the current customer and bot messages, so it can be passed into the next call.

## Retrieval evaluation

Run the offline retrieval evaluation:

```powershell
uv run python retrieval_eval.py
```

The retriever combines BM25 and character-level TF-IDF scores using RRF. Its threshold is selected using the labeled dataset to balance answerable and unsupported questions.

The current threshold is `0.284231`.

When the initial search scores are low, an additional candidate check examines the top five RRF results. It looks for important query concepts and requires at least two matching concepts, at least 50% concept coverage, and a BM25 signal above the calibrated threshold.

For membership-pricing questions, an auxiliary index uses the parent document heading to help rank relevant pricing chunks.

The retrieval evaluator reports document-level Recall@3 and Recall@5, Precision@3 and Precision@5, abstention rates, and other retrieval diagnostics.

**Important:** Retrieval confidence does not prove that the knowledge base contains the exact information requested. These thresholds were tested on the same small labeled dataset, not on a separate holdout set. Document-level retrieval metrics also do not prove that the final answer is factually correct.

Run the tests:

```powershell
uv run python -m pytest
```

## Baseline and improved chatbot evaluation

The project includes two batch runners:

- `baseline_gemini_adapter.py` runs the original baseline using Gemini.
- `chatbot_eval_runner.py` runs the improved chatbot.

Both use the same evaluation dataset.

### 1. Run the baseline

```powershell
uv run python baseline_gemini_adapter.py --out results/baseline_gemini_reproduced.jsonl
```

### 2. Run the improved chatbot

```powershell
uv run python chatbot_eval_runner.py --out results/chatbot_gemini_reproduced.jsonl
```

Both commands require Gemini API access.

### 3. Compare the results

After both runs finish, compare their saved outputs:

```powershell
uv run python evaluate.py `
  --baseline-results results/baseline_gemini_reproduced.jsonl `
  --improved-results results/chatbot_gemini_reproduced.jsonl `
  --out results/evaluation_report_reproduced.json
```

The comparison command is offline. It reads the saved JSONL outputs and does not make additional Gemini requests.

### Smoke testing and resuming runs

To test a small number of messages first, use `--limit` with separate output files:

```powershell
uv run python baseline_gemini_adapter.py --limit 3 --out results/baseline_smoke.jsonl

uv run python chatbot_eval_runner.py --limit 1 --out results/chatbot_smoke.jsonl
```

The batch runners save each successful message immediately. They do not overwrite existing output files unless `--resume` is specified.

If a run is interrupted, use `--resume` to continue. Previously successful message IDs are skipped, while failed messages can be retried.

## Evaluation metrics

The evaluator compares the two systems using:

- **Lead extraction:** Precision, recall, and F1 for name, phone, and preferred branch.
- **Answer quality:** Groundedness proxy and refusal results for unsupported questions.
- **Language and script:** Whether the reply matches the expected language and writing script.
- **Retrieval:** Document-level Recall@1, Recall@3, and Recall@5 where source-document labels are available.
- **Provider usage:** Request attempts and token usage.
- **Performance:** Mean and P95 response latency.
- **Estimated cost:** Total and per-message cost when input and output token prices are configured.

The report also includes per-message results, provider-step details, and diagnosed failures.

### Configure token prices

The evaluator does not assume a default price. Set both rates to calculate estimated cost:

```powershell
$env:GEMINI_INPUT_USD_PER_1M_TOKENS = "..."
$env:GEMINI_OUTPUT_USD_PER_1M_TOKENS = "..."
```

You can also pass the rates using `--input-usd-per-million` and `--output-usd-per-million`.

Without both rates, token usage is still reported, but estimated cost is `null`.

### Evaluation limitations

Groundedness is measured using normalized word overlap between the chatbot response, retrieved evidence, and reference answer. This is a lexical comparison, not a test of whether the answer logically follows from the evidence or is factually correct.

Language and script matching use predefined rules. Refusal detection also uses specific words and patterns rather than a model that understands the full meaning of each response. No LLM-as-judge is used.

These results should be treated as measurements on the supplied evaluation dataset, not as a guarantee of production performance.

## Dataset annotation issues

Manual review found several disagreements between the dataset labels and the knowledge base:

- **c009:** The dataset labels `7781920334` as a phone number, but the message identifies it as an order ID. It also fails the business profile's phone validation rules, so the extractor does not treat it as a lead phone.
- **c030:** The message is marked answerable, but its reference answer includes account-specific membership information that is not available in the knowledge base. It should be treated as unsupported.
- **c041:** The reference answer gives the Plus monthly price as NPR 4,500, while the knowledge base lists NPR 5,200. The knowledge base remains the source of truth.
- **c059:** The reference answer says all five Dashain days are closed, while the knowledge base says only the first day is closed and other public holidays follow Sunday hours.

The original conversation labels are not changed. These issues are reported so that disagreements with the reference answers can be reviewed rather than automatically treated as chatbot errors.

## Additional documentation

See [NOTES.md](NOTES.md) for the implementation decisions, evaluation results, limitations, and areas for future improvement.