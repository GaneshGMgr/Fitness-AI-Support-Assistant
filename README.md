# Pulse Fitness AI Support Assistant

A multilingual customer-support assistant for Pulse Fitness Nepal. It answers customer questions using a local knowledge base and captures lead details in English, Nepali (Devanagari), Romanized Nepali, and mixed-language messages.

The system uses local lead extraction and hybrid retrieval, with one Gemini API request per inbound message to generate the reply.

**Before reviewing:** Please read [`NOTES.md`](NOTES.md) for the main design decisions, evaluation results, limitations, and what I would improve with more time.

## AI Tool Disclosure

AI tools, including ChatGPT, Gemini, and Claude, were used during development to assist with code suggestions, debugging, documentation, and reviewing implementation choices. The developer reviewed the implementation, tests, evaluation results, and final technical decisions.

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
├── kb/                         # Knowledge-base documents used for grounded answers
├── tests/                      # Automated tests for chatbot, retrieval, and API
├── results/                    # Saved baseline and improved evaluation outputs
├── static/                     # Frontend HTML, CSS, and JavaScript files
├── scripts/                    # Frontend asset/vendor scripts
├── baseline.py                 # Original baseline implementation
├── baseline_gemini_adapter.py  # Gemini adapter for baseline evaluation
├── chatbot.py                  # Improved multilingual chatbot
├── chatbot_eval_runner.py      # Runs improved chatbot evaluation
├── retrieval.py                # Hybrid BM25 and character TF-IDF retrieval
├── retrieval_eval.py            # Offline retrieval evaluation
├── evaluate.py                 # Compares baseline and improved results
├── rate_limiter.py              # Controls Gemini request frequency
├── api.py                       # FastAPI backend for the optional web chat
├── conversations.jsonl         # Labeled evaluation dataset
├── business_profile.json       # Business details and lead-field configuration
├── README.md                   # Setup and usage instructions
├── NOTES.md                    # Design decisions, evaluation, and limitations
├── pyproject.toml               # Project metadata and dependencies
├── requirements.txt             # Python dependencies
├── uv.lock                      # Locked dependency versions
├── package.json                 # Frontend package configuration
└── package-lock.json            # Locked frontend dependencies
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

When the initial search scores are low, an additional candidate check examines the top five RRF results. A candidate needs at least two matching concepts and at least 50% concept coverage; its normalized BM25 score multiplied by that coverage is then compared with the calibrated threshold.

The ranking index combines each document title with its chunk text. For membership-pricing queries, it adds `plan` and `comparison` ranking terms. This is separate from query aliases such as the Nepali alias `महिनाको` → `महिना`.

The retrieval evaluator reports document-level Recall@3 and Recall@5, Precision@3 and Precision@5, abstention rates, and other retrieval diagnostics.

The threshold was selected using the supplied labeled dataset, not a separate holdout set. See [NOTES.md](NOTES.md) for evaluation limitations.

Run the tests:

```powershell
uv run python -m pytest
```

## Baseline and Improved Chatbot Evaluation

A unified one-command evaluation runner was not implemented within the available development time. I prioritised the chatbot implementation, local retrieval, lead extraction, and separate baseline-versus-improved evaluations. With more time, I would combine the existing scripts into a single command to make the complete evaluation workflow easier to reproduce.

The current workflow uses two provider-backed batch runs followed by an offline comparison. This does not fully meet the take-home's one-command evaluation-harness requirement. `retrieval_eval.py` runs retrieval evaluation independently without making Gemini API calls.

**Evaluation limitation:** The committed chatbot comparison predates the latest retrieval changes. The improved chatbot has not been rerun with Gemini since those changes, so the committed results do not measure the latest retrieval implementation.

### Committed evaluation outputs

- `results/baseline_gemini_eval.jsonl` — saved baseline chatbot responses
- `results/chatbot_gemini_eval.jsonl` — saved improved chatbot responses
- `results/evaluation_report_reproduced.json` — saved baseline-versus-improved comparison report

### Reproduce the committed comparison (offline)

The following command compares the existing saved outputs without making Gemini API requests:

```powershell
uv run python evaluate.py `
  --dataset conversations.jsonl `
  --baseline-results results/baseline_gemini_eval.jsonl `
  --improved-results results/chatbot_gemini_eval.jsonl `
  --out results/evaluation_report_offline.json `
  --input-usd-per-million 0.30 `
  --output-usd-per-million 2.50
```

The report is written to `results/evaluation_report_offline.json`, so the existing committed report is not overwritten. The cost calculation uses the specified example API pricing rates.

### Run fresh chatbot evaluations (Gemini API required)

To generate new baseline and improved chatbot outputs, run:

```powershell
uv run python baseline_gemini_adapter.py --out results/baseline_gemini_rerun.jsonl
```

```powershell
uv run python chatbot_eval_runner.py --dataset conversations.jsonl --out results/chatbot_gemini_rerun.jsonl
```

Both commands require Gemini API access and use the same evaluation dataset.

After both runs finish, compare the newly generated outputs:

```powershell
uv run python evaluate.py `
  --dataset conversations.jsonl `
  --baseline-results results/baseline_gemini_rerun.jsonl `
  --improved-results results/chatbot_gemini_rerun.jsonl `
  --out results/evaluation_report_rerun.json `
  --input-usd-per-million 0.30 `
  --output-usd-per-million 2.50
```

Use new output filenames for each rerun because the evaluation scripts do not overwrite existing files.

### Smoke testing and resuming runs

To test a small number of messages first, use `--limit` with new output files:

```powershell
uv run python baseline_gemini_adapter.py --limit 3 --out results/baseline_smoke.jsonl

uv run python chatbot_eval_runner.py --limit 1 --out results/chatbot_smoke.jsonl
```

The batch runners save each successful message immediately. They do not overwrite existing output files unless `--resume` is specified.

If a run is interrupted, use `--resume` to continue. Previously successful message IDs are skipped, while failed messages can be retried.

## Metrics and cost

The evaluator reports per-field lead precision, recall, and F1; groundedness and refusal metrics; language and script matching; retrieval recall; provider usage; latency; and estimated cost. See [NOTES.md](NOTES.md) for the detailed methodology, limitations, and dataset-label disagreements.

### Configure token prices

The evaluator does not assume a default price. Set both rates to calculate estimated cost:

```powershell
$env:GEMINI_INPUT_USD_PER_1M_TOKENS = "..."
$env:GEMINI_OUTPUT_USD_PER_1M_TOKENS = "..."
```

You can also pass the rates using `--input-usd-per-million` and `--output-usd-per-million`.

Without both rates, token usage is still reported, but estimated cost is `null`.

## Optional web chat prototype

The take-home does not require a UI or server. The optional prototype files are present in the local working tree but are not tracked as part of the take-home files. If those local files are available, start the app with:

```powershell
uv run uvicorn api:app --reload
```

Open `http://127.0.0.1:8000`. The browser sends each message to the FastAPI
backend, which calls the existing `Chatbot` class. Conversation history and
captured lead fields stay in the current browser tab and are sent with each
turn; they are not saved to a database. Keep `GEMINI_API_KEY` in the backend
environment or `.env` file. It is never sent to the browser.

The chatbot tests use test doubles and do not call Gemini. Run them with:

```powershell
uv run python -m pytest -q
```

The layout adapts for phone, tablet, and desktop widths. The chat also supports
quick prompts, typing feedback, lead capture display, and retryable errors.
Assistant Markdown is rendered with `markdown-it` and sanitized with DOMPurify
before insertion. Its browser bundles are served locally. In the local
prototype workspace, refresh them with `npm ci` followed by `npm run vendor`;
these commands are not available in a clean take-home checkout.
