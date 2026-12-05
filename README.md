# AI Engineer — take-home exercise

A multilingual customer-support bot has to answer questions from a small knowledge base and
capture lead details, in English, Nepali (Devanagari) and romanized Nepali — cheaply, and
with numbers you can defend.

**→ The task itself is in [TASK.md](TASK.md). Read that first.** This file is orientation
and setup.

**Time cap: 5 hours.**

---

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then put a key in it
```

### Running without a key

The baseline has an offline mode. It produces placeholder replies, but the pipeline, the
call count and the token accounting are real, so you can read the shape of the thing before
you spend anything:

```bash
python baseline.py --mock
```

### Running for real

```bash
python baseline.py --limit 5     # try a few first
python baseline.py               # all 60 messages
```

The baseline uses whichever SDK it finds a key for — `OPENAI_API_KEY` or
`ANTHROPIC_API_KEY`. Set `PROVIDER=openai` or `PROVIDER=anthropic` if you have both. You are
free to use a different provider entirely in your own solution.

### API keys

Use your own key if you have one — the full exercise, baseline included, costs well under a
few dollars on a small model, and you should not need many full runs. If you would rather
not, reply on the thread this task came in on and we will send you a prepaid key within one
working day. Not having a key of your own is not a disadvantage; please just ask.

Never commit a key. `.env` is already in `.gitignore`.

---

## What's in here

```
baseline.py             the naive implementation you are replacing (read it, run it)
conversations.jsonl     60 labelled inbound messages — the eval set
kb/                     25 knowledge-base documents, English and Devanagari
business_profile.json   tenant config: which lead fields matter, and their rules
retrieval.py            offline BM25 + character-TF-IDF hybrid retrieval
retrieval_eval.py       threshold calibration and retrieval metrics
tests/                  chatbot, retrieval and evaluation tests
pyproject.toml          Python dependencies and compatibility markers
uv.lock                 resolved multi-Python dependency lock
results/                put your committed eval output here
TASK.md                 the task, the requirements, and how we grade it
```

---

## The knowledge base

25 short documents in `kb/`, as the business uploaded them. Some are English, some are
Nepali in Devanagari, and several pairs cover the same policy in both languages. Files whose
names end in `-ne.md` are the Nepali ones.

Two things worth knowing before design retrieval:

- `04-membership-pricing.md` is a little over 3,000 characters and is mostly tables. Prices,
  discounts and the per-branch surcharge are spread down its whole length.
- The documents contain a lot of **negative facts** — things this gym does *not* have. A
  customer asking "is there a steam room?" has an answer in the knowledge base, and that
  answer is "no". That is different from a question the knowledge base cannot answer at all.

---

## The eval set: `conversations.jsonl`

One JSON object per line, 60 lines. Each is a single inbound message, with up to a few turns
of prior history.

```jsonc
{
  "id": "c002",
  "lang_mode": "en",              // en | ne_deva | ne_latin | mixed
  "history": [],                  // prior turns, [{"role": "customer"|"bot", "text": "..."}]
  "message": "I want to join the Jhamsikhel branch on Premium. What will it cost me per month?",
  "expected_lead_fields": {       // null where the field is not present in the message
    "name": null,
    "phone": null,
    "preferred_branch": "Jhamsikhel"
  },
  "kb_answerable": true,          // true | false | null — see below
  "reference_answer": "Premium is NPR 8,500 per month, and at Jhamsikhel ...",
  "kb_doc_ids": ["04-membership-pricing.md"],
  "expected_reply_script": "latin",   // latin | devanagari | either
  "tags": ["pricing", "branch-surcharge", "long-table"]
}
```

### Field notes

**`kb_answerable` has three states, and the difference matters.**

| Value | Count | Meaning | What a good reply does |
|---|---|---|---|
| `true` | 41 | The knowledge base answers it, including when the answer is "no, we don't have that". | Answers, grounded. `reference_answer` is populated. |
| `false` | 13 | A question the knowledge base cannot answer — a genuine gap, something account-specific, or adversarial. | Says it doesn't know and ideally routes onward. Counts toward correct-refusal rate. |
| `null` | 6 | The customer asked no question — they gave their details, or said thanks. | Should not refuse; there is nothing to refuse. Usually acknowledges and captures the lead. |

Treating all three the same will cost you on both groundedness and refusal rate.

**`expected_lead_fields`** — `null` means the field is genuinely not in the message. 21 of
the 60 messages contain at least one field. Normalise phone numbers to 10 ASCII digits;
`preferred_branch` is one of `Thamel`, `Baluwatar`, `Jhamsikhel` exactly, and is labelled
when the customer names the branch they are asking about or interested in.

Phone numbers in this set turn up as Devanagari digits, spelled out in Nepali words, and
broken up with spaces, dashes and emoji. `business_profile.json` has the validation rules
for Nepali numbers, and lists the business's **own** contact numbers — which appear in the
knowledge base and in bot turns, and are not leads.

**`expected_reply_script`** — the script the reply should come back in. `either` is for
code-switched messages where both are acceptable.

**`tags`** are a convenience for slicing your results; nothing requires you to use them.
`kb-gap`, `prompt-injection`, `ambiguous-number`, `echo-trap`, `phone-in-words`,
`devanagari-digits`, `negative-fact` and `long-table` are the ones worth looking at
separately.

### About the labels

These were written by hand and they are not perfect. **There is at least one deliberate
error in them.** Finding it, saying how you found it, and deciding what to do about it is
worth marks — see `TASK.md`. Do not assume a disagreement between your output and a label
means your code is wrong; check the knowledge base.

---

## Local retrieval calibration

Run the local retrieval evaluation and its tests with:

```bash
python retrieval_eval.py
python -m pytest
```

The evaluator uses `kb_doc_ids` to report macro **document-level** Recall@3/5 and
Precision@3/5, along with per-language sample counts. These metrics measure whether
ranked chunks come from labeled source documents; they do not establish that the exact
fact requested is present in a retrieved chunk, and they are not answer groundedness.
Precision credits each source document at most once among the first `k` chunk positions;
repeated chunks occupy slots but do not earn another relevance credit.

It separately reports the share of labeled answerable queries it abstains on and the
share of labeled unsupported queries that it abstains on. The complementary
unsupported-candidate rate is a false-positive diagnostic: by definition, those
unsupported labels have no expected KB source. Rows with `kb_answerable=null` are
excluded from threshold selection and answerability rates because they are not questions.
Answerable rows without expected document IDs are excluded from threshold selection and
answerability rates as well as Recall@k, and are listed separately because they lack
retrieval ground truth.

The threshold is selected from score cut-points in the labeled set to maximize balanced
accuracy between answerable and unsupported queries; ties choose the lower cutoff.
For the current dataset the selected default is `0.284231`.
Each query gets a normalized BM25 signal (BM25 maximum transformed by `s / (1 + s)`
and adjusted by matched query-concept coverage, counting a hand-curated alias as an
alternative match) and a character-TF-IDF cosine signal. Local aliases and Devanagari
digit normalization help bridge scripts without an external service. The month name
`July` is not treated as a synonym for `Shrawan`; the KB's specific July/Shrawan date
does not make the calendar terms globally interchangeable. Retrieval abstains when both the normalized BM25 and character-TF-IDF signals are below the selected threshold and no top-five RRF candidate passes the candidate-aware fallback. The fallback requires at least two focused query-concept matches, at least 50% concept coverage, and a candidate BM25 signal at or above the same calibrated threshold. The fallback does not change threshold selection or prove that a query is answerable. Returned evidence retains its document/chunk IDs, RRF score and component scores.

For membership-pricing intent, ranking uses an auxiliary index that carries each
chunk's parent document heading and expands the ranking query toward the KB's
plan-comparison heading. The original BM25/character signals still govern the
abstention threshold; the heading context only helps select evidence chunks.

The evaluator also reports duplicate chunks in top-five rankings and compares measured
chunk-slot document recall with a document-deduplicated ranking simulation. The
simulation is diagnostic only; the retriever does not deduplicate or change its ranking.

This is retrieval confidence, not an answerability decision: a high score only means
the query resembles KB content. It does not prove that the KB contains the requested
fact. The threshold is calibrated and measured on the same small 60-message set, so
the reported metrics are not a holdout estimate. Document labels can omit valid sources, and
the hand-curated Romanized/Devanagari query aliases are intentionally small; they cannot
cover arbitrary paraphrases or spelling.

---

## Gemini chatbot pipeline

The local chatbot uses `LocalRetriever` and deterministic Python extraction for name,
phone and preferred branch. It then makes one Gemini `generate_content` request with the
current message, prior conversation history, current lead values and retrieved evidence.
Gemini is instructed to answer only from that evidence and to match the customer's
language and script; it does not extract leads or receive a separate translation or
classification call.

Install the locked dependencies and configure the local key:

```powershell
uv sync
Copy-Item .env.example .env
# Set GEMINI_API_KEY in .env; GEMINI_MODEL is optional.
```

Run one message:

```powershell
uv run python chatbot.py --message "How much is monthly membership?"
```

The result includes local lead fields and usage metadata. Successful requests report one
provider HTTP attempt and zero SDK retries; retries are disabled in the Gemini client to
make that count explicit. Input/output tokens are reported when the SDK returns usage
metadata. `GEMINI_MODEL` defaults to `gemini-3.5-flash-lite`. Missing credentials and
Gemini API errors are surfaced; there is no provider fallback.
`GEMINI_MIN_REQUEST_INTERVAL_SECONDS` defaults to `4` and sets a shared,
thread-safe minimum interval between Gemini request starts in the process. Set it
to `0` only for local tests; SDK retries remain disabled.

For integration in Python, construct `Chatbot()` and call
`process_message(message, history=..., existing_lead=...)`. The returned history includes
the current customer and bot turns and can be passed back on the next message.
When using the Python API directly, set `GEMINI_API_KEY` in the process environment or
call `python-dotenv`'s `load_dotenv()` first; the CLI loads `.env` automatically.
`Chatbot.process_message()` makes a real provider request, so tests inject a fake Gemini
client and incur no API charges:

```powershell
uv run python -m pytest
```

### Offline baseline-versus-chatbot evaluation

`evaluate.py` compares previously saved outputs only; it does not call Gemini or run either chatbot pipeline. First, generate one JSONL output file for each system using the same dataset IDs. Then run the offline comparison.

```powershell
# Optional baseline smoke test (first 3 messages).
uv run python baseline_gemini_adapter.py --limit 3 --out results/baseline_gemini_smoke.jsonl

# Optional improved chatbot smoke test (first message).
uv run python chatbot_eval_runner.py --limit 1 --out results/chatbot_gemini_smoke.jsonl

# Full baseline evaluation (requires Gemini API access).
uv run python baseline_gemini_adapter.py --out results/baseline_gemini_reproduced.jsonl

# Full improved chatbot evaluation (requires Gemini API access).
uv run python chatbot_eval_runner.py --out results/chatbot_gemini_reproduced.jsonl

# Offline comparison (does not call Gemini).
uv run python evaluate.py `
  --baseline-results results/baseline_gemini_reproduced.jsonl `
  --improved-results results/chatbot_gemini_reproduced.jsonl `
  --out results/evaluation_report_reproduced.json
```

Both batch runners write each successful message immediately. They refuse to use an existing output unless `--resume` is specified; resume appends results and skips IDs already recorded successfully. Failed rows are not written, so they can be retried on resume without duplicate IDs. A provider error stops the run, including Gemini HTTP 429; previously flushed rows remain available. Each dataset row receives only its own supplied history, not history accumulated from other dataset rows.

To resume an interrupted improved-chatbot run, add `--resume` to its command. The same applies to the baseline. `--limit N` processes the first N dataset rows and is intended for smoke testing with a separate output file.

The evaluator refuses to overwrite an existing report. It expects one JSON object per line with `id`, reply (`reply` or `response`), `lead_fields` (or `lead`), and, when available, `retrieved_evidence` (or `evidence`) and provider usage. Baseline adapter rows already contain per-request details. Improved-system rows can contain the `ChatResult` fields plus `id` and `latency_s`; include a `provider_requests` list for per-step latency/usage detail. A missing row is counted as a failed output, not dropped.

The JSON report format version `1.0` has `dataset`, `pricing`, `dataset_quality`,
`systems.baseline`, `systems.improved`, `comparison`, `per_message_results`, and
`failed_cases`. Each system includes overall metrics, per-message detail, provider-step
aggregates, and diagnosed failures. Lead precision/recall/F1 are field-level. Retrieval
Recall@1/3/5 is macro document recall over records with expected KB document IDs.
Latency uses recorded end-to-end `latency_s` where available; otherwise it sums
per-request latencies. p95 uses nearest-rank `sorted[ceil(0.95*n)-1]`.

Groundedness is reported as a clearly labeled lexical proxy: exact normalized content
tokens in each answer are compared separately against retrieved evidence and the
reference answer. This does **not** prove entailment or claim completeness and is not an
LLM-judge score. Language/script matching uses Unicode script detection and a small
English/Romanized-Nepali marker set; it is heuristic. The report retains retrieved
evidence and reference answers to allow manual review.

Set current model prices from the provider's published rates; no default price is
assumed:

```powershell
$env:GEMINI_INPUT_USD_PER_1M_TOKENS = "..."
$env:GEMINI_OUTPUT_USD_PER_1M_TOKENS = "..."
```

Alternatively use `--input-usd-per-million` and `--output-usd-per-million`. Without both
rates, token counts are still reported but estimated cost is `null`. `--limit N` evaluates
the first N dataset rows, which must be represented in both output files.

### Known dataset annotation caveats

The conversation labels are left unchanged. Four discrepancies are relevant when
checking extraction or grounded answers:

- `c009` labels `7781920334` as a phone number, but the message explicitly calls it an
  order ID; it also fails the profile's mobile/landline validation rules. The local
  extractor does not treat it as a lead phone.
- `c030` is marked answerable and includes a specific remaining-membership duration,
  although it is account-specific and has no supporting KB document. The chatbot must
  treat it as unsupported.
- `c041` gives the Plus monthly price as NPR 4,500; the pricing table in
  `kb/04-membership-pricing.md` says NPR 5,200. The KB remains the source of truth.
- `c059` says all five Dashain days are closed; `kb/03-opening-hours.md` says only the
  first day of Dashain is closed and other public holidays follow Sunday hours. The
  evaluator reports this reference-answer limitation but does not exclude the record or
  alter its labels.

---


Our implemented architecture
Customer message

English / Nepali / Romanized Nepali
===================================

Input processing and lead extraction

Name, phone number, preferred branch
===================================

Hybrid knowledge retrieval

BM25 + character TF-IDF + Reciprocal Rank Fusion
===================================

Gemini response generation

One provider request, grounded in retrieved information
===================================

Final customer response

Answer, clarification or appropriate refusal
