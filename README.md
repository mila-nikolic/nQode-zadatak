# nQode – AI pipeline for expense processing

The pipeline reads `claims.csv`, the PDF documents in `documents/` and the expense policy (`policy.md`),
and writes `results.csv` with `id, category, amount_eur, decision, reasoning` for every claim.

## How to run

Requires Python 3.11+.

```bash
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

Set the API key: copy `.env.example` to `.env` and put your Gemini key there
(free key at aistudio.google.com/api-keys). The `.env` file is in `.gitignore` and is never committed.

```
GEMINI_API_KEY=your_key_here
```

Run:

```bash
python main.py              # full run, writes results.csv
python main.py --limit 5    # quick test on the first 5 claims
python main.py --mock       # offline fallback, no AI model (keyword heuristics)
pytest                      # tests for the policy rules
```

Useful options: `--rpm 12` (requests per minute), `--model gemini-flash-lite-latest`.

## AI model and why

**Google Gemini `gemini-flash-lite-latest`** through the official `google-genai` SDK.

- Free tier with enough quota for this task (about 15 requests/minute, 500/day); one run uses 40 requests.
- Supports **structured output**: the response must follow a JSON schema generated from a Pydantic model,
  so the answer is machine-checkable instead of free text.
- The task (reading short invoices and judging a few facts) does not need a larger, slower model.
- `temperature=0` for repeatable results.

## How the pipeline arrives at its results

The key design decision: **the AI extracts facts and makes judgments, the code applies the policy.**
Numeric limits are never left to the model, so the model cannot approve something the policy forbids.

1. **Load (code, no AI).** Claims are read from CSV and validated with Pydantic. Text is extracted
   from each PDF with `pypdf`, and the `TOTAL ... EUR` line is parsed with a regex.
   Each document is hashed (normalized text), which finds the same document submitted twice.

2. **Analyze (AI).** For each claim the model gets the policy, the claim row and the document text,
   and returns a validated `AIAnalysis` object:
   line items with categories, document total, credit note, alcohol, personal expense,
   business purpose (`clear` / `unclear` / `not_business`), client meal and client name, transport type,
   whether a taxi ride is for business, nights and price per night, whether the description matches the document, and a short note.
   This covers what is hard to do with rules: understanding that "Plum brandy" is alcohol,
   that a game controller is personal even though the claim says "headset", or that a taxi
   at 03:10 on a Saturday to a residential area is doubtful.

3. **Decide (code).** `expense_pipeline/rules.py` applies the policy in a fixed order:
   1. AI failed for this document → `MANUAL_REVIEW` (never guess)
   2. same document submitted more than once → `MANUAL_REVIEW` (rule 9)
   3. credit note / negative amount → `MANUAL_REVIEW` (rule 10)
   4. regex total ≠ AI total → `MANUAL_REVIEW` (safety check on the AI's reading)
   5. claimed amount ≠ document total → `MANUAL_REVIEW` (rule 8)
   6. alcohol → `REJECTED` (rule 5)
   7. taxi that the model judges not to be for business → `REJECTED` (rule 2)
   8. personal / not business → `REJECTED` (rule 6)
   9. unclear purpose or description does not match the document → `MANUAL_REVIEW` (rule 7)
   10. meal items on any document (e.g. a dinner on a hotel invoice) over 30 EUR, or 80 EUR for a named
       client → `REJECTED` (rule 1)
   11. category limits: meal 30 / client meal 80 with client name; public transport approved, taxi approved
       only when confirmed as business (otherwise `MANUAL_REVIEW`); accommodation 120 per night;
       equipment/software/services ≤ 200 approved, > 200 manual review (rules 1–4)
   12. category `other` (no rule covers it) → `MANUAL_REVIEW`

   The category is recomputed in code from the AI's line items (largest total wins), as the policy says.
   Every reasoning has at most two sentences, and every `MANUAL_REVIEW` reasoning says what the reviewer
   should check.

4. **Reliability.**
   - A rate limiter keeps requests under the per-minute limit (`--rpm`, default 12, below the free 15).
   - HTTP 429 and 5xx (incl. 503) and network errors (connection reset, timeout) are retried with
     exponential backoff, using the server's suggested retry delay when it is given. Malformed JSON is
     retried too. Permanent errors (400, 401, 403) are not retried.
   - If a document still fails, the run continues and that claim goes to `MANUAL_REVIEW`.
   - Responses are cached in `.cache/`, so re-running does not spend the daily quota again. The cache key
     includes a hash of the full prompt (with the policy) and the response schema, so any change to them
     automatically asks the model again.

### Results of the committed run

`results.csv` comes from one full run with `gemini-flash-lite-latest`:
22 APPROVED, 6 REJECTED, 12 MANUAL_REVIEW (40 AI requests).
In an earlier run of the same 40 requests the API returned HTTP 503 eleven times (on 9 claims);
every one was retried automatically and succeeded. In the committed run no claim fell back to
manual review because of an API error.

Note: the client uses the `v1beta` API version, because the `-latest` model aliases
and JSON-schema structured output are not available on `v1`.

### Assumptions

- The document amount is the source of truth for `amount_eur` in the results; a different claimed amount
  goes to manual review rather than rejection, because it may be a typo.
- Unclear business purpose (e.g. "misc", "Expenses", unnamed items) goes to manual review, not rejection:
  the employee may simply have to explain it.
- For accommodation the per-night limit applies to the room price; other hotel items (dinner, parking)
  are part of the same invoice and the category follows the largest total.
- Taxi (rule 2): the model answers whether the ride is for business, which is true only if the claim gives a
  business reason and the ride details (day, time, route) make it plausible. A ride judged not for business
  is rejected (e.g. claim 33: Saturday at 03:10); if the model cannot tell, the claim goes to manual review.
- The meal limit applies to the meal items of any document, not only to documents whose main category is
  meal, so a hotel invoice with a 20 EUR dinner (claim 17) is checked against the 30 EUR limit too.
- Course + book, room/venue rental, translation, printing and coworking are `services`.
- When a document is a duplicate, every claim that uses it goes to manual review, because the code cannot
  know which one is the legitimate one.

## What I would improve with more time

- A small labeled "golden set" of expected decisions and an accuracy report per run.
- Send the PDF itself to the model (multimodal) as well, for scanned receipts without a text layer.
- Ask the model for a confidence score and send low-confidence cases to manual review.
- Detect duplicates also by vendor + invoice number + amount, not only identical content.
- A small web UI for the reviewer: queue of `MANUAL_REVIEW` claims with the document side by side.
- Run several requests concurrently within the rate limit to make large batches faster.

## Bonus: protecting against regressions

- Keep a **golden dataset**: these 40 claims (plus new tricky ones) with the expected category and decision,
  reviewed by a person.
- On every change of the prompt, model or rules, run the pipeline on the golden set in CI and compare:
  fail the build if decision accuracy drops, or if any expected `REJECTED` becomes `APPROVED` (the costly error).
- Unit tests (`tests/test_rules.py`, `tests/test_ai.py`) already lock the policy logic and the retry
  behaviour independently of the real AI.
- Store the AI's extracted facts per claim; when results change, diff the facts to see whether the
  model's reading changed or the rules did.
- Pin the exact model version in production instead of `-latest`, and re-run the golden set before switching.
