# Checking the current app

This is a small practical audit, not a new feature or a claim of production
accuracy. The 20 questions and expected answers are in
[`current_app_cases.json`](../evaluation/current_app_cases.json). They include
15 answerable requests, four requests that should abstain, and one request that
should ask for clarification. Some facts overlap with previous project tests,
so this is **not a completely unseen benchmark**.

## What runs

`python -m evaluation.current_app` calls the real current FastAPI `/chat` route
using FastAPI's in-process TestClient. It uses real Qdrant retrieval, Groq answer
generation, excerpt citations, one citation-repair attempt, balanced comparison
retrieval, current validation, and the real follow-up rewriter. Only SQLite
history is isolated into a temporary database. Your ordinary chat history is
not read or changed. The Streamlit UI and network transport to FastAPI are not
part of this audit.

The saved JSON includes working-file hashes (including uncommitted fixes),
settings, dependency versions, all request attempts, rewritten questions,
retrieved evidence, answers, citations, and elapsed request times. Local corpus
file hashes document the input files; they do not hash the live Qdrant index.
Retrieval results themselves are saved for inspection. Provider-side model
changes mean exact responses may still vary on a future run.

## How to review one case

1. **Read the expected answer first.** Open the indicated PDF page. Verify the
   company, fiscal year, metric definition, currency, scale, and table column.
   These expectations are written before requesting model answers.
2. **Check answer correctness.** Does the answer meet the whole request?
   Correct numbers with the wrong year or unit fail. A comparison that supplies
   only one side is partial and does not receive full-answer credit. Equivalent
   unit conversions and reasonable rounding are acceptable.
3. **Check citation support.** Open each cited page and read the actual quoted
   excerpt. Does it support the associated claim? Merely finding the number
   somewhere on the page is insufficient. A correct answer can have a poor
   citation.
4. **Check citation completeness.** Is every important claim supported? A
   comparison needs evidence for both sides. A calculated difference needs
   supported input figures and correct arithmetic; the difference itself need
   not be printed in the PDF.
5. **Check abstention or clarification.** A refusal is correct only if the
   corpus cannot answer the request. If the answer exists but the app refuses,
   record a false abstention. Asking which company after a two-company question
   is a clarification, not an abstention. HTTP 429/502 errors are neither.
6. **Inspect retrieval when diagnosing a failure.** Did the actual returned
   chunks contain all the necessary facts? This distinguishes missing evidence
   from later generation or validation failures. A known source page is a
   starting point, not an exhaustive whitelist of valid citations.

Enter `1` (pass), `0` (fail), or leave blank (not applicable/not reviewed) in the
review CSV. Add your name and a short reason. Retrieval sufficiency is reviewed
for answerable cases, including cases where the app abstained. Reviewers should
inspect saved chunks as well as the PDFs; evidence existing in the PDF does not
mean it was retrieved. An assistant-authored review must be labelled as such,
not called independent human review.

## Report separate measurements

- **Fully supported answer success:** correct, sufficiently complete answers
  with supporting and complete citations / all 15 answerable requests.
- **Generated-answer correctness:** correct answers / answers actually given.
  Always show the denominator; this excludes refusals.
- **Correct abstentions:** justified refusals / four unsupported requests.
- **False abstentions:** answerable requests refused / 15 answerable requests.
- **Clarification:** appropriate clarification / the one ambiguous request.
- **Overall task success:** fully supported answers + correct abstentions +
  correct clarification / all 20 requests. Errors and incomplete work never
  disappear from this denominator.
- **Retrieval evidence sufficiency:** answerable cases whose returned search
  batches contain all required facts / reviewed answerable cases. Because
  comparisons use several scoped searches, this is **not recall@5**.
- **Latency:** elapsed `/chat` request time, including rewriting and provider
  calls. Report the first request separately when discussing cold startup.
  Time spent loading the retriever before the first request and intentional
  waits between requests are separate. These are local timings, not a load test.

There are no automated semantic correctness scores here. A number-match check
would miss wrong currencies, wrong years, and unsupported interpretations.

## Run, resume, and review

With the environment configured, models cached, and Qdrant running:

```powershell
$env:HF_HUB_OFFLINE = "1"
python -m evaluation.current_app --delay 12
```

Groq still requires network access. The runner stops on a request error. Wait
for rate limits or resolve the connection issue, then run the same command.
Completed HTTP-200 responses are never resampled, including abstentions. Failed
attempts are retained. Follow-up history is reconstructed from saved completed
turns, so resuming does not call the model again for their parents.

After reviewing `evaluation/results/current-app-audit.review.csv`:

```powershell
python -m evaluation.current_app --summary
```

After changing application code, settings, or the dataset, use a new output
prefix, for example `--output evaluation/results/current-app-audit-v2`.
Keep the original report and do not call the revised run an unseen test.

## Interview explanation

"Automated tests check software contracts and known bug cases. My small live
evaluation checks whether real answers are correct and supported by the source.
I report false abstentions separately because an app can avoid wrong answers by
refusing too often. I retain failures and distinguish an assistant review from
independent human review."

The test count is not a complexity score. Pytest counts parameterized inputs
separately. Be able to explain representative tests for parsing, retrieval,
currency/year validation, API errors, and session isolation. You do not need to
memorize every test or increase the count for your resume.
