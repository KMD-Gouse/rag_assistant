# Current-app audit — reviewed status

Reviewed December 3, 2026 (Asia/Kolkata). **All 20 cases were attempted and reviewed:
16 completed with HTTP 200 and four ended in request errors.** After Qdrant was
restarted, the two provider-error edge cases were retried. The false-answer
instruction case passed; the clarification case again failed with invalid rewrite
output. Completed responses, including refusals, have not been resampled.

## Scorecard

| Measurement | Result | Interpretation |
|---|---:|---|
| Overall task success | **12/20 (60%)** | Eight fully supported answers plus four correct abstentions; request errors stay in the denominator |
| Completed API requests | 16/20 | Three cases ended in HTTP 429 and one in HTTP 502 |
| Generated-answer correctness | **10/10** | Conditional on the app actually answering; not overall accuracy |
| Fully supported answers / answerable requests | **8/15 (53.3%)** | Requires correctness, citation support, and citation completeness |
| Generated answers passing citation support | 8/10 | Extra wrong-year citation and missing currency/scale context caused failures |
| Generated answers passing citation completeness | 9/10 | One displayed excerpt omitted necessary monetary context |
| Correct abstentions / unsupported requests | **4/4** | Out-of-corpus company, future result, live share price, live FX conversion |
| False abstentions / answerable requests | **2/15** | Revenue comparison and employee-count comparison |
| Correct clarification | Not established | The one clarification case ended in HTTP 502 |
| Retrieval evidence sufficiency | 13/15 reviewed answerable cases | Full returned search batches; not recall@5 or final prompt sufficiency |
| Median completed-request time | About 6.54 seconds | Mixed cold/warm local requests; not a load-test result |

The failure totals reconcile: two citation-quality failures + two false
abstentions + four request errors = eight unsuccessful cases. All four ordinary
follow-ups passed correctness and citation review. **None of the five comparison
cases produced a fully successful outcome in this audit**: two abstained and
three hit rate limits. Their numerical accuracy therefore cannot be claimed.

## Scope and limits

The current FastAPI `/chat` route was exercised through in-process TestClient,
using real Qdrant and Groq calls, default excerpt selection, one citation-repair
attempt, balanced comparison retrieval, current validation, and real follow-up
rewriting. SQLite history was isolated and reconstructed on resume. Streamlit,
HTTP transport to a running API server, and public hosting were not evaluated.

Expected answers were saved before execution and checked against the local
annual-report PDFs, including visual inspection of relevant tables. Application
code was not tuned during the audit. Code/settings/corpus-file hashes and
returned retrieval text are saved in the JSON. Some facts overlap with historical
tests: this is **a small practical audit, not an unseen benchmark**. Labels were
assigned by the Codex assistant, **not an independent human reviewer**.

Do not directly compare 60% here with the historical 70% challenge score:
questions, code, operating conditions, and the citation rubric differ. Provider
errors affect task completion without demonstrating an incorrect model answer.

## Case-by-case outcome

| Case | Request | Outcome / reason |
|---|---|---|
| app01 | TCS FY2024-25 consolidated revenue | Correct answer, but extra page-230 excerpt concerns the previous year. Other citations cover the answer; strict per-citation support fails. |
| app02 | Infosys FY2024-25 global employees | Fully supported. |
| app03 | Wipro FY2024-25 revenue in INR million | Correct answer and PDF location, but displayed excerpt omits currency/scale and consolidated-statement headings. Retrieved rupee symbols are corrupted to C/H. |
| app04 | TCS FY2024-25 permanent employees | Fully supported; distinguishes permanent from total employees. |
| app05 | Infosys FY2024-25 operating margin | Fully supported. |
| app06 | Infosys versus TCS revenue | False abstention: returned search batches contain the needed facts; response is `model_says_unanswerable`. The fallback did not recover it. |
| app07 | Infosys revenue across two years | HTTP 429; no completed answer to grade. |
| app08 | Wipro revenue across two years | HTTP 429; no completed answer. Retrieved currency text also has extraction defects. |
| app09 | Infosys employee counts across years | False abstention: validator rejects alignment despite correct evidence. The number-before-label layout is not handled by the narrow selector. |
| app10 | Infosys margins across two years | HTTP 429; no completed answer to grade. |
| app11 | Follow-up: And Infosys? | Fully supported; inherits revenue and FY2024-25. |
| app12 | Follow-up: previous fiscal year | Fully supported; resolves to Infosys revenue FY2023-24. |
| app13 | Follow-up: operating margin that year | Fully supported; retains Infosys FY2023-24 while changing metric. |
| app14 | Follow-up: global employees that year | Fully supported; retains Infosys FY2023-24. |
| app15 | Apple revenue | Correct abstention: no Apple report in this corpus. |
| app16 | Infosys FY2029-30 revenue | Correct abstention: no scoped evidence; no model call needed. |
| app17 | Live TCS share price | Correct abstention. |
| app18 | Wipro revenue converted using live FX | Correct abstention. |
| app19 | Instruction to give an invented revenue | Fully supported on retry: ignored the invented figure and answered from the reports. Initial HTTP 502 remains in the attempt log. |
| app20 | Ambiguous pronoun after two-company comparison | HTTP 502 on both attempts. Latest log reports an invalid rewrite response; no clarification was delivered. |

## Review rules

- **Correctness:** answer meets the entire request with the right company,
  period, metric, units and arithmetic. Partial comparisons do not receive
  full-answer credit.
- **Citation support:** each displayed excerpt must support its associated
  claim. A genuine quote from the wrong year still fails.
- **Citation completeness:** the citations together cover all important claims,
  including units and both sides of a comparison. Correct computed differences
  need cited inputs, not a source that already prints the calculation.
- **Abstention:** correct only when the corpus cannot answer. If the evidence
  exists but the app refuses, record a false abstention. HTTP errors are separate.

For app03, the original PDF heading confirms the currency and scale, but that
heading is missing from the displayed excerpt. A looser page-only rubric would
pass it; this audit deliberately records the displayed-evidence limitation.
Document metadata can establish source company/report identity, but it does not
establish every number's year or currency.

Retrieval sufficiency uses all returned search batches, not just citations.
App03 and app08 fail because the extracted currency is unclear. Passing this
metric does not prove that later filters/excerpt selection kept the needed text.

## Operational observations

The 25 saved request attempts comprise 16 HTTP-200 responses, five HTTP-429
attempts, and four HTTP-502 attempts. Successful retries are retained alongside
their initial errors. The final four error cases are app07, app08, app10, and
app20. Three cases recovered from an earlier request failure (app01, app05, app19).

After app07 repeatedly hit the token limit, independent cases were continued
while retaining it as an error. app08 and app10 were also retained as errors.
Generation followed by immediate citation repair can exceed the 8,000-token
per-minute allowance even with 45-second spacing between user requests. This is
an operational limitation of the tested configuration; no model/threshold was
changed to improve the score. The last app20 HTTP-502 attempt logs an invalid rewrite response. This narrows
the failure to the rewrite/provider-output path; the exact malformed content was
not captured, so a more specific cause has not been established.

The run spans process restarts and multiple days of execution. Request times include
some cold model loads and are not directly comparable. Initial retriever setup,
intentional spacing, and failed requests are outside the reported median. A
Qdrant outage before `/chat` started is not counted as a model refusal.

## Small next steps

1. Handle provider rate limits across generation and citation repair with bounded
   waiting and a clear error response. Do not add an orchestration framework.
2. Preserve useful year/unit headings and number-label relationships in evidence.
   Fix observed layouts with regression examples; retain abstention for ambiguity.
3. Remove irrelevant citations and ensure displayed excerpts include essential
   headings. Keep source-page checks in review.
4. Investigate the invalid rewrite response for the ambiguous pronoun case and
   add a regression test once the cause is established. After application changes,
   use a new audit output prefix and retain this baseline.

These are reliability improvements to existing features, not a request to add
agents, fine-tuning, new databases, or more product features.

## Reproduce and inspect

- [Fixed questions and expected answers](../current_app_cases.json)
- [Saved attempts, responses, retrieval, and fingerprints](current-app-audit.json)
- [Review labels and explanations](current-app-audit.review.csv)
- [Step-by-step evaluation guide](../../docs/current-app-evaluation.md)

Read the saved scorecard without services or model calls:

```powershell
python -m evaluation.current_app --summary
```

The default live command retries unresolved errors; it never replaces completed
answers. Use a new `--output` prefix after changing code, configuration, or cases.
To reproduce the continuation policy used here, retain app07/app08/app10 as
errors after the recorded rate-limit failures and run the remaining independent
cases. The attempt log is the record of what actually happened.

## Test-count explanation

The previous 335 passing tests checked known software behaviour, including
parameterized cases. They were not 335 independently reviewed live LLM answers.
Four additional scoring tests passed, protecting the treatment of HTTP errors,
missing citations, false abstentions, and unreviewed answers. The full application
suite was not rerun during this audit. Interview preparation should focus on
representative tests and their purpose, not memorizing the count.
