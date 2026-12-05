# Evaluation directory

Run evaluation commands from the repository root. This directory keeps current
application checks alongside the historical experiments used in the project
documentation. Historical names and saved results are retained for reproducibility.

## Current application

| File | Purpose |
|---|---|
| `current_app.py` | Resumable audit through the current FastAPI chat route |
| `current_app_cases.json` | Questions and expected outcomes for that audit |
| `results/current-app-audit.*` | Saved responses, reviewed report, and review CSV |

Read the [current audit guide](../docs/current-app-evaluation.md) before running
`python -m evaluation.current_app`. This runner uses live retrieval and model
calls. The [saved report](results/current-app-audit.md) records both successes
and failures.

## Historical benchmarks and tools

| Files | Purpose |
|---|---|
| `run_eval.py`, `questions.jsonl` | Initial retrieval evaluation |
| `week5.py` | Retrieval reranking and ensemble evaluation |
| `benchmark_v2.jsonl`, `benchmark_v2.md` | Expanded retrieval dataset and protocol |
| `build_benchmark_v2.py` | Benchmark construction utility |
| `generation.py`, `generation_challenge_v1.jsonl` | Frozen generation evaluation and challenge dataset |
| `validate_dataset.py`, `validate_benchmark_v2.py`, `validate_generation_challenge.py` | Dataset validation entry points |
| `analyze_saved_fusion.py`, `analyze_saved_ensemble.py` | Post-hoc analysis of saved retrieval outputs |
| `export_per_query_csv.ps1` | Export saved retrieval diagnostics as CSV |
| `schema.py`, `metrics.py` | Shared evaluation models and scoring |

See [evaluation results and reproduction commands](../docs/evaluation.md).
Historical scores describe their recorded code, corpus, and configuration;
they do not measure the current application.

## Saved results

`results/` contains JSON run data, Markdown reports, CSV reviews and diagnostics,
and frozen configurations. Files sharing a prefix belong to the same experiment:

- `current-app-audit`: current application audit.
- `benchmark-v2`: expanded retrieval development, challenge, and diagnostics.
- `week4`, `week5`, `week6`: earlier retrieval and generation milestones.
- `application-demo-checks-*`, `index-verification`: recorded demo and index checks.

Keep evidence referenced by documentation or provenance records. Use `tmp/` at
the repository root for scratch runs and transient logs instead of mixing them
with published results.
