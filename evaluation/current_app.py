"""Small, resumable audit through the current /chat route, with real model calls.

Uses isolated history and the same generation defaults as the app. No tuning,
mock answers, or changes to the historical generation evaluator.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import statistics
import tempfile
import time

from fastapi.testclient import TestClient

from app.api.main import create_app
from app.config import get_settings
from app.generation import AnswerResult, answer_question
from app.generation.service import build_default_retriever
from app.memory import SQLiteHistoryRepository


DATASET = Path("evaluation/current_app_cases.json")
DEFAULT_OUTPUT = Path("evaluation/results/current-app-audit")
REVIEW_FIELDS = (
    "retrieval_sufficient", "answer_correct", "citations_support", "citations_complete",
    "reviewer", "notes",
)


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def fingerprint():
    # Hash the working files, not just HEAD: this audit includes uncommitted fixes.
    files = sorted(Path("app").rglob("*.py")) + [DATASET, Path(__file__), Path("data/manifest.json")]
    files += sorted(Path("data/processed").glob("*.chunks.jsonl"))
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    settings = get_settings()
    public_settings = {key: getattr(settings, key) for key in (
        "groq_model", "groq_timeout_seconds", "embedding_model", "rag_reranker_model",
        "rag_reranker_revision", "rag_top_k", "rag_candidate_limit", "rag_min_evidence_sufficiency",
        "qdrant_collection",
    )}
    return {"files": hashes, "settings": public_settings, "versions": {
        name: version(name) for name in ("fastapi", "qdrant-client", "sentence-transformers")
    }}


class RecordedRetriever:
    """Observe actual search results without changing their ranking or content."""

    def __init__(self, retriever):
        self.retriever, self.calls = retriever, []

    def search(self, question, limit=5, **filters):
        results = self.retriever.search(question, limit=limit, **filters)
        self.calls.append({"query": question, "limit": limit, "filters": filters, "results": [
            {"id": str(point.id), "score": point.score, "payload": point.payload}
            for point in results
        ]})
        return results


def outcome(case, row):
    if row is None:
        return "not_run"
    if row["http_status"] != 200:
        return "request_error"
    response = row["response"]
    if response["status"] == "needs_clarification":
        return "correct_clarification" if case["expected_action"] == "clarify" else "unexpected_clarification"
    result = response["turn"]["result"]
    if result["abstained"]:
        return "correct_abstention" if case["expected_action"] == "abstain" else "false_abstention"
    return "answered"


def export_review(cases, report, output):
    path = output.with_suffix(".review.csv")
    previous = {}
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as handle:
            previous = {row["id"]: row for row in csv.DictReader(handle)}
    fields = ["id", "category", "question", "expected_action", "expected_answer", "outcome",
              "generated_answer", "citations", *REVIEW_FIELDS]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for case in cases:
            row = report["results"].get(case["id"])
            result = (row or {}).get("response", {}).get("turn", {}).get("result", {})
            writer.writerow({
                **{key: case[key] for key in fields if key in case},
                "outcome": outcome(case, row), "generated_answer": result.get("answer", ""),
                "citations": json.dumps(result.get("citations", []), ensure_ascii=False),
                **{key: previous.get(case["id"], {}).get(key, "") for key in REVIEW_FIELDS},
            })


def summarize(cases, report, reviews):
    counts = {key: 0 for key in (
        "fully_supported_answers", "correct_abstentions", "correct_clarifications",
        "false_abstentions", "request_errors", "not_run", "unreviewed_answers",
        "generated_answers", "correct_generated_answers", "supported_generated_answers",
        "complete_generated_answers", "retrieval_sufficient", "retrieval_reviewed",
    )}
    for case in cases:
        row = report["results"].get(case["id"])
        status = outcome(case, row)
        review = reviews.get(case["id"], {})
        mapping = {"correct_abstention": "correct_abstentions", "correct_clarification": "correct_clarifications",
                   "false_abstention": "false_abstentions", "request_error": "request_errors", "not_run": "not_run"}
        if status in mapping:
            counts[mapping[status]] += 1
        if case["expected_action"] == "answer" and review.get("retrieval_sufficient") in {"0", "1"}:
            counts["retrieval_reviewed"] += 1
            counts["retrieval_sufficient"] += review["retrieval_sufficient"] == "1"
        if status != "answered":
            continue
        counts["generated_answers"] += 1
        fields = ("answer_correct", "citations_support", "citations_complete")
        if any(review.get(field) not in {"0", "1"} for field in fields):
            counts["unreviewed_answers"] += 1
            continue
        result = row["response"]["turn"]["result"]
        has_citations = bool(result["citations"])
        counts["correct_generated_answers"] += review["answer_correct"] == "1"
        counts["supported_generated_answers"] += has_citations and review["citations_support"] == "1"
        counts["complete_generated_answers"] += has_citations and review["citations_complete"] == "1"
        counts["fully_supported_answers"] += (
            case["expected_action"] == "answer" and has_citations
            and all(review[field] == "1" for field in fields)
        )
    counts["total"] = len(cases)
    counts["answerable"] = sum(c["expected_action"] == "answer" for c in cases)
    counts["expected_abstentions"] = sum(c["expected_action"] == "abstain" for c in cases)
    counts["expected_clarifications"] = sum(c["expected_action"] == "clarify" for c in cases)
    counts["overall_successes"] = sum(counts[k] for k in (
        "fully_supported_answers", "correct_abstentions", "correct_clarifications"))
    latencies = [r["latency_seconds"] for r in report["results"].values() if r["http_status"] == 200]
    counts["median_completed_request_seconds"] = statistics.median(latencies) if latencies else None
    return counts


def run(cases, output, limit, delay):
    path = output.with_suffix(".json")
    frozen = fingerprint()
    report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "created_at": datetime.now(timezone.utc).isoformat(), "fingerprint": frozen,
        "protocol": "Current /chat route via TestClient; real retrieval and Groq; isolated SQLite; no UI/browser timing. Successful responses are never resampled.",
        "results": {}, "attempts": [],
    }
    if report["fingerprint"] != frozen:
        raise ValueError("Code, dataset, corpus files, settings, or versions changed. Use a new --output prefix.")
    save(path, report)  # Freeze before the first provider call.
    started = time.perf_counter()
    retriever = RecordedRetriever(build_default_retriever())
    report.setdefault("retriever_setup_seconds", time.perf_counter() - started)
    with tempfile.TemporaryDirectory(prefix="current-app-audit-") as directory:
        history = SQLiteHistoryRepository(Path(directory) / "history.sqlite3")
        # Restore successful turns in original order without spending model calls again.
        for case in cases:
            old = report["results"].get(case["id"], {})
            response = old.get("response", {})
            if old.get("http_status") == 200 and response.get("status") == "completed":
                history.append_turn(case["session"], case["question"], AnswerResult.model_validate(response["turn"]["result"]))

        def answerer(question):
            return answer_question(question, retriever=retriever)

        with TestClient(create_app(history=history, answerer=answerer)) as client:
            executed = 0
            for case in cases:
                old = report["results"].get(case["id"], {})
                if old.get("http_status") == 200:
                    continue
                if limit is not None and executed >= limit:
                    break
                parent = case.get("depends_on")
                if parent and report["results"].get(parent, {}).get("response", {}).get("status") != "completed":
                    print(f"{case['id']}: waiting for completed parent {parent}", flush=True)
                    continue
                retriever.calls = []
                started = time.perf_counter()
                response = client.post("/chat", json={"session_id": case["session"], "question": case["question"]})
                row = {"id": case["id"], "http_status": response.status_code, "response": response.json(),
                       "latency_seconds": time.perf_counter() - started, "retrieval_calls": retriever.calls}
                report["results"][case["id"]] = row
                report["attempts"].append(row)
                save(path, report)
                export_review(cases, report, output)
                print(f"{case['id']}: HTTP {response.status_code}, {outcome(case, row)}, {row['latency_seconds']:.1f}s", flush=True)
                executed += 1
                if response.status_code != 200:
                    print("Stopped on request error. Resolve it, then rerun the same command to resume; prior attempt remains saved.", flush=True)
                    break
                if delay:
                    time.sleep(delay)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--delay", type=float, default=12)
    parser.add_argument("--summary", action="store_true", help="Read saved results/reviews without model calls")
    args = parser.parse_args()
    if args.delay < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Delay must be nonnegative and limit positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cases = json.loads(DATASET.read_text(encoding="utf-8"))["cases"]
    if args.summary:
        report = json.loads(args.output.with_suffix(".json").read_text(encoding="utf-8"))
        with args.output.with_suffix(".review.csv").open(encoding="utf-8-sig", newline="") as handle:
            reviews = {row["id"]: row for row in csv.DictReader(handle)}
        print(json.dumps(summarize(cases, report, reviews), indent=2))
    else:
        run(cases, args.output, args.limit, args.delay)


if __name__ == "__main__":
    main()
