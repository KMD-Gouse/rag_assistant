"""Protect evaluation denominators and avoid credit for errors or missing citations."""

from evaluation.current_app import outcome, summarize


def completed(*, abstained=False, citations=None):
    return {"http_status": 200, "latency_seconds": 1.0, "response": {
        "status": "completed", "turn": {"result": {
            "abstained": abstained, "citations": citations or [],
        }},
    }}


def test_rate_limit_is_an_error_not_correct_abstention():
    case = {"id": "one", "expected_action": "abstain"}
    row = {"http_status": 429, "response": {"detail": "Rate limited"}}
    assert outcome(case, row) == "request_error"
    score = summarize([case], {"results": {"one": row}}, {})
    assert score["correct_abstentions"] == 0
    assert score["request_errors"] == 1
    assert score["overall_successes"] == 0


def test_answer_requires_actual_citations_even_if_review_flags_are_positive():
    case = {"id": "one", "expected_action": "answer"}
    reviews = {"one": {"answer_correct": "1", "citations_support": "1", "citations_complete": "1"}}
    score = summarize([case], {"results": {"one": completed()}}, reviews)
    assert score["correct_generated_answers"] == 1
    assert score["fully_supported_answers"] == 0


def test_false_abstention_and_unrun_cases_remain_in_total():
    cases = [{"id": "one", "expected_action": "answer"}, {"id": "two", "expected_action": "answer"}]
    score = summarize(cases, {"results": {"one": completed(abstained=True)}}, {})
    assert score["total"] == score["answerable"] == 2
    assert score["false_abstentions"] == score["not_run"] == 1
    assert score["overall_successes"] == 0


def test_unreviewed_generated_answer_does_not_get_automatic_accuracy_credit():
    case = {"id": "one", "expected_action": "answer"}
    score = summarize([case], {"results": {"one": completed(citations=[{"doc_id": "report"}])}}, {})
    assert score["generated_answers"] == score["unreviewed_answers"] == 1
    assert score["fully_supported_answers"] == 0
