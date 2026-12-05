"""Regression cases for currency identity and explicit year-column alignment."""

from decimal import Decimal
from types import SimpleNamespace

import pytest

from app.generation.citations import CitationValidationError
from app.generation.comparison import calculate_comparison
from app.generation.models import ComparableFact
from app.generation.service import _resolved_fact_unit, _revenue_row_from_point, answer_question
from tests.test_generation import FakeGenerator, ScopedRetriever, comparison_fact, draft, scoped_point


@pytest.mark.parametrize("left,right", [
    ("USD million", "INR million"), ("USD million", "USD million"),
    ("million", "million"), ("crore", "INR crore"),
    ("INR/USD million", "INR million"), ("INR crore", None),
    ("XYZ million", "XYZ million"), ("INR million billion", "INR million"),
    ("rupees million", "rupees million"), ("Rs million", "Rs million"),
])
def test_arithmetic_rejects_unsupported_or_ambiguous_units(left, right):
    assert calculate_comparison("100", "100", left, right) is None


@pytest.mark.parametrize("unit,value", [
    ("INR million", "100"), ("₹ crore", "10"), ("billion INR", "0.1"),
])
def test_inr_scale_conversion_preserves_value(unit, value):
    result = calculate_comparison(value, "10", unit, "INR crore")
    assert result["difference"] == Decimal("0")
    assert result["unit"] == "₹ crore"


def test_dollar_symbol_in_value_cannot_be_overridden_by_inr_unit():
    assert calculate_comparison("$100", "100", "INR million", "INR million") is None


@pytest.mark.parametrize("source", [
    "USD in millions", "in millions", "INR million and USD million",
    "₹ in millions; ₹ in crore", "XYZ in millions",
])
def test_model_cannot_invent_inr_for_unsupported_heading(source):
    fact = ComparableFact(
        company="TCS", fiscal_year="2024-25", metric="revenue", definition="revenue",
        value_text="100", unit="INR million", evidence_id="E1", supporting_quote=source,
    )
    with pytest.raises(CitationValidationError, match="currency"):
        _resolved_fact_unit(fact, {"E1": SimpleNamespace(payload={"text": source})})


@pytest.mark.parametrize("header,row", [
    ("Year 2023-24 2024-25", "Total revenue from operations 100,000 120,000"),
    ("Year 2024-25 2023-24", "Total revenue from operations 120,000 100,000"),
    ("Headers: Metric | Note | 2023-24 | 2024-25",
     "Row 1: Total revenue from operations | 22 | 100,000 | 120,000"),
    ("Year 2023–2024 2024–2025", "Total revenue from operations 100,000 120,000"),
    ("Year 2024 2025", "Total revenue from operations 100,000 120,000"),
])
def test_fallback_selects_requested_year_not_first_value(header, row):
    point = scoped_point("tcs", "TCS", "2024-25", header + "\n" + row)
    assert _revenue_row_from_point(point)[1] == "120,000"


@pytest.mark.parametrize("text", [
    "Total revenue from operations 100,000 120,000",
    "Year 2023-24 2024-25\nTotal revenue from operations 100,000",
    "Year 2023-24 2024-25\nTotal revenue from operations 22 100,000 120,000",
    "Headers: Metric | 2023-24 | 2024-25\nRow 1: Total revenue from operations | 100,000 | -",
    "Year 2023-24 2023-24\nTotal revenue from operations 100,000 120,000",
    "Total revenue from operations in FY2023-24 was 100,000",
    "Total revenue from operations was 100,000",
])
def test_fallback_abstains_without_clear_year_alignment(text):
    assert _revenue_row_from_point(scoped_point("tcs", "TCS", "2024-25", text)) is None


def test_fallback_accepts_explicit_year_in_single_value_prose():
    point = scoped_point("tcs", "TCS", "2024-25", "Our revenues in fiscal 2025 were INR 50 million.")
    assert _revenue_row_from_point(point)[1] == "50"


def test_ingested_table_keeps_header_alignment_across_component_rows():
    text = (
        "Headers: Metric | 2023-24 | 2024-25\n"
        "Row 1: Revenue from products | 10,000 | 20,000\n"
        "Row 2: Total revenue from operations | 100,000 | 120,000"
    )
    assert _revenue_row_from_point(scoped_point("tcs", "TCS", "2024-25", text))[1] == "120,000"


def comparison_result(*, currency="INR", claimed="120,000", header=True, refuse=False):
    table = ("Year 2023-24 2024-25\n" if header else "")
    table += "Total revenue from operations 100,000 120,000"
    points = [
        scoped_point("infosys", "Infosys", "2024-25", "INR in millions\n" + table),
        scoped_point("tcs", "TCS", "2024-25", currency + " in millions\n" + table),
    ]
    # Deliberately omit the year header from the model quote. Validation must read the source.
    quote = table.splitlines()[-1]
    generated = draft(
        answer="Reported revenue figures.",
        citations=[{"evidence_id": f"E{i}", "quote": quote} for i in (1, 2)],
        comparable_facts=[comparison_fact(
            company, "2024-25", "revenue", "total revenue from operations", claimed,
            "INR million", f"E{i}", quote,
        ) for i, company in enumerate(("Infosys", "TCS"), start=1)],
    )
    if refuse:
        generated = draft(answerable=False, answer="", citations=[], comparable_facts=None)
    return answer_question(
        "Compare Infosys and TCS revenue in FY2024-25",
        retriever=ScopedRetriever({(p.payload["company"], "2024-25"): [p] for p in points}),
        generator=FakeGenerator(generated), citation_mode="verbatim", citation_retries=0,
    )


def test_pipeline_accepts_correct_second_column_even_when_quote_omits_header():
    result = comparison_result()
    assert not result.abstained, result.citation_validation_error
    assert "120,000" in result.answer
    assert "Calculated" in result.answer


def test_pipeline_rejects_wrong_year_even_when_value_exists_in_quote():
    result = comparison_result(claimed="100,000")
    assert result.abstained
    assert "metric/year" in result.citation_validation_error


@pytest.mark.parametrize("refuse", [False, True])
def test_pipeline_never_calculates_incompatible_currencies(refuse):
    result = comparison_result(currency="USD", refuse=refuse)
    assert result.abstained
    assert "Calculated" not in result.answer


@pytest.mark.parametrize("refuse", [False, True])
@pytest.mark.parametrize("claimed", ["100,000", "120,000"])
def test_pipeline_abstains_on_headerless_multi_value_rows(refuse, claimed):
    assert comparison_result(header=False, refuse=refuse, claimed=claimed).abstained


def test_fallback_pipeline_uses_correct_year():
    result = comparison_result(refuse=True)
    assert not result.abstained, result.citation_validation_error
    assert "120,000" in result.answer
