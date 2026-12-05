"""Conservative metric-row selection for the report layouts we can verify.

Multi-value rows need year headers. Flattened or incomplete tables are rejected;
the report's publication year never determines a table's column order.
"""

import re

from app.retrieval.scope import normalize_fiscal_year


YEAR = re.compile(r"(?<![\w,])(?:FY\s*)?20\d{2}(?:\s*[-–]\s*(?:20)?\d{2})?(?![\w,])", re.I)
NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:,\d+)*(?:\.\d+)?%?(?![\w.])")


def _years(text: str) -> list[str]:
    return [normalize_fiscal_year(match.group()) for match in YEAR.finditer(text)]


def _numbers(text: str) -> list[str]:
    # Remove year labels before looking for amounts; do not mistake 2024-25 for two values.
    return NUMBER.findall(YEAR.sub("", text))


def _cells(line: str) -> list[str]:
    line = re.sub(r"^(?:Headers:|Row \d+:)\s*", "", line.strip(), flags=re.I)
    return [cell.strip() for cell in line.strip("|").split("|")]


def metric_row_value(
    text: str, labels: tuple[str, ...], fiscal_year: str, *, require_year: bool = False,
) -> tuple[str, str, str] | None:
    """Return (label, amount, contiguous quote), or None when alignment is unclear.

    Supports pipe-delimited ingestion tables and simple whitespace tables with
    an immediately preceding year header. A single-value prose row is retained
    for non-revenue validation unless it explicitly names another year. Revenue
    callers require an explicit year even for single-value prose.
    """
    target = normalize_fiscal_year(fiscal_year)
    lines = text.splitlines()
    for label in labels:  # Specific labels (e.g. total revenue) come first.
        matches = []
        for index, line in enumerate(lines):
            position = line.casefold().find(label.casefold())
            if position < 0:
                continue
            tail = line[position + len(label):]
            amounts = _numbers(tail)
            if not amounts:
                continue
            header_index = index - 1
            while header_index >= 0 and not lines[header_index].strip():
                header_index -= 1
            # Our ingestion format preserves the same Headers line for several Rows.
            if "|" in line:
                while header_index >= 0 and re.match(r"Row \d+:", lines[header_index].strip(), re.I):
                    header_index -= 1
            header = lines[header_index] if header_index >= 0 else ""
            header_years = _years(header)
            row_years = _years(line)
            if row_years and set(row_years) != {target}:
                return None
            selected = None
            quote_start = index

            if "|" in line and header_years:
                headers, cells = _cells(header), _cells(line)
                columns = [i for i, cell in enumerate(headers) if _years(cell) == [target]]
                if (len(headers) != len(cells) or len(columns) != 1
                        or len(header_years) != len(set(header_years))):
                    return None
                cell = cells[columns[0]].strip()
                if not re.fullmatch(r"[-+]?\d+(?:,\d+)*(?:\.\d+)?%?", cell):
                    return None
                selected, quote_start = cell, header_index
            elif header_years:
                # Accept only a simple year header, not a prose sentence containing years.
                header_rest = YEAR.sub("", header)
                header_rest = re.sub(r"\b(?:headers|year|years|fy)\b|[\s:|]", "", header_rest, flags=re.I)
                row_rest = NUMBER.sub("", tail)
                row_rest = re.sub(r"[\s|:.,]", "", row_rest)
                if (header_rest or row_rest or len(amounts) != len(header_years)
                        or header_years.count(target) != 1 or len(set(header_years)) != len(header_years)):
                    return None
                selected = amounts[header_years.index(target)]
                quote_start = header_index
            elif len(amounts) == 1:
                if require_year and not row_years:
                    return None
                selected = amounts[0]
            else:
                return None

            quote = "\n".join(lines[quote_start:index + 1]).strip()
            if len(quote) > 1000:
                return None
            matches.append((label, selected, quote))
        if matches:
            # Multiple matching rows could represent different bases or tables.
            return matches[0] if len(matches) == 1 else None
    return None
