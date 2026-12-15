"""Fixed metric calculators over CSV exports.

Numbers in Proof Room come only from these functions, never from model
arithmetic or model-written code. Every result carries the source file's
SHA-256, the CSV line range it read (line 1 = header) and a step-by-step
calculation a founder can check by hand.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path

GROWTH_DEFINITIONS = {
    "average_mom": "Arithmetic mean of month-over-month growth rates",
    "latest_mom": "Growth of the latest month over the month before",
    "cagr": "Compound monthly growth rate between the first and last month",
    "best_month": "Highest single month-over-month rate (a narrow definition)",
}
CHURN_DEFINITIONS = {
    "average_monthly_logo": "Mean share of last month's paying customers who did not pay this month",
    "latest_monthly_logo": "Share of the previous month's paying customers who did not pay in the latest month",
    "worst_monthly_logo": "Highest single-month logo churn rate",
}


@dataclass
class Table:
    path: str
    sha256: str
    header: list[str]
    rows: list[dict]  # each row has "_line": its line number in the file

    @property
    def line_range(self) -> list[int]:
        return [self.rows[0]["_line"], self.rows[-1]["_line"]] if self.rows else [1, 1]


@dataclass
class MetricResult:
    metric: str
    definition: str
    value: float
    unit: str  # "ratio", "eur", "count"
    steps: list[str]
    source: str
    source_sha256: str
    lines: list[int]  # [first, last] CSV lines read, header = line 1
    columns: list[str]
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class MetricError(ValueError):
    """Input does not support the requested calculation (missing column, too little data)."""


# --------------------------------------------------------------------------- loading


def load_table(path: str | Path, data: bytes | None = None) -> Table:
    """Read a CSV file (or its bytes) into a Table. Every row keeps its file line number."""
    path = str(path)
    if data is None:
        data = Path(path).read_bytes()
    text = data.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    rows = []
    for row in reader:
        row = {k.strip(): (v or "").strip() for k, v in row.items() if k is not None}
        row["_line"] = reader.line_num
        rows.append(row)
    return Table(path=path, sha256=hashlib.sha256(data).hexdigest(), header=[h.strip() for h in reader.fieldnames or []], rows=rows)


def _require(table: Table, *cols: str) -> None:
    missing = [c for c in cols if c not in table.header]
    if missing:
        raise MetricError(f"{Path(table.path).name} has no column(s) {missing}; columns are {table.header}")


def _date(s: str) -> dt.date:
    return dt.date.fromisoformat(s[:10])


def _month(s: str) -> str:
    return s[:7]


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _eur(x: float) -> str:
    return f"EUR {x:,.2f}"


def _filter_paid(table: Table, status_col: str | None, paid_values: tuple[str, ...]) -> tuple[list[dict], int]:
    if status_col and status_col in table.header:
        kept = [r for r in table.rows if r[status_col].lower() in paid_values]
        return kept, len(table.rows) - len(kept)
    return list(table.rows), 0


def _result(metric, definition, value, unit, steps, table, columns, **details) -> MetricResult:
    return MetricResult(
        metric=metric,
        definition=definition,
        value=round(value, 6) if isinstance(value, float) else value,
        unit=unit,
        steps=steps,
        source=Path(table.path).name,
        source_sha256=table.sha256,
        lines=table.line_range,
        columns=columns,
        details=details,
    )


# --------------------------------------------------------------------------- revenue


def monthly_revenue(
    table: Table,
    date_col: str = "issued_date",
    amount_col: str = "amount_eur",
    status_col: str | None = "status",
    paid_values: tuple[str, ...] = ("paid",),
) -> tuple["OrderedDict[str, float]", int]:
    """Sum of paid amounts per calendar month, oldest first. Returns (series, excluded_rows)."""
    _require(table, date_col, amount_col)
    rows, excluded = _filter_paid(table, status_col, paid_values)
    totals: dict[str, float] = {}
    for r in rows:
        try:
            totals[_month(r[date_col])] = totals.get(_month(r[date_col]), 0.0) + float(r[amount_col])
        except ValueError:
            raise MetricError(f"line {r['_line']}: cannot read amount '{r[amount_col]}'") from None
    return OrderedDict((m, round(totals[m], 2)) for m in sorted(totals)), excluded


def _mom_rates(series: "OrderedDict[str, float]") -> list[tuple[str, float]]:
    months = list(series)
    out = []
    for prev, cur in zip(months, months[1:]):
        if series[prev] == 0:
            raise MetricError(f"revenue in {prev} is zero; month-over-month growth is undefined")
        out.append((cur, series[cur] / series[prev] - 1))
    return out


def growth(table: Table, definition: str = "average_mom", **cols) -> MetricResult:
    """Revenue growth under one of GROWTH_DEFINITIONS. Details always include every monthly rate."""
    if definition not in GROWTH_DEFINITIONS:
        raise MetricError(f"unknown growth definition '{definition}'; choose from {list(GROWTH_DEFINITIONS)}")
    series, excluded = monthly_revenue(table, **cols)
    if len(series) < 2:
        raise MetricError("growth needs at least two months of data")
    rates = _mom_rates(series)
    months = list(series)
    steps = [f"Monthly paid revenue: " + ", ".join(f"{m} {_eur(v)}" for m, v in series.items())]
    if excluded:
        steps.append(f"Excluded {excluded} non-paid rows (e.g. void invoices)")
    steps.append("MoM rates: " + ", ".join(f"{m} {_pct(r)}" for m, r in rates))
    if definition == "average_mom":
        value = sum(r for _, r in rates) / len(rates)
        steps.append(f"Mean of {len(rates)} rates = {_pct(value)}")
    elif definition == "latest_mom":
        value = rates[-1][1]
        steps.append(f"Latest month {rates[-1][0]}: {_eur(series[months[-1]])} / {_eur(series[months[-2]])} - 1 = {_pct(value)}")
    elif definition == "best_month":
        m, value = max(rates, key=lambda x: x[1])
        steps.append(f"Highest single month: {m} at {_pct(value)}")
    else:
        n = len(months) - 1
        value = (series[months[-1]] / series[months[0]]) ** (1 / n) - 1
        steps.append(f"({_eur(series[months[-1]])} / {_eur(series[months[0]])})^(1/{n}) - 1 = {_pct(value)}")
    best = max(rates, key=lambda x: x[1])
    worst = min(rates, key=lambda x: x[1])
    return _result(
        "revenue_growth",
        definition,
        value,
        "ratio",
        steps,
        table,
        [cols.get("date_col", "issued_date"), cols.get("amount_col", "amount_eur")],
        monthly_revenue={m: v for m, v in series.items()},
        mom_rates={m: round(r, 6) for m, r in rates},
        max_mom={"month": best[0], "rate": round(best[1], 6)},
        min_mom={"month": worst[0], "rate": round(worst[1], 6)},
        months=len(series),
        excluded_rows=excluded,
    )


def revenue(table: Table, period: str = "latest_month", **cols) -> MetricResult:
    """Paid revenue for 'latest_month' (MRR proxy), 'trailing_12m' or 'total'."""
    series, excluded = monthly_revenue(table, **cols)
    if not series:
        raise MetricError("no paid revenue rows")
    months = list(series)
    if period == "latest_month":
        picked = months[-1:]
    elif period == "trailing_12m":
        picked = months[-12:]
    elif period == "total":
        picked = months
    else:
        raise MetricError(f"unknown period '{period}'")
    value = round(sum(series[m] for m in picked), 2)
    steps = [f"Paid revenue for {picked[0]}..{picked[-1]} ({len(picked)} month(s)) = {_eur(value)}"]
    if excluded:
        steps.append(f"Excluded {excluded} non-paid rows")
    if period == "trailing_12m" and len(picked) < 12:
        steps.append(f"Only {len(picked)} months of data available")
    return _result("revenue", period, value, "eur", steps, table, [cols.get("amount_col", "amount_eur")], months=picked, excluded_rows=excluded)


# --------------------------------------------------------------------------- customers & churn


def _customers_by_month(table: Table, date_col, customer_col, status_col, paid_values) -> "OrderedDict[str, set]":
    _require(table, date_col, customer_col)
    rows, _ = _filter_paid(table, status_col, paid_values)
    by: dict[str, set] = {}
    for r in rows:
        by.setdefault(_month(r[date_col]), set()).add(r[customer_col])
    return OrderedDict((m, by[m]) for m in sorted(by))


def paying_customers(
    table: Table,
    month: str | None = None,
    date_col: str = "issued_date",
    customer_col: str = "customer_id",
    status_col: str | None = "status",
    paid_values: tuple[str, ...] = ("paid",),
) -> MetricResult:
    """Distinct customers with at least one paid invoice in a month (latest by default)."""
    by = _customers_by_month(table, date_col, customer_col, status_col, paid_values)
    if not by:
        raise MetricError("no paid rows")
    month = month or list(by)[-1]
    if month not in by:
        raise MetricError(f"no paid invoices in {month}")
    value = len(by[month])
    return _result(
        "paying_customers", f"distinct paying customers in {month}", value, "count",
        [f"Distinct {customer_col} with a paid invoice in {month} = {value}"],
        table, [date_col, customer_col], month=month, by_month={m: len(s) for m, s in by.items()},
    )


def churn(
    table: Table,
    definition: str = "average_monthly_logo",
    date_col: str = "issued_date",
    customer_col: str = "customer_id",
    status_col: str | None = "status",
    paid_values: tuple[str, ...] = ("paid",),
) -> MetricResult:
    """Monthly logo churn: share of last month's paying customers who did not pay this month."""
    if definition not in CHURN_DEFINITIONS:
        raise MetricError(f"unknown churn definition '{definition}'; choose from {list(CHURN_DEFINITIONS)}")
    by = _customers_by_month(table, date_col, customer_col, status_col, paid_values)
    months = list(by)
    if len(months) < 2:
        raise MetricError("churn needs at least two months of data")
    rates = []
    for prev, cur in zip(months, months[1:]):
        lost = len(by[prev] - by[cur])
        rates.append((cur, lost, len(by[prev]), lost / len(by[prev])))
    steps = ["Lost / previous customers: " + ", ".join(f"{m} {l}/{p} = {_pct(r)}" for m, l, p, r in rates)]
    if definition == "average_monthly_logo":
        value = sum(r for *_, r in rates) / len(rates)
        steps.append(f"Mean of {len(rates)} monthly rates = {_pct(value)}")
    elif definition == "latest_monthly_logo":
        value = rates[-1][3]
        steps.append(f"Latest month {rates[-1][0]} = {_pct(value)}")
    else:
        worst = max(rates, key=lambda x: x[3])
        value = worst[3]
        steps.append(f"Highest month {worst[0]} = {_pct(value)}")
    return _result(
        "churn", definition, value, "ratio", steps, table, [date_col, customer_col],
        monthly={m: round(r, 6) for m, _, _, r in rates},
        max_month={"month": max(rates, key=lambda x: x[3])[0], "rate": round(max(r for *_, r in rates), 6)},
    )


def customer_retention(
    table: Table,
    cohort_month: str,
    months_after: int,
    date_col: str = "issued_date",
    customer_col: str = "customer_id",
    status_col: str | None = "status",
    paid_values: tuple[str, ...] = ("paid",),
) -> MetricResult:
    """Share of customers paying in cohort_month who still pay months_after months later."""
    by = _customers_by_month(table, date_col, customer_col, status_col, paid_values)
    months = list(by)
    if cohort_month not in by:
        raise MetricError(f"no paid invoices in {cohort_month}")
    idx = months.index(cohort_month) + months_after
    if idx >= len(months):
        raise MetricError(f"data ends at {months[-1]}; cannot look {months_after} months after {cohort_month}")
    later = months[idx]
    kept = len(by[cohort_month] & by[later])
    value = kept / len(by[cohort_month])
    return _result(
        "customer_retention", f"{cohort_month} cohort still paying in {later}", value, "ratio",
        [f"{kept} of {len(by[cohort_month])} customers paying in {cohort_month} also paid in {later} = {_pct(value)}"],
        table, [date_col, customer_col], cohort=cohort_month, later_month=later,
    )


# --------------------------------------------------------------------------- users


def signups(table: Table, as_of: str | None = None, signup_col: str = "signup_date") -> MetricResult:
    """Total sign-ups (rows with a sign-up date on or before as_of)."""
    _require(table, signup_col)
    rows = [r for r in table.rows if r[signup_col] and (as_of is None or r[signup_col][:10] <= as_of)]
    value = len(rows)
    return _result(
        "signups", f"all sign-ups up to {as_of or 'end of file'}", value, "count",
        [f"Rows with a {signup_col}" + (f" on or before {as_of}" if as_of else "") + f" = {value:,}"],
        table, [signup_col],
    )


def active_users(
    table: Table,
    as_of: str | None = None,
    window_days: int = 30,
    activity_col: str = "last_active_date",
) -> MetricResult:
    """Users whose last activity falls within window_days ending on as_of (default: latest activity date)."""
    _require(table, activity_col)
    dates = [_date(r[activity_col]) for r in table.rows if r[activity_col]]
    if not dates:
        raise MetricError("no activity dates")
    end = _date(as_of) if as_of else max(dates)
    start = end - dt.timedelta(days=window_days - 1)
    value = sum(1 for d in dates if start <= d <= end)
    return _result(
        "active_users", f"active in the {window_days} days {start}..{end}", value, "count",
        [f"Users with {activity_col} between {start} and {end} = {value:,} (of {len(dates):,} users)"],
        table, [activity_col], window=[start.isoformat(), end.isoformat()], total_users=len(dates),
        share_of_users=round(value / len(dates), 6),
    )


def user_retention(
    table: Table,
    as_of: str | None = None,
    min_age_days: int = 90,
    window_days: int = 30,
    signup_col: str = "signup_date",
    activity_col: str = "last_active_date",
) -> MetricResult:
    """Share of users who signed up at least min_age_days ago and are still active in the window."""
    _require(table, signup_col, activity_col)
    end = _date(as_of) if as_of else max(_date(r[activity_col]) for r in table.rows if r[activity_col])
    cutoff = end - dt.timedelta(days=min_age_days)
    start = end - dt.timedelta(days=window_days - 1)
    cohort = [r for r in table.rows if r[signup_col] and _date(r[signup_col]) <= cutoff]
    if not cohort:
        raise MetricError(f"no users signed up on or before {cutoff}")
    kept = sum(1 for r in cohort if r[activity_col] and start <= _date(r[activity_col]) <= end)
    value = kept / len(cohort)
    return _result(
        "user_retention", f"users older than {min_age_days} days active in {start}..{end}", value, "ratio",
        [f"{kept:,} of {len(cohort):,} users who signed up by {cutoff} were active {start}..{end} = {_pct(value)}"],
        table, [signup_col, activity_col],
    )
