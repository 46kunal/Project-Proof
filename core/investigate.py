"""Stage 3: run the fixed tools from the approved plan and record evidence.

No model is involved here. For metric claims the founder's chosen definition
is computed, plus code-defined alternative definitions (so a claim that only
holds under a narrow definition is caught). Comparisons between the claimed
and measured value are made by code. For product claims the repository is
searched read-only; every hit is classified as code, comment, docs or test,
and lines flagged as text addressed to an AI are ignored.

Every finding becomes an EvidenceRecord in the Ledger, which checks the file
hash and that any quote appears verbatim in the cited lines.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from core.extract import Claim
from core.guard import InjectionFlag
from core.ledger import MIN_QUOTE_CHARS, EvidenceRecord, Ledger, normalize
from core.plan import COMPARISONS, METRIC_TOOLS, PlanItem
from tools import metrics as M
from tools.repo import Repo, RepoError

ROUNDING_TOLERANCE = 0.025  # "10,000 users" with 9,812 is close, not exact
APPROX_TOLERANCE = 0.02
MAX_HITS_PER_PATTERN = 30
MAX_RECORDS_PER_CLAIM = 40

# Alternative definitions computed for every metric claim, whatever the founder chose.
ALTERNATIVES: dict[str, list[tuple[str, dict]]] = {
    "growth": [("growth", {"definition": d}) for d in M.GROWTH_DEFINITIONS],
    "churn": [("churn", {"definition": d}) for d in M.CHURN_DEFINITIONS],
    "signups": [("active_users", {"window_days": 30})],
    "active_users": [("signups", {})],
    "revenue": [], "paying_customers": [], "user_retention": [],
}
VERDICTS = ["SUPPORTED", "CONTRADICTED", "PARTIAL", "UNPROVEN", "UNTESTABLE"]


@dataclass
class Comparison:
    tool: str
    definition: str
    measured: float  # display units: percent as 12.0, counts, EUR
    claimed: float | None
    comparison: str | None
    status: str  # "holds", "close", "fails", "no claim"
    primary: bool
    evidence_id: str


@dataclass
class Coverage:
    item: str
    found: bool
    evidence_ids: list[str]
    mentions: list[str]  # non-code mentions, e.g. "tallyroot/integrations/__init__.py:10 (comment)"


@dataclass
class Investigation:
    claim_id: str
    evidence_ids: list[str] = field(default_factory=list)
    comparisons: list[Comparison] = field(default_factory=list)
    coverage: list[Coverage] = field(default_factory=list)
    code_verdict: str = "UNPROVEN"  # computed by code; authoritative input for metric claims
    notes: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- metrics


def run_metric(tool: str, table: M.Table, params: dict, columns: dict) -> M.MetricResult:
    cols = {**METRIC_TOOLS[tool]["columns"], **columns}
    if tool == "growth":
        return M.growth(table, params.get("definition", "average_mom"), date_col=cols["date_col"], amount_col=cols["amount_col"])
    if tool == "revenue":
        return M.revenue(table, params.get("period", "latest_month"), date_col=cols["date_col"], amount_col=cols["amount_col"])
    if tool == "paying_customers":
        return M.paying_customers(table, date_col=cols["date_col"], customer_col=cols["customer_col"])
    if tool == "churn":
        return M.churn(table, params.get("definition", "average_monthly_logo"), date_col=cols["date_col"], customer_col=cols["customer_col"])
    if tool == "signups":
        return M.signups(table, signup_col=cols["signup_col"])
    if tool == "active_users":
        return M.active_users(table, window_days=int(params.get("window_days", 30)), activity_col=cols["activity_col"])
    if tool == "user_retention":
        return M.user_retention(table, signup_col=cols["signup_col"], activity_col=cols["activity_col"])
    raise M.MetricError(f"unknown tool {tool}")


def display_value(result: M.MetricResult) -> float:
    return round(result.value * 100, 2) if result.unit == "ratio" else result.value


def fmt(value: float, unit: str) -> str:
    if unit in ("percent", "ratio"):
        return f"{value:.2f}%"
    if unit == "eur":
        return f"EUR {value:,.2f}"
    return f"{value:,.0f}"


def compare(measured: float, claimed: float | None, how: str | None) -> str:
    if claimed is None or how not in COMPARISONS:
        return "no claim"
    if how == "gte":
        return "holds" if measured >= claimed else "close" if measured >= claimed * (1 - ROUNDING_TOLERANCE) else "fails"
    if how == "lte":
        return "holds" if measured <= claimed else "close" if measured <= claimed * (1 + ROUNDING_TOLERANCE) else "fails"
    rel = abs(measured - claimed) / max(abs(claimed), 1e-9)
    return "holds" if rel <= APPROX_TOLERANCE else "close" if rel <= 0.10 else "fails"


def metric_code_verdict(comps: list[Comparison]) -> str:
    primary = next((c for c in comps if c.primary), None)
    if primary is None or primary.status == "no claim":
        return "UNPROVEN"
    if primary.status == "holds":
        return "SUPPORTED"
    if primary.status == "close":
        return "PARTIAL"
    if any(c.status in ("holds", "close") for c in comps if not c.primary):
        return "PARTIAL"
    return "CONTRADICTED"


def investigate_metric(claim: Claim, item: PlanItem, tables: dict[str, M.Table], ledger: Ledger) -> Investigation:
    inv = Investigation(claim.id)
    table = tables.get(item.file or "")
    if table is None:
        inv.errors.append(f"No CSV file for {item.tool}; upload one or pick a file at checkpoint 1.")
        return inv
    unit = METRIC_TOOLS[item.tool]["unit"]
    runs = [(item.tool, item.params, True)]
    for tool, params in ALTERNATIVES.get(item.tool, []):
        if tool == item.tool and params == {k: item.params.get(k) for k in params}:
            continue
        runs.append((tool, params, False))

    for tool, params, primary in runs:
        try:
            res = run_metric(tool, table, params, item.columns if tool == item.tool else {})
        except M.MetricError as e:
            (inv.errors if primary else inv.notes).append(f"{tool} {params or ''}: {e}")
            continue
        measured = display_value(res)
        # Alternatives of another tool (sign-ups vs active users) compare against the same claimed number.
        status = compare(measured, item.claimed_value, item.comparison)
        claimed_txt = f"{COMPARISONS[item.comparison]} {fmt(item.claimed_value, unit)}" if item.claimed_value is not None and item.comparison else "no claimed value"
        verdict_txt = {"holds": "holds", "close": "close but short", "fails": "does not hold", "no claim": "not compared"}[status]
        summary = f"{tool} ({res.definition}) = {fmt(measured, unit if res.unit != 'ratio' else 'percent')}; claim says {claimed_txt}: {verdict_txt}."
        if tool == "growth":
            summary += f" Monthly rates range {res.details['min_mom']['rate'] * 100:.2f}% ({res.details['min_mom']['month']}) to {res.details['max_mom']['rate'] * 100:.2f}% ({res.details['max_mom']['month']})."
        rec = ledger.add(
            EvidenceRecord(
                claim.id, f"metrics.{tool}", res.source, res.source_sha256, res.lines, summary,
                stance="supports" if status == "holds" else "contradicts" if status == "fails" else "context",
                result={**res.to_dict(), "primary": primary},
            ),
            source_sha256=table.sha256,
        )
        if rec is None:
            inv.errors.append(f"Evidence for {tool} failed verification.")
            continue
        inv.evidence_ids.append(rec.id)
        inv.comparisons.append(Comparison(tool, res.definition, measured, item.claimed_value, item.comparison, status, primary, rec.id))
    inv.code_verdict = metric_code_verdict(inv.comparisons)
    return inv


# --------------------------------------------------------------------------- product (repo)


def _kind(repo: Repo, path: str, line: int) -> str:
    if re.search(r"(^|/)(tests?|spec|__tests__)/|(^|/)test_[^/]*$|_test\.\w+$", path):
        return "test"
    return repo.line_kind(path, line)


def investigate_product(claim: Claim, item: PlanItem, repo: Repo | None, ledger: Ledger, flags: list[InjectionFlag]) -> Investigation:
    inv = Investigation(claim.id)
    if repo is None:
        inv.errors.append("No repository uploaded.")
        return inv
    flagged = {(f.source, f.line) for f in flags}
    seen: set[tuple] = set()
    ignored = 0

    def add_hit(path: str, line_from: int, line_to: int, text: str, role: str, tool: str, extra: dict) -> str | None:
        nonlocal ignored
        if any((path, l) in flagged for l in range(line_from, line_to + 1)):
            ignored += 1
            return None
        key = (path, line_from, role)
        if key in seen or len(inv.evidence_ids) >= MAX_RECORDS_PER_CLAIM:
            return None
        seen.add(key)
        kind = _kind(repo, path, line_from)
        stance = "context"
        if kind == "code" and role in ("prove", "item", "function", "dependency"):
            stance = "supports"
        elif kind == "code" and role == "disprove":
            stance = "contradicts"
        quote = text.strip()
        rec = ledger.add(
            EvidenceRecord(
                claim.id, tool, path, repo.sha256(path), [line_from, line_to],
                f"{role}: {extra.get('what', '')} in {kind} at {path}:{line_from}",
                stance=stance, quote=quote if len(normalize(quote)) >= MIN_QUOTE_CHARS else None,
                result={"role": role, "kind": kind, **extra},
            ),
            source_lines=repo.read_lines(path), source_sha256=repo.sha256(path),
        )
        if rec:
            inv.evidence_ids.append(rec.id)
            return rec.id
        return None

    try:
        for role, patterns in (("prove", item.prove_patterns), ("disprove", item.disprove_patterns)):
            for p in patterns:
                hits = repo.search(p, max_hits=MAX_HITS_PER_PATTERN)
                if not hits:
                    inv.notes.append(f"/{p}/ ({role}): no matches.")
                for h in hits:
                    add_hit(h.path, h.line, h.line, h.text, role, "repo.search", {"pattern": p, "what": f"/{p}/"})
        for p in item.function_patterns:
            for f in repo.functions(p):
                add_hit(f.path, f.start_line, f.end_line, repo.read_lines(f.path, f.start_line, f.start_line)[0], "function",
                        "repo.functions", {"pattern": p, "what": f"{f.kind} {f.qualname}", "signature": f.signature})
        declared = repo.dependencies()
        norm = lambda s: re.sub(r"[-_. ]", "", s.lower())
        for want in item.dependencies:
            matches = [d for d in declared if norm(d.name) == norm(want)]
            for d in matches:
                add_hit(d.manifest, d.line, d.line, repo.read_lines(d.manifest, d.line, d.line)[0], "dependency",
                        "repo.dependencies", {"what": f"dependency {d.name} {d.spec}"})
        for name in item.items:
            rx = re.escape(name).replace(r"\ ", r"\s*")
            ids, mentions = [], []
            for h in repo.search(rx, max_hits=MAX_HITS_PER_PATTERN):
                kind = _kind(repo, h.path, h.line)
                if kind == "code":
                    rid = add_hit(h.path, h.line, h.line, h.text, "item", "repo.search", {"pattern": rx, "what": name})
                    if rid:
                        ids.append(rid)
                elif (h.path, h.line) not in flagged:
                    mentions.append(f"{h.path}:{h.line} ({kind})")
                    add_hit(h.path, h.line, h.line, h.text, "item", "repo.search", {"pattern": rx, "what": name})
            for d in declared:
                if norm(name) in norm(d.name):
                    rid = add_hit(d.manifest, d.line, d.line, repo.read_lines(d.manifest, d.line, d.line)[0], "dependency",
                                  "repo.dependencies", {"what": f"dependency {d.name}"})
                    if rid:
                        ids.append(rid)
            inv.coverage.append(Coverage(name, bool(ids), ids, mentions))
    except RepoError as e:
        inv.errors.append(str(e))
    if ignored:
        inv.notes.append(f"Ignored {ignored} match(es) in text addressed to an AI.")
    inv.code_verdict = product_heuristic(inv, ledger)
    return inv


def product_heuristic(inv: Investigation, ledger: Ledger) -> str:
    """Rough code-side reading of product evidence. Used by the mock provider, never overrides the model."""
    if inv.coverage:
        found = sum(c.found for c in inv.coverage)
        return "SUPPORTED" if found == len(inv.coverage) else "PARTIAL" if found else "UNPROVEN"
    recs = [r for r in ledger.records if r.id in inv.evidence_ids]
    if any(r.stance == "supports" and r.result.get("role") == "prove" for r in recs):
        return "SUPPORTED"
    if any(r.stance == "contradicts" for r in recs):
        return "CONTRADICTED"
    return "UNPROVEN"


def investigate(claim: Claim, item: PlanItem, tables: dict[str, M.Table], repo: Repo | None, ledger: Ledger, flags: list[InjectionFlag]) -> Investigation:
    if item.kind == "metric":
        return investigate_metric(claim, item, tables, ledger)
    return investigate_product(claim, item, repo, ledger, flags)
