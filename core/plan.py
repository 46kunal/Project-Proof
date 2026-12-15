"""Stage 2: per-claim investigation plan.

The model proposes, for every testable claim, what evidence would PROVE it and
what would DISPROVE it, and which fixed tool to run with which parameters.
Code then validates the plan against the tool catalogue, the uploaded files
and their columns, and fills in safe defaults where the model was wrong or
silent. The founder edits the result at checkpoint 1.

The model sees claim quotes, CSV column names and repo file paths only: never
the data rows or the code itself.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from core.extract import Claim
from core.guard import UNTRUSTED_NOTICE, fence
from core.llm import LLMClient, register_mock
from tools.metrics import CHURN_DEFINITIONS, GROWTH_DEFINITIONS, Table
from tools.repo import Repo

TASK = "plan"
MAX_PATTERN_LEN = 200

# Fixed metric tools: parameter choices, the columns each one reads and the unit of its claimed value.
METRIC_TOOLS: dict[str, dict] = {
    "growth": {"choices": {"definition": list(GROWTH_DEFINITIONS)}, "columns": {"date_col": "issued_date", "amount_col": "amount_eur"}, "unit": "percent"},
    "revenue": {"choices": {"period": ["latest_month", "trailing_12m", "total"]}, "columns": {"date_col": "issued_date", "amount_col": "amount_eur"}, "unit": "eur"},
    "paying_customers": {"choices": {}, "columns": {"date_col": "issued_date", "customer_col": "customer_id"}, "unit": "count"},
    "churn": {"choices": {"definition": list(CHURN_DEFINITIONS)}, "columns": {"date_col": "issued_date", "customer_col": "customer_id"}, "unit": "percent"},
    "signups": {"choices": {}, "columns": {"signup_col": "signup_date"}, "unit": "count"},
    "active_users": {"choices": {}, "columns": {"activity_col": "last_active_date"}, "unit": "count"},
    "user_retention": {"choices": {}, "columns": {"signup_col": "signup_date", "activity_col": "last_active_date"}, "unit": "percent"},
}
DEFAULT_TOOL = {
    "growth": "growth", "revenue": "revenue", "customers": "paying_customers", "users": "signups",
    "active_users": "active_users", "retention": "user_retention", "churn": "churn",
}
DEFAULT_PARAMS = {"growth": {"definition": "average_mom"}, "churn": {"definition": "average_monthly_logo"}, "revenue": {"period": "latest_month"}}
COMPARISONS = {"gte": "at least", "lte": "at most", "approx": "about"}

SCHEMA = {
    "type": "object",
    "required": ["items"],
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["claim_id", "prove", "disprove"],
                "properties": {
                    "claim_id": {"type": "string"},
                    "prove": {"type": "string", "maxLength": 600},
                    "disprove": {"type": "string", "maxLength": 600},
                    "metric": {
                        "type": ["object", "null"],
                        "properties": {
                            "tool": {"enum": list(METRIC_TOOLS)},
                            "file": {"type": "string"},
                            "params": {"type": "object"},
                            "columns": {"type": "object", "additionalProperties": {"type": "string"}},
                            "claimed_value": {"type": ["number", "null"]},
                            "comparison": {"enum": list(COMPARISONS) + [None]},
                        },
                    },
                    "product": {
                        "type": ["object", "null"],
                        "properties": {
                            "prove_patterns": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
                            "disprove_patterns": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
                            "function_patterns": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
                            "dependencies": {"type": "array", "items": {"type": "string"}, "maxItems": 10},
                            "items": {"type": "array", "items": {"type": "string"}, "maxItems": 10},
                        },
                    },
                },
            },
        }
    },
}

SYSTEM = f"""You plan how to check claims from a startup pitch deck against the founder's own files.
Return one JSON object and nothing else. You do not run anything and you do not judge the claims.

For every claim give:
- "prove": what evidence would show the claim is true.
- "disprove": what evidence would show it is false or overstated. Think like a sceptical investor: other reasonable definitions, a single good month presented as a trend, sign-ups presented as users, plans presented as features.
- For metric claims, "metric": {{"tool", "file", "params", "columns", "claimed_value", "comparison"}}.
  Tools and their parameters:
{chr(10).join(f"    {name}: params {spec['choices'] or '{}'}; columns {spec['columns']}; claimed_value unit {spec['unit']}" for name, spec in METRIC_TOOLS.items())}
  "file" must be one of the CSV files listed. "columns" maps each column parameter to a real column name of that file.
  "claimed_value" is the number in the deck (percent as 40 for 40%), "comparison" is gte (at least), lte (at most) or approx (about).
- For product claims, "product": regex "prove_patterns" and "disprove_patterns" to search the code (case-insensitive),
  "function_patterns" (function or class names), "dependencies" (package names) and "items" (each named thing the claim says exists, e.g. each integration).

{UNTRUSTED_NOTICE}

Output shape:
{{"items": [{{"claim_id": "C01", "prove": "...", "disprove": "...", "metric": {{...}} or null, "product": {{...}} or null}}]}}"""


@dataclass
class PlanItem:
    claim_id: str
    kind: str  # "metric" or "product"
    include: bool = True
    prove: str = ""
    disprove: str = ""
    # metric
    tool: str | None = None
    file: str | None = None
    params: dict = field(default_factory=dict)
    columns: dict = field(default_factory=dict)
    claimed_value: float | None = None
    comparison: str | None = None
    # product
    prove_patterns: list[str] = field(default_factory=list)
    disprove_patterns: list[str] = field(default_factory=list)
    function_patterns: list[str] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)
    items: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # what code changed or doubts

    @property
    def unit(self) -> str:
        return METRIC_TOOLS[self.tool]["unit"] if self.tool else ""

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- helpers

_NUM_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*([kKmMbB](?![a-zA-Z]))?")


def numbers_in(text: str) -> list[float]:
    """Numbers written in text, with k/M/B suffixes expanded ('10k' -> 10000, '€40B' -> 4e10)."""
    out = []
    for m in _NUM_RE.finditer(text):
        try:
            v = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        mult = {"k": 1e3, "m": 1e6, "b": 1e9}.get((m.group(2) or "").lower(), 1)
        out.append(v * mult)
    return out


def value_in_quote(value: float, quote: str) -> bool:
    return any(abs(n - value) <= 1e-9 * max(1.0, abs(value)) for n in numbers_in(quote))


def guess_comparison(quote: str) -> str:
    q = quote.lower()
    if re.search(r"\b(below|under|less than|at most|no more than|max(imum)?)\b|<", q):
        return "lte"
    if re.search(r"\b(reached|exactly|equals?|stands at|totals?|totalled)\b", q) and not re.search(r"\b(over|more than|above|at least)\b|\+", q):
        return "approx"
    return "gte"


def valid_pattern(p: str) -> str | None:
    """Return an error message if the regex is unusable, else None."""
    if not p or len(p) > MAX_PATTERN_LEN:
        return f"pattern empty or longer than {MAX_PATTERN_LEN} characters"
    try:
        re.compile(p)
    except re.error as e:
        return f"invalid regex: {e}"
    return None


def _compatible_file(tool: str, columns: dict, tables: dict[str, Table]) -> str | None:
    needed = [columns.get(k, v) for k, v in METRIC_TOOLS[tool]["columns"].items()]
    for name, t in tables.items():
        if all(c in t.header for c in needed):
            return name
    return None


def split_items(quote: str) -> list[str]:
    """'Integrates with Stripe, Xero and QuickBooks.' -> ['Stripe', 'Xero', 'QuickBooks']"""
    m = re.search(r"\b(with|to|for|including)\b(.+)$", quote, re.I)
    tail = (m.group(2) if m else quote).strip().rstrip(".")
    parts = re.split(r",\s*|\s+and\s+|\s*&\s*", tail)
    return [p.strip() for p in parts if p.strip() and len(p.strip()) < 40]


# --------------------------------------------------------------------------- validation


def validate_item(item: PlanItem, claim: Claim, tables: dict[str, Table]) -> PlanItem:
    """Repair or reject parts of a plan item. Every change is written to item.notes."""
    if item.kind == "metric":
        if item.tool not in METRIC_TOOLS:
            fallback = DEFAULT_TOOL.get(claim.claim_type)
            item.notes.append(f"Tool '{item.tool}' is not available; using '{fallback}'.")
            item.tool = fallback
        spec = METRIC_TOOLS[item.tool]
        # parameters: only known ones, only allowed values
        clean = {}
        for k, choices in spec["choices"].items():
            v = item.params.get(k)
            if v in choices:
                clean[k] = v
            else:
                clean[k] = DEFAULT_PARAMS.get(item.tool, {}).get(k, choices[0])
                if v is not None:
                    item.notes.append(f"'{v}' is not a valid {k}; using '{clean[k]}'.")
        if item.tool == "active_users":
            try:
                clean["window_days"] = max(1, min(365, int(item.params.get("window_days", 30))))
            except (TypeError, ValueError):
                clean["window_days"] = 30
        item.params = clean
        # columns: only known parameters
        item.columns = {k: v for k, v in item.columns.items() if k in spec["columns"] and v != spec["columns"][k]}
        # file must exist and have the columns
        if item.file not in tables or _compatible_file(item.tool, item.columns, {item.file: tables[item.file]}) is None:
            found = _compatible_file(item.tool, item.columns, tables) or _compatible_file(item.tool, {}, tables)
            if found and found != item.file:
                item.notes.append(f"Using {found} (has the columns {item.tool} needs).")
                if _compatible_file(item.tool, item.columns, {found: tables[found]}) is None:
                    item.columns = {}
            elif not found:
                item.notes.append(f"No uploaded CSV has the columns {list(spec['columns'].values())}; map them or upload the file.")
            item.file = found
        if item.claimed_value is not None and not value_in_quote(item.claimed_value, claim.quote):
            item.notes.append(f"Claimed value {item.claimed_value:g} does not appear in the quote; check it.")
        if item.claimed_value is None:
            nums = numbers_in(claim.quote)
            if nums:
                item.claimed_value = nums[0]
                item.notes.append(f"Claimed value read from the quote: {nums[0]:g}.")
        if item.comparison not in COMPARISONS:
            item.comparison = guess_comparison(claim.quote)
    else:
        for name in ("prove_patterns", "disprove_patterns", "function_patterns"):
            kept = []
            for p in getattr(item, name):
                err = valid_pattern(p)
                if err:
                    item.notes.append(f"Dropped pattern {p!r}: {err}.")
                else:
                    kept.append(p)
            setattr(item, name, kept)
        item.dependencies = [d.strip().lower() for d in item.dependencies if d.strip()][:10]
        item.items = [i.strip() for i in item.items if i.strip()][:10]
        if not item.prove_patterns and not item.items:
            item.notes.append("No search patterns: the claim will be UNPROVEN unless you add some.")
    return item


def default_item(claim: Claim, tables: dict[str, Table]) -> PlanItem:
    """Safe plan used by the mock provider and when the model skips a claim."""
    t = claim.claim_type
    if claim.category == "metric":
        tool = DEFAULT_TOOL[t]
        item = PlanItem(
            claim.id, "metric", tool=tool, params=dict(DEFAULT_PARAMS.get(tool, {})),
            claimed_value=(numbers_in(claim.quote) or [None])[0], comparison=guess_comparison(claim.quote),
            prove=f"{tool} computed from the CSV meets the claimed value under the usual definition.",
            disprove="Value falls short under the usual definition, or holds only under a narrow one (single best month, sign-ups instead of active users).",
        )
        item.file = _compatible_file(tool, {}, tables)
        return item
    presets = {
        "encryption": dict(
            prove_patterns=[r"end.?to.?end|\be2ee?\b", r"nacl|libsodium|tweetnacl|signal.?protocol", r"encrypt|decrypt"],
            disprove_patterns=[r"\bssl\b|\btls\b|https"],
            dependencies=["pynacl", "cryptography", "libsodium", "tweetnacl"],
            prove="Client-side encryption code (key generation, encrypt/decrypt before upload) or an E2E library.",
            disprove="Only transport security (TLS/HTTPS) and plaintext storage.",
        ),
        "integration": dict(
            items=split_items(claim.quote), dependencies=[i.lower().replace(" ", "") for i in split_items(claim.quote)],
            prove="Working client code or an SDK dependency for each named product.",
            disprove="A named product appears only in comments, docs or a roadmap.",
        ),
        "realtime": dict(
            prove_patterns=[r"websocket", r"broadcast|publish|subscribe", r"server.?sent events|eventsource|socket\.io"],
            disprove_patterns=[r"setinterval|\bpoll(ing)?\b|refresh every|cron"],
            function_patterns=[r"sync|broadcast"], dependencies=["websockets", "socket.io", "socketio"],
            prove="A push channel (WebSockets, SSE) that sends changes to clients when they happen.",
            disprove="Polling on a timer or batch jobs instead of push.",
        ),
        "compliance": dict(
            prove_patterns=[r"soc.?2|iso.?27001", r"audit.?log", r"access.?review"],
            prove="An audit report or controls such as audit logging and access reviews.",
            disprove="No audit report and no controls in the code. Code alone cannot prove an attestation.",
        ),
    }
    preset = presets.get(t, {})
    item = PlanItem(claim.id, "product", **preset)
    if t == "integration":
        item.prove_patterns = [re.escape(i).replace(r"\ ", r"\s*") for i in item.items]
    return item


def from_model(raw: dict, claim: Claim) -> PlanItem:
    kind = "metric" if claim.category == "metric" else "product"
    item = PlanItem(claim.id, kind, prove=raw.get("prove", ""), disprove=raw.get("disprove", ""))
    if kind == "metric":
        m = raw.get("metric") or {}
        item.tool = m.get("tool") or DEFAULT_TOOL.get(claim.claim_type)
        item.file, item.params, item.columns = m.get("file"), m.get("params") or {}, m.get("columns") or {}
        item.claimed_value, item.comparison = m.get("claimed_value"), m.get("comparison")
    else:
        p = raw.get("product") or {}
        for k in ("prove_patterns", "disprove_patterns", "function_patterns", "dependencies", "items"):
            setattr(item, k, list(p.get(k) or []))
    return item


# --------------------------------------------------------------------------- stage


def build_prompt(claims: list[Claim], tables: dict[str, Table], repo: Repo | None) -> str:
    parts = ["Claims to plan:"]
    parts.append(fence("\n".join(f"{c.id} [{c.claim_type}] {c.quote}" for c in claims), "claims from deck"))
    parts.append("CSV files (column names and row counts only):")
    for name, t in tables.items() or []:
        parts.append(f"- {name}: columns {t.header}, {len(t.rows)} rows")
    if not tables:
        parts.append("- none uploaded")
    if repo:
        files = repo.files()
        parts.append(f"Repository files ({len(files)}):")
        parts.append(fence("\n".join(files[:300]), "repo file list"))
        parts.append("Declared dependencies: " + ", ".join(sorted({d.name for d in repo.dependencies()})))
    else:
        parts.append("No repository uploaded.")
    return "\n".join(parts)


def make_plan(claims: list[Claim], tables: dict[str, Table], repo: Repo | None, llm: LLMClient) -> dict[str, PlanItem]:
    testable = [c for c in claims if c.testable]
    if not testable:
        return {}
    out = llm.call(
        TASK, SYSTEM, build_prompt(testable, tables, repo), SCHEMA,
        context={"claims": [c.to_dict() for c in testable], "tables": {n: t.header for n, t in tables.items()}},
    )
    by_id = {r["claim_id"]: r for r in out.get("items", [])}
    plan: dict[str, PlanItem] = {}
    for c in testable:
        if c.id in by_id:
            item = from_model(by_id[c.id], c)
        else:
            item = default_item(c, tables)
            item.notes.append("The model gave no plan for this claim; a default plan is used.")
        if c.category == "product" and repo is None:
            item.notes.append("No repository uploaded: product claims will be UNPROVEN.")
        plan[c.id] = validate_item(item, c, tables)
    return plan


@register_mock(TASK)
def mock_plan(context: dict) -> dict:
    claims = [Claim(**c) for c in context.get("claims", [])]
    tables = {n: Table(n, "", h, []) for n, h in context.get("tables", {}).items()}
    items = []
    for c in claims:
        d = default_item(c, tables)
        entry = {"claim_id": c.id, "prove": d.prove, "disprove": d.disprove}
        if d.kind == "metric":
            entry["metric"] = {"tool": d.tool, "file": d.file, "params": d.params, "columns": {}, "claimed_value": d.claimed_value, "comparison": d.comparison}
        else:
            entry["product"] = {k: getattr(d, k) for k in ("prove_patterns", "disprove_patterns", "function_patterns", "dependencies", "items")}
        items.append(entry)
    return {"items": items}
