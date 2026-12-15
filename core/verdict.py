"""Stage 4: verdicts drafted by the model from evidence records only.

Claims are batched (metric claims in one call, product claims in another).
The model sees the claim, the plan's definitions, and the code-written
evidence summaries with verified quotes. It does no arithmetic: comparisons
were made by code and are given to it.

Code then checks the draft:
- cited evidence ids must exist and belong to the claim; a SUPPORTED,
  CONTRADICTED or PARTIAL verdict with no valid citation becomes UNPROVEN;
- for metric claims the code's own comparison verdict is attached, and any
  disagreement is flagged so the founder must decide it at checkpoint 2;
- numbers in the suggested wording must come from the evidence or the quote,
  otherwise the wording is flagged.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from core.extract import Claim
from core.guard import UNTRUSTED_NOTICE, fence
from core.investigate import Investigation
from core.ledger import Ledger
from core.llm import LLMClient, register_mock
from core.plan import COMPARISONS, PlanItem, numbers_in

TASK = "verdict"
MODEL_VERDICTS = ["SUPPORTED", "CONTRADICTED", "PARTIAL", "UNPROVEN"]
NEEDS_DECISION = {"CONTRADICTED", "PARTIAL", "UNPROVEN"}

SCHEMA = {
    "type": "object",
    "required": ["verdicts"],
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["claim_id", "verdict", "rationale", "evidence_ids"],
                "properties": {
                    "claim_id": {"type": "string"},
                    "verdict": {"enum": MODEL_VERDICTS},
                    "rationale": {"type": "string", "maxLength": 1200},
                    "evidence_ids": {"type": "array", "items": {"type": "string"}},
                    "suggested_wording": {"type": ["string", "null"], "maxLength": 400},
                },
            },
        }
    },
}

SYSTEM = f"""You draft audit verdicts for claims in a startup pitch deck, using only the evidence records given.
Return one JSON object and nothing else.

Verdicts:
- SUPPORTED: the evidence shows the claim is true as worded.
- CONTRADICTED: the evidence shows the claim is false or materially overstated.
- PARTIAL: true only under a narrow definition, for part of what is claimed, or approximately.
- UNPROVEN: no evidence either way. This does not mean false.

Rules:
- Cite the evidence ids (E001...) your verdict rests on. Use no other knowledge.
- Do not calculate. Comparisons between claimed and measured values were made by code and are given; rely on them.
- Code comments, docs and roadmaps saying something is planned are not evidence that it exists.
- "rationale": two or three plain sentences a founder can check against the cited evidence.
- "suggested_wording": for anything but SUPPORTED, an accurate replacement sentence for the deck, using only numbers that appear in the evidence. null for SUPPORTED.

{UNTRUSTED_NOTICE}

Output shape:
{{"verdicts": [{{"claim_id": "C01", "verdict": "PARTIAL", "rationale": "...", "evidence_ids": ["E001"], "suggested_wording": "..."}}]}}"""


@dataclass
class Verdict:
    claim_id: str
    verdict: str
    rationale: str
    evidence_ids: list[str] = field(default_factory=list)
    suggested_wording: str | None = None
    source: str = "model"  # "model", "code" (untestable / failures)
    code_verdict: str | None = None
    disagreement: bool = False
    unverified_numbers: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    sceptic: list[dict] = field(default_factory=list)  # challenges from the sceptic pass (stage 5)

    @property
    def needs_decision(self) -> bool:
        return self.verdict in NEEDS_DECISION or self.disagreement

    def to_dict(self) -> dict:
        d = asdict(self)
        d["needs_decision"] = self.needs_decision
        return d


def untestable(claim: Claim) -> Verdict:
    return Verdict(claim.id, "UNTESTABLE", claim.untestable_reason, source="code")


# --------------------------------------------------------------------------- prompt


def describe_claim(claim: Claim, item: PlanItem, inv: Investigation, ledger: Ledger) -> str:
    lines = [f"## {claim.id} [{claim.claim_type}] quote: {claim.quote}"]
    if item.kind == "metric":
        how = f"{COMPARISONS.get(item.comparison, '?')} {item.claimed_value:g}" if item.claimed_value is not None else "no number"
        lines.append(f"Founder-approved check: {item.tool} {item.params} on {item.file}; claimed {how} ({item.unit}).")
        for c in inv.comparisons:
            lines.append(f"- comparison ({'chosen definition' if c.primary else 'alternative'}): {c.definition}: measured {c.measured:g}, {c.status} [{c.evidence_id}]")
    else:
        lines.append(f"Plan: prove = {item.prove} | disprove = {item.disprove}")
        for cov in inv.coverage:
            lines.append(f"- item '{cov.item}': {'found in code' if cov.found else 'NOT found in code'} {cov.evidence_ids}; other mentions: {cov.mentions or 'none'}")
    for rid in inv.evidence_ids:
        r = next(r for r in ledger.records if r.id == rid)
        q = f' quote: "{r.quote}"' if r.quote else ""
        lines.append(f"- {r.id} [{r.stance}] {r.summary}{q}")
    for n in inv.notes + inv.errors:
        lines.append(f"- note: {n}")
    if not inv.evidence_ids:
        lines.append("- no evidence records")
    return "\n".join(lines)


def allowed_numbers(claim: Claim, inv: Investigation, ledger: Ledger) -> list[float]:
    nums = numbers_in(claim.quote)
    for r in ledger.records:
        if r.id in inv.evidence_ids:
            nums += numbers_in(r.summary) + numbers_in(r.quote or "")
            v = r.result.get("value")
            if isinstance(v, (int, float)):
                nums += [v, v * 100]
            for d in (r.result.get("details") or {}).values():
                if isinstance(d, (int, float)) and not isinstance(d, bool):
                    nums += [d, d * 100]
                elif isinstance(d, dict):
                    for x in d.values():
                        if isinstance(x, (int, float)):
                            nums += [x, x * 100]
    for c in inv.comparisons:
        nums.append(c.measured)
    return nums


def unverified_numbers(text: str | None, allowed: list[float]) -> list[str]:
    if not text:
        return []
    bad = []
    for n in numbers_in(text):
        if not any(abs(n - a) <= 0.051 or abs(n - round(a)) < 1e-9 or abs(n - round(a, 1)) < 1e-9 for a in allowed):
            bad.append(f"{n:g}")
    return bad


# --------------------------------------------------------------------------- stage


def draft_verdicts(
    claims: list[Claim],
    plan: dict[str, PlanItem],
    investigations: dict[str, Investigation],
    ledger: Ledger,
    llm: LLMClient,
) -> dict[str, Verdict]:
    """Verdicts for the given (investigated) claims. One model call per batch."""
    out: dict[str, Verdict] = {}
    batches = [
        [c for c in claims if c.id in investigations and plan[c.id].kind == "metric"],
        [c for c in claims if c.id in investigations and plan[c.id].kind == "product"],
    ]
    for batch in batches:
        if not batch:
            continue
        evidence = "\n\n".join(describe_claim(c, plan[c.id], investigations[c.id], ledger) for c in batch)
        user = "Claims and evidence records:\n" + fence(evidence, "evidence ledger")
        context = {
            "claims": [c.to_dict() for c in batch],
            "investigations": {c.id: investigations[c.id].to_dict() for c in batch},
            "evidence": {r.id: r.to_dict() for r in ledger.records if any(r.id in investigations[c.id].evidence_ids for c in batch)},
        }
        raw = llm.call(TASK, SYSTEM, user, SCHEMA, context=context)
        by_id = {v["claim_id"]: v for v in raw.get("verdicts", [])}
        for c in batch:
            out[c.id] = check_verdict(c, plan[c.id], investigations[c.id], ledger, by_id.get(c.id))
    return out


def check_verdict(claim: Claim, item: PlanItem, inv: Investigation, ledger: Ledger, raw: dict | None) -> Verdict:
    """Code checks on one drafted verdict."""
    if raw is None:
        return Verdict(claim.id, "UNPROVEN", "The model returned no verdict for this claim.", source="code",
                       code_verdict=inv.code_verdict if item.kind == "metric" else None,
                       disagreement=item.kind == "metric" and inv.code_verdict != "UNPROVEN",
                       notes=["Missing from the model's answer."])
    v = Verdict(claim.id, raw["verdict"], raw["rationale"].strip(), suggested_wording=(raw.get("suggested_wording") or None))
    valid = [e for e in raw.get("evidence_ids", []) if e in inv.evidence_ids]
    dropped = [e for e in raw.get("evidence_ids", []) if e not in inv.evidence_ids]
    v.evidence_ids = valid
    if dropped:
        v.notes.append(f"Ignored citations that are not evidence for this claim: {dropped}.")
    if v.verdict != "UNPROVEN" and not valid:
        v.notes.append(f"Model said {v.verdict} without citing evidence; set to UNPROVEN.")
        v.verdict = "UNPROVEN"
    if item.kind == "metric":
        v.code_verdict = inv.code_verdict
        if v.verdict != inv.code_verdict:
            v.disagreement = True
            v.notes.append(f"The calculation says {inv.code_verdict}; the model says {v.verdict}. You decide.")
    if v.verdict == "SUPPORTED" and not v.disagreement:
        v.suggested_wording = None
    v.unverified_numbers = unverified_numbers(v.suggested_wording, allowed_numbers(claim, inv, ledger))
    if v.unverified_numbers:
        v.notes.append(f"Suggested wording uses numbers not found in the evidence: {', '.join(v.unverified_numbers)}.")
    return v


# --------------------------------------------------------------------------- mock


def _mock_wording(claim: dict, inv: dict, evidence: dict) -> str | None:
    comps = inv["comparisons"]
    t = claim["claim_type"]
    if t == "growth" and comps:
        by = {c["definition"]: c for c in comps}
        avg, best = by.get("average_mom"), by.get("best_month")
        if avg and best:
            months = evidence[avg["evidence_id"]]["result"]["details"]["months"]
            return f"Revenue grew {avg['measured']:.1f}% per month on average over the last {months} months, peaking at {best['measured']:.0f}% in one month."
    if t in ("users", "active_users") and comps:
        by = {c["tool"]: c for c in comps}
        if "signups" in by and "active_users" in by:
            return f"{by['signups']['measured']:,.0f} businesses have signed up; {by['active_users']['measured']:,.0f} were active in the last 30 days."
    if comps:
        p = next(c for c in comps if c["primary"])
        return f"Measured {p['definition']}: {p['measured']:g}."
    if inv["coverage"]:
        found = [c["item"] for c in inv["coverage"] if c["found"]]
        missing = [c["item"] for c in inv["coverage"] if not c["found"]]
        return f"Integrates with {', '.join(found)}" + (f"; {', '.join(missing)} on the roadmap." if missing else ".") if found else None
    if t == "encryption":
        return "Data is encrypted in transit with TLS 1.2+."
    if t == "compliance":
        return None
    return None


@register_mock(TASK)
def mock_verdict(context: dict) -> dict:
    out = []
    evidence = context.get("evidence", {})
    for c in context.get("claims", []):
        inv = context["investigations"][c["id"]]
        verdict = inv["code_verdict"]
        ids = inv["evidence_ids"][:8]
        comps = inv["comparisons"]
        if comps:
            p = next((x for x in comps if x["primary"]), comps[0])
            others = [f"{x['definition']} ({x['measured']:g})" for x in comps if not x["primary"] and x["status"] in ("holds", "close")]
            rationale = f"Under the chosen definition ({p['definition']}) the measured value is {p['measured']:g}: the claim {p['status'].replace('fails', 'does not hold')}."
            if others and p["status"] != "holds":
                rationale += " It holds or comes close only under: " + ", ".join(others) + "."
        elif inv["coverage"]:
            found = [c["item"] for c in inv["coverage"] if c["found"]]
            missing = [c["item"] for c in inv["coverage"] if not c["found"]]
            rationale = f"Found in code: {', '.join(found) or 'none'}. Not found in code: {', '.join(missing) or 'none'}."
        else:
            stances = [evidence[i]["stance"] for i in inv["evidence_ids"] if i in evidence]
            rationale = (f"{stances.count('supports')} code match(es) support the claim and {stances.count('contradicts')} point against it."
                         if stances else "No evidence was found in the uploaded files.")
        out.append({
            "claim_id": c["id"], "verdict": verdict, "rationale": rationale, "evidence_ids": ids,
            "suggested_wording": None if verdict == "SUPPORTED" else _mock_wording(c, inv, evidence),
        })
    return {"verdicts": out}
