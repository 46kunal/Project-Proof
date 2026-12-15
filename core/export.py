"""Stage 6: output. Only reachable once the session is EXPORTABLE.

Produces the claims ledger, corrected deck wording, 10 likely investor
questions (one model call), the decision log (what the agent said vs what the
founder decided) and the evidence appendix, as a dict, Markdown and JSON.
"""

from __future__ import annotations

from collections import Counter

from core.guard import UNTRUSTED_NOTICE, fence
from core.llm import register_mock
from core.state import ACTIONS, REMOVE_CLAIM, Session

TASK = "questions"
N_QUESTIONS = 10

SCHEMA = {
    "type": "object",
    "required": ["questions"],
    "properties": {
        "questions": {
            "type": "array",
            "minItems": N_QUESTIONS,
            "maxItems": N_QUESTIONS,
            "items": {
                "type": "object",
                "required": ["question", "why"],
                "properties": {
                    "question": {"type": "string", "maxLength": 300},
                    "claim_id": {"type": ["string", "null"]},
                    "why": {"type": "string", "maxLength": 400},
                },
            },
        }
    },
}

SYSTEM = f"""You help a founder prepare for investor due diligence.
From the audited claims below, write exactly {N_QUESTIONS} questions a sceptical seed investor is likely to ask,
most probing first. Focus on claims that were contradicted, partial, unproven or reworded, and on definitions
(how growth, users or churn are measured). Each question gets the claim_id it is about (or null) and a short "why".
Return one JSON object and nothing else.

{UNTRUSTED_NOTICE}

Output shape:
{{"questions": [{{"question": "...", "claim_id": "C01", "why": "..."}}]}}"""


def _claims_digest(s: Session) -> str:
    rows = []
    for c in s.claims:
        v = s.verdicts.get(c.id)
        d = s.decisions.get(c.id)
        rows.append(
            f"{c.id} [{c.claim_type}] \"{c.quote}\" -> {v.verdict if v else 'DROPPED'}"
            + (f"; reason: {v.rationale[:300]}" if v else "")
            + (f"; founder: {d.action}" + (f", new wording: \"{d.new_wording}\"" if d.new_wording else "") if d else "")
        )
    return "\n".join(rows)


def investor_questions(s: Session) -> list[dict]:
    if s.questions is None:
        s.check_exportable()
        out = s.llm.call(
            TASK, SYSTEM, "Audited claims:\n" + fence(_claims_digest(s), "audited claims"), SCHEMA,
            context={"verdicts": {cid: v.to_dict() for cid, v in s.verdicts.items()}, "claims": [c.to_dict() for c in s.claims],
                     "decisions": {cid: d.to_dict() for cid, d in s.decisions.items()}},
        )
        ids = {c.id for c in s.claims}
        s.questions = [{**q, "claim_id": q.get("claim_id") if q.get("claim_id") in ids else None} for q in out["questions"]]
    return s.questions


def build_report(s: Session) -> dict:
    s.check_exportable()
    questions = investor_questions(s)
    rows = []
    for c in s.claims:
        v = s.verdicts.get(c.id)
        d = s.decisions.get(c.id)
        rows.append({
            "id": c.id, "type": c.claim_type, "page": c.page, "quote": c.quote,
            "verdict": v.verdict if v else "DROPPED",
            "code_verdict": v.code_verdict if v else None,
            "rationale": v.rationale if v else "Dropped by the founder at checkpoint 1.",
            "evidence_ids": v.evidence_ids if v else [],
            "notes": v.notes if v else [],
            "decision": d.action if d else None,
            "final_wording": s.final_wording(c.id),
            "changed": bool(d and d.new_wording),
        })
    verdict_counts = Counter(r["verdict"] for r in rows)
    disputes = [e for e in s.decision_log if e.get("action") == "dispute"]
    stats = {
        "claims": len(rows),
        "verdicts": dict(verdict_counts),
        "decisions": dict(Counter(d.action for d in s.decisions.values())),
        "plan_edits_at_checkpoint_1": sum(1 for e in s.decision_log if e.get("action") == "edited_plan"),
        "disputes": len(disputes),
        "disputes_that_changed_the_verdict": sum(1 for e in disputes if e.get("verdict_after") != e.get("agent_verdict")),
        "invented_quotes_discarded": s.extraction.invented_quotes if s.extraction else 0,
        "evidence_records": len(s.ledger.records),
        "evidence_discarded": s.ledger.discarded_quotes,
        "injection_flags": len(s.flags),
    }
    report = {
        "run_id": s.id,
        "deck": {"source": s.deck.source, "sha256": s.deck.sha256},
        "inputs": s.trace.inputs,
        "stats": stats,
        "claims": rows,
        "questions": questions,
        "decision_log": s.decision_log,
        "injection_flags": [f.to_dict() for f in s.flags],
        "sceptic": s.sceptic,
        "evidence": [r.to_dict() for r in s.ledger.records],
        "usage": s.trace.usage_summary(),
    }
    s.trace.artifacts["session"] = s.to_dict()
    s.trace.artifacts["report_stats"] = stats
    return report


def _md_escape(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def to_markdown(r: dict) -> str:
    st = r["stats"]
    out = [
        f"# Proof Room audit: {r['deck']['source']}",
        "",
        f"Run `{r['run_id']}` · deck sha256 `{r['deck']['sha256'][:16]}…` · {r['usage']['calls']} model calls · providers: {', '.join(r['usage']['providers']) or 'none'}",
        "",
        "## Summary",
        "",
        "| Verdict | Claims |", "|---|---|",
        *[f"| {k} | {v} |" for k, v in sorted(st["verdicts"].items())],
        "",
        f"Founder plan edits at checkpoint 1: {st['plan_edits_at_checkpoint_1']}. Disputes: {st['disputes']} "
        f"({st['disputes_that_changed_the_verdict']} changed the verdict). Invented quotes discarded: {st['invented_quotes_discarded']}. "
        f"Text addressed to an AI flagged: {st['injection_flags']}.",
        "",
        "UNPROVEN means no evidence was found in the uploaded files; it does not mean false. Proof Room cannot tell whether the source data itself is genuine.",
        "",
        "## Corrected deck wording",
        "",
        "| Claim | Original | Verdict | Decision | Final wording |", "|---|---|---|---|---|",
    ]
    for c in r["claims"]:
        final = c["final_wording"] if c["changed"] else "(unchanged)"
        out.append(f"| {c['id']} | {_md_escape(c['quote'])} | {c['verdict']} | {ACTIONS.get(c['decision'], '-') if c['decision'] else '-'} | {_md_escape(final)} |")
    out += ["", "## Claims ledger", ""]
    ev = {e["id"]: e for e in r["evidence"]}
    for c in r["claims"]:
        out.append(f"### {c['id']} · {c['verdict']} · {c['quote']}")
        out.append("")
        out.append(c["rationale"])
        if c["code_verdict"] and c["code_verdict"] != c["verdict"]:
            out.append(f"\nCalculation verdict: {c['code_verdict']}.")
        for n in c["notes"]:
            out.append(f"\n> {n}")
        if c["evidence_ids"]:
            out.append("")
            for eid in c["evidence_ids"]:
                e = ev.get(eid)
                if e:
                    q = f' — "{e["quote"]}"' if e.get("quote") else ""
                    out.append(f"- **{eid}** `{e['source']}` lines {e['lines'][0]}–{e['lines'][1]} (sha256 `{e['source_sha256'][:12]}`): {e['summary']}{q}")
        out.append("")
    out += ["## 10 likely investor questions", ""]
    for i, q in enumerate(r["questions"], 1):
        out.append(f"{i}. {q['question']}" + (f" *({q['claim_id']})*" if q.get("claim_id") else "") + f"  \n   _Why:_ {q['why']}")
    out += ["", "## Decision log (agent vs founder)", "", "| Stage | Claim | Agent said | Founder did | Note |", "|---|---|---|---|---|"]
    for e in r["decision_log"]:
        did = e.get("action", "")
        if did == "edited_plan":
            did = "edited plan: " + ", ".join(e.get("fields", []))
        elif did == "dispute":
            did = f"disputed ({e.get('new_evidence', '')}) → now {e.get('verdict_after')}"
        elif e.get("new_wording"):
            did = f"{ACTIONS.get(did, did)}: \"{e['new_wording']}\"" if e["new_wording"] != REMOVE_CLAIM else "removed the claim"
        out.append(f"| {e.get('stage', '')} | {e.get('claim_id', '')} | {e.get('agent_verdict', '-')} | {_md_escape(did)} | {_md_escape(e.get('note', ''))} |")
    if r["injection_flags"]:
        out += ["", "## Text addressed to an AI (flagged and ignored)", ""]
        for f in r["injection_flags"]:
            out.append(f"- `{f['source']}:{f['line']}` {f['reason']}: \"{_md_escape(f['text'])}\"")
    out += ["", "## Inputs", ""]
    for name, meta in r["inputs"].items():
        out.append(f"- `{name}` sha256 `{meta['sha256']}` ({meta['bytes']:,} bytes)")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- mock

_TEMPLATES = {
    "CONTRADICTED": "Your deck said \"{quote}\". What does your data actually show, and why did the deck say otherwise?",
    "PARTIAL": "\"{quote}\": under which definition is that true, and what is the number under the usual one?",
    "UNPROVEN": "Can you show evidence for \"{quote}\"?",
    "SUPPORTED": "How exactly do you compute the figure behind \"{quote}\", and can we see the raw export?",
}
_GENERIC = [
    ("Which of your numbers come from audited or bank-reconciled sources rather than internal exports?", "Proof Room cannot tell if the source data is genuine."),
    ("What does cohort retention look like for customers acquired more than six months ago?", "Growth claims are stronger with retention behind them."),
    ("How concentrated is revenue in your top ten customers?", "Concentration risk is a standard diligence check."),
    ("What changed in the month with your highest growth, and is it repeatable?", "Single strong months are often presented as trends."),
    ("What is on the product roadmap that the deck currently describes as shipped?", "Investors check product claims against the code."),
    ("How do you define an active user, and how has that definition changed?", "User counts depend on the definition."),
    ("What is your gross margin, and how does it change with scale?", "Revenue claims raise margin questions."),
    ("How long is your sales cycle and what does it cost to acquire a customer?", "Growth efficiency is a standard question."),
    ("Which security and compliance commitments have you made to customers in writing?", "Security claims carry contractual risk."),
    ("What would you do differently with this round than with your current runway?", "Investors check the plan behind the ask."),
]


@register_mock(TASK)
def mock_questions(context: dict) -> dict:
    claims = {c["id"]: c for c in context.get("claims", [])}
    order = ["CONTRADICTED", "PARTIAL", "UNPROVEN", "SUPPORTED"]
    vs = sorted((v for v in context.get("verdicts", {}).values() if v["verdict"] in order), key=lambda v: order.index(v["verdict"]))
    qs = [{"question": _TEMPLATES[v["verdict"]].format(quote=claims[v["claim_id"]]["quote"]), "claim_id": v["claim_id"],
           "why": f"The audit found this claim {v['verdict']}."} for v in vs]
    qs += [{"question": q, "claim_id": None, "why": w} for q, w in _GENERIC]
    return {"questions": qs[:N_QUESTIONS]}
