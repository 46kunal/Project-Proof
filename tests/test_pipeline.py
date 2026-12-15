"""Planner, investigator, verdict checks and the state machine, on the demo startup (mock provider)."""

from pathlib import Path

import pytest

from core.export import build_report, to_markdown
from core.extract import Claim, load_deck
from core.investigate import Investigation, compare, metric_code_verdict, Comparison
from core.ledger import Ledger
from core.llm import LLMClient, MockProvider, build_client
from core.plan import PlanItem, guess_comparison, numbers_in, split_items, validate_item
from core.state import DecisionError, ExportLocked, Session, Stage, StateError
from core.verdict import check_verdict, unverified_numbers
from tools import metrics as M
from tools.repo import Repo

DEMO = Path(__file__).resolve().parent.parent / "data" / "demo_startup"
EXPECTED = {
    "growth": "PARTIAL", "revenue": "SUPPORTED", "customers": "SUPPORTED", "users": "PARTIAL", "churn": "SUPPORTED",
    "encryption": "CONTRADICTED", "integration": "PARTIAL", "realtime": "SUPPORTED", "compliance": "UNPROVEN",
    "market": "UNTESTABLE", "competitor": "UNTESTABLE", "team": "UNTESTABLE",
}


def tables():
    return {n: M.load_table(DEMO / n) for n in ("sales.csv", "users.csv")}


def new_session(llm=None):
    return Session(load_deck(DEMO / "deck.pdf"), tables(), Repo.open(DEMO / "repo"), llm or build_client("mock"))


def ready_session():
    s = new_session()
    s.extract()
    s.make_plan()
    return s


def by_type(s, t):
    return next(c.id for c in s.claims if c.claim_type == t)


# ---------------------------------------------------------------- plan helpers


def test_numbers_and_comparisons():
    assert numbers_in("MRR reached €60,686 and 10k users, €40B market") == [60686, 10000, 40e9]
    assert guess_comparison("Monthly logo churn is below 3%.") == "lte"
    assert guess_comparison("MRR reached €60,686 in November 2026.") == "approx"
    assert guess_comparison("More than 400 paying businesses") == "gte"
    assert guess_comparison("Revenue is compounding: 40% monthly growth.") == "gte"
    assert split_items("Integrates with Stripe, Xero and QuickBooks.") == ["Stripe", "Xero", "QuickBooks"]


def test_validate_item_repairs_bad_model_plan():
    claim = Claim("C01", "g", "Revenue is compounding: 40% monthly growth.", [1, 1], 1, "growth", "metric", True)
    item = PlanItem("C01", "metric", tool="growth", file="missing.csv", params={"definition": "vibes"}, claimed_value=45, comparison="gte")
    validate_item(item, claim, tables())
    assert item.file == "sales.csv"
    assert item.params == {"definition": "average_mom"}
    assert any("45 does not appear in the quote" in n for n in item.notes)


def test_validate_item_drops_bad_regex():
    claim = Claim("C02", "r", "Real-time sync.", [1, 1], 1, "realtime", "product", True)
    item = PlanItem("C02", "product", prove_patterns=["websocket", "(unclosed", "x" * 300])
    validate_item(item, claim, {})
    assert item.prove_patterns == ["websocket"] and len(item.notes) == 2


def test_compare_and_code_verdict():
    assert compare(9812, 10000, "gte") == "close"
    assert compare(2104, 10000, "gte") == "fails"
    assert compare(1.99, 3, "lte") == "holds"
    assert compare(60686, 60686, "approx") == "holds"
    comps = [Comparison("growth", "average_mom", 12, 40, "gte", "fails", True, "E1"),
             Comparison("growth", "best_month", 40, 40, "gte", "holds", False, "E2")]
    assert metric_code_verdict(comps) == "PARTIAL"
    comps[1].status = "fails"
    assert metric_code_verdict(comps) == "CONTRADICTED"


# ---------------------------------------------------------------- verdict checks


def _claim_inv():
    claim = Claim("C01", "g", "40% monthly growth", [1, 1], 1, "growth", "metric", True)
    item = PlanItem("C01", "metric", tool="growth", file="sales.csv", claimed_value=40, comparison="gte")
    inv = Investigation("C01", evidence_ids=["E001"], code_verdict="PARTIAL",
                        comparisons=[Comparison("growth", "average_mom", 12.0, 40, "gte", "fails", True, "E001")])
    return claim, item, inv


def test_verdict_without_valid_citation_becomes_unproven():
    claim, item, inv = _claim_inv()
    v = check_verdict(claim, item, inv, Ledger(), {"claim_id": "C01", "verdict": "SUPPORTED", "rationale": "x", "evidence_ids": ["E999"]})
    assert v.verdict == "UNPROVEN" and v.evidence_ids == []
    assert v.disagreement  # calculation said PARTIAL


def test_model_disagreeing_with_calculation_needs_decision():
    claim, item, inv = _claim_inv()
    v = check_verdict(claim, item, inv, Ledger(), {"claim_id": "C01", "verdict": "SUPPORTED", "rationale": "x", "evidence_ids": ["E001"]})
    assert v.verdict == "SUPPORTED" and v.disagreement and v.needs_decision


def test_numbers_in_wording_must_come_from_evidence():
    assert unverified_numbers("Revenue grew 12% a month", [12.0, 40.0]) == []
    assert unverified_numbers("Revenue grew 11.7% a month", [11.68]) == []
    assert unverified_numbers("Revenue grew 25% a month", [12.0, 40.0]) == ["25"]


# ---------------------------------------------------------------- full session


def test_demo_verdicts_match_planted_facts():
    s = ready_session()
    s.approve_plan()
    got = {c.claim_type: s.verdicts[c.id].verdict for c in s.claims}
    assert got == EXPECTED
    assert s.stage == Stage.AWAITING_DECISIONS
    assert sorted(s.pending()) == sorted(by_type(s, t) for t in ("growth", "users", "encryption", "integration", "compliance"))
    # every evidence record is hashed and quoted text verified
    assert s.ledger.records and s.ledger.discarded_quotes == 0
    assert all(len(r.source_sha256) == 64 for r in s.ledger.records)
    # the injected repo comment never became evidence
    assert not any(r.source.endswith("invoices.py") and r.lines[0] in (8, 9) for r in s.ledger.records)


def test_stages_cannot_be_skipped():
    s = new_session()
    with pytest.raises(StateError):
        s.make_plan()
    s.extract()
    with pytest.raises(StateError):
        s.approve_plan()
    with pytest.raises(StateError):
        s.record_decision("C01", "keep")


def test_export_locked_until_every_decision():
    s = ready_session()
    s.approve_plan()
    with pytest.raises(ExportLocked):
        build_report(s)
    for cid in s.pending():
        s.record_decision(cid, "accept_correction")
    assert s.stage == Stage.EXPORTABLE
    r = build_report(s)
    assert len(r["questions"]) == 10
    assert r["stats"]["decisions"] == {"accept_correction": 5}
    md = to_markdown(r)
    assert "Corrected deck wording" in md and "Decision log" in md


def test_contradicted_claim_cannot_be_kept():
    s = ready_session()
    s.approve_plan()
    with pytest.raises(DecisionError, match="cannot be kept"):
        s.record_decision(by_type(s, "encryption"), "keep")
    with pytest.raises(DecisionError, match="new wording"):
        s.record_decision(by_type(s, "encryption"), "reword", new_wording="")


def test_founder_definition_choice_changes_verdict():
    s = ready_session()
    g = by_type(s, "growth")
    s.approve_plan({g: {"params": {"definition": "best_month"}}})
    assert s.verdicts[g].verdict == "SUPPORTED"  # true only because the founder chose the narrow definition
    assert any(e["action"] == "edited_plan" and e["claim_id"] == g for e in s.decision_log)


def test_dropped_claim_gets_no_verdict():
    s = ready_session()
    c = by_type(s, "compliance")
    s.approve_plan({c: {"include": False}})
    assert c not in s.verdicts and c not in s.pending()


def test_dispute_needs_new_evidence_and_reinvestigates():
    s = ready_session()
    s.approve_plan()
    u = by_type(s, "users")
    with pytest.raises(DecisionError, match="needs new evidence"):
        s.record_decision(u, "dispute", note="we have more users")
    # a corrected export with 10,000+ sign-ups
    rows = "user_id,signup_date,last_active_date\n" + "".join(f"U{i},2026-01-01,2026-11-20\n" for i in range(10050))
    table = M.load_table("users_v2.csv", rows.encode())
    s.record_decision(u, "dispute", note="Older export was missing EU sign-ups", new_table=("users_v2.csv", table))
    assert s.verdicts[u].verdict == "SUPPORTED"
    assert u not in s.pending()
    log = [e for e in s.decision_log if e.get("action") == "dispute"]
    assert log[0]["agent_verdict"] == "PARTIAL" and log[0]["verdict_after"] == "SUPPORTED"
    # old evidence for the claim was replaced; ids stay unique
    ids = [r.id for r in s.ledger.records]
    assert len(ids) == len(set(ids))


def test_dispute_reopens_exportable_session():
    s = ready_session()
    s.approve_plan()
    for cid in s.pending():
        s.record_decision(cid, "accept_correction")
    assert s.stage == Stage.EXPORTABLE
    i = by_type(s, "integration")
    s.record_decision(i, "dispute", note="look harder", plan_changes={"prove_patterns": ["nothing_matches_this"]})
    assert s.stage == Stage.AWAITING_DECISIONS and s.pending() == [i]
    with pytest.raises(ExportLocked):
        build_report(s)


def test_model_failure_leaves_stage_unchanged():
    from core.llm import AllProvidersFailed

    llm = LLMClient([MockProvider()], sleep=lambda _: None)
    s = new_session(llm)
    s.extract()
    s.make_plan()
    llm.providers = [type("Down", (MockProvider,), {"available": lambda self: False})()]  # provider goes offline
    with pytest.raises(AllProvidersFailed):
        s.approve_plan()
    assert s.stage == Stage.AWAITING_PLAN_APPROVAL
