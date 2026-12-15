"""State machine for one audit session.

UPLOADED > EXTRACTED > AWAITING_PLAN_APPROVAL > INVESTIGATED > SCEPTIC_DONE
         > AWAITING_DECISIONS > EXPORTABLE

The human checkpoints are enforced here, not in the UI:
- Investigation only starts through approve_plan() (checkpoint 1).
- Every CONTRADICTED / PARTIAL / UNPROVEN claim, and every claim where the
  model disagrees with the calculation, needs a founder decision
  (checkpoint 2). export() raises ExportLocked until each one has one.
- The agent cannot resolve anything itself. A NEEDS_DECISION claim cannot be
  kept as written: the founder accepts the correction, rewords it, or
  disputes it with new evidence, which triggers a re-investigation.
"""

from __future__ import annotations

from dataclasses import asdict
from enum import Enum

from core.extract import DeckDoc, ExtractionResult, extract_claims
from core.guard import InjectionFlag, scan_lines
from core.investigate import Investigation, investigate
from core.ledger import Decision, Ledger, normalize
from core.llm import LLMClient
from core.plan import PlanItem, make_plan, validate_item
from core.sceptic import run_sceptic
from core.verdict import NEEDS_DECISION, Verdict, draft_verdicts, untestable
from tools.metrics import Table
from tools.repo import Repo


class Stage(str, Enum):
    UPLOADED = "UPLOADED"
    EXTRACTED = "EXTRACTED"
    AWAITING_PLAN_APPROVAL = "AWAITING_PLAN_APPROVAL"
    INVESTIGATED = "INVESTIGATED"
    SCEPTIC_DONE = "SCEPTIC_DONE"
    AWAITING_DECISIONS = "AWAITING_DECISIONS"
    EXPORTABLE = "EXPORTABLE"


TRANSITIONS = {
    Stage.UPLOADED: {Stage.EXTRACTED},
    Stage.EXTRACTED: {Stage.AWAITING_PLAN_APPROVAL},
    Stage.AWAITING_PLAN_APPROVAL: {Stage.INVESTIGATED},
    Stage.INVESTIGATED: {Stage.SCEPTIC_DONE},
    Stage.SCEPTIC_DONE: {Stage.AWAITING_DECISIONS},
    Stage.AWAITING_DECISIONS: {Stage.EXPORTABLE},
    Stage.EXPORTABLE: {Stage.AWAITING_DECISIONS},  # a dispute reopens checkpoint 2
}

ACTIONS = {
    "accept_correction": "Accept the correction",
    "reword": "Reword the claim",
    "dispute": "Dispute with new evidence",
    "keep": "Keep as written",
}
EDITABLE_FIELDS = {
    "include", "tool", "file", "params", "columns", "claimed_value", "comparison",
    "prove_patterns", "disprove_patterns", "function_patterns", "dependencies", "items",
}
REMOVE_CLAIM = "(remove this claim from the deck)"


class StateError(Exception):
    """An action was attempted in the wrong stage."""


class ExportLocked(StateError):
    """Export attempted before every required decision was recorded."""


class DecisionError(ValueError):
    """A decision is not allowed or is missing what it needs."""


class Session:
    def __init__(self, deck: DeckDoc, tables: dict[str, Table], repo: Repo | None, llm: LLMClient):
        self.deck = deck
        self.tables = tables
        self.repo = repo
        self.llm = llm
        self.trace = llm.trace
        self.provider = llm.providers[0].name
        self.stage = Stage.UPLOADED
        self.extraction: ExtractionResult | None = None
        self.repo_flags: list[InjectionFlag] = []
        self.agent_plan: dict[str, dict] = {}  # the model's plan, kept to show what the founder changed
        self.plan: dict[str, PlanItem] = {}
        self.ledger = Ledger()
        self.investigations: dict[str, Investigation] = {}
        self.verdicts: dict[str, Verdict] = {}
        self.sceptic: dict = {}
        self.decisions: dict[str, Decision] = {}
        self.decision_log: list[dict] = []
        self.questions: list[dict] | None = None
        if repo:
            for rel in repo.files():
                self.repo_flags.extend(scan_lines(repo.read_lines(rel), rel, repo.sha256(rel)))

    # ----------------------------------------------------------------- helpers

    @property
    def id(self) -> str:
        return self.trace.run_id

    @property
    def claims(self):
        return self.extraction.claims if self.extraction else []

    def claim(self, claim_id: str):
        for c in self.claims:
            if c.id == claim_id:
                return c
        raise DecisionError(f"unknown claim {claim_id}")

    @property
    def flags(self) -> list[InjectionFlag]:
        return (self.extraction.injection_flags if self.extraction else []) + self.repo_flags

    def _to(self, new: Stage) -> None:
        if new not in TRANSITIONS[self.stage]:
            raise StateError(f"cannot go from {self.stage.value} to {new.value}")
        self.trace.log_event("stage", {"from": self.stage.value, "to": new.value})
        self.stage = new

    def _require(self, *stages: Stage) -> None:
        if self.stage not in stages:
            raise StateError(f"not allowed in stage {self.stage.value} (needs {', '.join(s.value for s in stages)})")

    # ----------------------------------------------------------------- stages 1-2

    def extract(self) -> ExtractionResult:
        self._require(Stage.UPLOADED)
        self.extraction = extract_claims(self.deck, self.llm)
        self._to(Stage.EXTRACTED)
        return self.extraction

    def make_plan(self) -> dict[str, PlanItem]:
        self._require(Stage.EXTRACTED)
        self.plan = make_plan(self.claims, self.tables, self.repo, self.llm)
        self.agent_plan = {cid: item.to_dict() for cid, item in self.plan.items()}
        self._to(Stage.AWAITING_PLAN_APPROVAL)
        return self.plan

    # ----------------------------------------------------------------- checkpoint 1

    def approve_plan(self, edits: dict[str, dict] | None = None) -> None:
        """Checkpoint 1: apply the founder's edits, then investigate, draft verdicts and run the sceptic."""
        self._require(Stage.AWAITING_PLAN_APPROVAL)
        for cid, changes in (edits or {}).items():
            if cid not in self.plan:
                raise DecisionError(f"no plan item for {cid}")
            self._apply_edits(self.plan[cid], changes)
        changed = self._plan_changes()
        self.trace.log_event("checkpoint_1", {"changes": changed})
        for cid, fields in changed.items():
            self.decision_log.append({"stage": "checkpoint_1", "claim_id": cid, "action": "edited_plan", "fields": fields})

        self.ledger = Ledger()
        self.investigations = {}
        included = [c for c in self.claims if c.id in self.plan and self.plan[c.id].include]
        for c in included:
            self.investigations[c.id] = investigate(c, self.plan[c.id], self.tables, self.repo, self.ledger, self.flags)
        verdicts = draft_verdicts(included, self.plan, self.investigations, self.ledger, self.llm)
        for c in self.claims:
            if not c.testable:
                verdicts[c.id] = untestable(c)
        self.verdicts = verdicts
        self._to(Stage.INVESTIGATED)

        self.sceptic = run_sceptic(self)
        self._to(Stage.SCEPTIC_DONE)
        self._to(Stage.AWAITING_DECISIONS)
        self._maybe_exportable()

    def _apply_edits(self, item: PlanItem, changes: dict) -> None:
        unknown = set(changes) - EDITABLE_FIELDS
        if unknown:
            raise DecisionError(f"cannot edit {sorted(unknown)}")
        for k, v in changes.items():
            setattr(item, k, v)
        validate_item(item, self.claim(item.claim_id), self.tables)

    def _plan_changes(self) -> dict[str, list[str]]:
        out = {}
        for cid, item in self.plan.items():
            before = self.agent_plan.get(cid, {})
            now = item.to_dict()
            fields = [k for k in EDITABLE_FIELDS if before.get(k) != now.get(k)]
            if fields:
                out[cid] = sorted(fields)
        return out

    # ----------------------------------------------------------------- checkpoint 2

    def pending(self) -> list[str]:
        """Claims that still need a founder decision."""
        return [cid for cid, v in self.verdicts.items() if v.needs_decision and cid not in self.decisions]

    def allowed_actions(self, claim_id: str) -> list[str]:
        v = self.verdicts.get(claim_id)
        if v is None or v.verdict == "UNTESTABLE":
            return ["reword"]
        if v.verdict in NEEDS_DECISION:
            return ["accept_correction", "reword", "dispute"]
        return ["keep", "reword", "dispute"] if v.disagreement else ["keep", "reword"]

    def record_decision(
        self,
        claim_id: str,
        action: str,
        note: str = "",
        new_wording: str | None = None,
        plan_changes: dict | None = None,
        new_table: tuple[str, Table] | None = None,
    ) -> Decision | None:
        """Checkpoint 2. Returns the decision, or None for a dispute (which re-opens the claim)."""
        self._require(Stage.AWAITING_DECISIONS, Stage.EXPORTABLE)
        claim = self.claim(claim_id)
        v = self.verdicts.get(claim_id)
        if v is None:
            raise DecisionError(f"{claim_id} has no verdict (dropped at checkpoint 1?)")
        if action not in self.allowed_actions(claim_id):
            if action == "keep" and v.verdict in NEEDS_DECISION:
                raise DecisionError(f"A {v.verdict} claim cannot be kept as written. Accept the correction, reword it, or dispute it with new evidence.")
            raise DecisionError(f"'{action}' is not allowed for {claim_id}; choose from {self.allowed_actions(claim_id)}")
        new_wording = (new_wording or "").strip() or None

        if action == "dispute":
            return self._dispute(claim, v, note, plan_changes, new_table)

        if action == "reword":
            if not new_wording:
                raise DecisionError("Write the new wording.")
            if normalize(new_wording) == normalize(claim.quote):
                raise DecisionError("The new wording is the same as the original claim.")
        if action == "accept_correction":
            new_wording = new_wording or v.suggested_wording or REMOVE_CLAIM
        if action == "keep":
            new_wording = None

        d = Decision(claim_id, v.verdict, action, note.strip(), new_wording)
        self.decisions[claim_id] = d
        self.decision_log.append({"stage": "checkpoint_2", **d.to_dict()})
        self.trace.log_event("decision", d.to_dict())
        self._maybe_exportable()
        return d

    def _dispute(self, claim, v: Verdict, note: str, plan_changes: dict | None, new_table) -> None:
        if not note.strip():
            raise DecisionError("Explain why you dispute the finding.")
        if not plan_changes and not new_table:
            raise DecisionError("A dispute needs new evidence: upload a file, change the definition, or add search patterns.")
        item = self.plan[claim.id]
        evidence_desc = []
        if new_table:
            name, table = new_table
            self.tables[name] = table
            plan_changes = {**(plan_changes or {}), "file": name}
            evidence_desc.append(f"new file {name} (sha256 {table.sha256[:12]})")
        if plan_changes:
            self._apply_edits(item, plan_changes)
            evidence_desc.append("plan changes: " + ", ".join(sorted(plan_changes)))

        # Drop the old evidence for this claim and investigate again.
        self.ledger.records = [r for r in self.ledger.records if r.claim_id != claim.id]
        self.investigations[claim.id] = investigate(claim, item, self.tables, self.repo, self.ledger, self.flags)
        new_v = draft_verdicts([claim], self.plan, self.investigations, self.ledger, self.llm)[claim.id]
        self.verdicts[claim.id] = new_v
        self.decisions.pop(claim.id, None)
        entry = Decision(claim.id, v.verdict, "dispute", note.strip(), None, "; ".join(evidence_desc)).to_dict()
        entry["verdict_after"] = new_v.verdict
        self.decision_log.append({"stage": "checkpoint_2", **entry})
        self.trace.log_event("dispute", entry)
        if self.stage == Stage.EXPORTABLE and self.pending():
            self._to(Stage.AWAITING_DECISIONS)
        self._maybe_exportable()
        return None

    def _maybe_exportable(self) -> None:
        if self.stage == Stage.AWAITING_DECISIONS and not self.pending():
            self._to(Stage.EXPORTABLE)

    # ----------------------------------------------------------------- export

    def final_wording(self, claim_id: str) -> str:
        d = self.decisions.get(claim_id)
        if d and d.new_wording:
            return d.new_wording
        return self.claim(claim_id).quote

    def check_exportable(self) -> None:
        if self.stage != Stage.EXPORTABLE:
            pending = self.pending()
            raise ExportLocked(
                f"Export is locked: {len(pending)} claim(s) still need your decision ({', '.join(pending)})."
                if pending else f"Export is locked in stage {self.stage.value}."
            )

    def to_dict(self) -> dict:
        return {
            "run_id": self.id,
            "stage": self.stage.value,
            "deck": {"source": self.deck.source, "sha256": self.deck.sha256},
            "tables": {n: t.sha256 for n, t in self.tables.items()},
            "extraction": self.extraction.to_dict() if self.extraction else None,
            "repo_flags": [f.to_dict() for f in self.repo_flags],
            "agent_plan": self.agent_plan,
            "plan": {cid: i.to_dict() for cid, i in self.plan.items()},
            "investigations": {cid: i.to_dict() for cid, i in self.investigations.items()},
            "verdicts": {cid: v.to_dict() for cid, v in self.verdicts.items()},
            "sceptic": self.sceptic,
            "decisions": {cid: d.to_dict() for cid, d in self.decisions.items()},
            "decision_log": self.decision_log,
            "ledger": self.ledger.to_dict(),
        }
