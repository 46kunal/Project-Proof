"""Web UI: FastAPI + Jinja2 templates + vanilla CSS.

    uvicorn app:app --reload

Upload -> claims -> plan (checkpoint 1) -> review (checkpoint 2) -> export.
All rules (what can happen when, export lock) live in core/state.py; the UI
only calls Session methods and shows their errors.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.datastructures import UploadFile

from core.export import build_report, to_markdown
from core.extract import load_deck
from core.investigate import fmt
from core.llm import LLMError, Trace, build_client, load_dotenv
from core.plan import COMPARISONS, METRIC_TOOLS
from core.state import ACTIONS, DecisionError, ExportLocked, Session, Stage, StateError
from tools.metrics import CHURN_DEFINITIONS, GROWTH_DEFINITIONS, MetricError, load_table
from tools.repo import Repo, RepoError

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / "data" / "demo_startup"
PROVIDERS = ["groq", "gemini", "ollama", "replay", "mock"]
MAX_UPLOAD_BYTES = 20_000_000
DEFINITION_LABELS = {
    "average_mom": "Average month-over-month", "latest_mom": "Latest month only", "cagr": "Compound monthly (CAGR)",
    "best_month": "Best single month (narrow)", "average_monthly_logo": "Average monthly", "latest_monthly_logo": "Latest month only",
    "worst_monthly_logo": "Worst single month", "latest_month": "Latest month", "trailing_12m": "Trailing 12 months", "total": "All months",
}
assert set(GROWTH_DEFINITIONS) | set(CHURN_DEFINITIONS) <= set(DEFINITION_LABELS)

load_dotenv()
app = FastAPI(title="Proof Room")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
templates = Jinja2Templates(directory=ROOT / "templates")
templates.env.globals.update(
    ACTIONS=ACTIONS, COMPARISONS=COMPARISONS, METRIC_TOOLS=METRIC_TOOLS, DEFINITION_LABELS=DEFINITION_LABELS, fmt=fmt,
)

SESSIONS: dict[str, Session] = {}  # in memory: one process, demo scale
WORKDIRS: dict[str, Path] = {}
FLASH: dict[str, str] = {}


# --------------------------------------------------------------------------- helpers


def _default_provider() -> str:
    first = os.environ.get("PROOFROOM_PROVIDERS", "mock").split(",")[0].strip()
    return first if first in PROVIDERS else "mock"


def _provider_chain(choice: str) -> list[str]:
    configured = [p.strip() for p in os.environ.get("PROOFROOM_PROVIDERS", "").split(",") if p.strip() in PROVIDERS]
    return [choice] + [p for p in configured if p != choice]


def _session(run_id: str) -> Session:
    s = SESSIONS.get(run_id)
    if not s:
        raise HTTPException(404, "Run not found (runs are kept in memory until the server restarts).")
    return s


def _flash(run_id: str, msg: str) -> None:
    FLASH[run_id] = msg


def _render(request: Request, name: str, s: Session, **ctx):
    return templates.TemplateResponse(
        request, name,
        {"s": s, "x": s.extraction, "usage": s.trace.usage_summary(), "flash": FLASH.pop(s.id, ""), "Stage": Stage, **ctx},
    )


async def _read_upload(upload: UploadFile) -> bytes:
    data = await upload.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"{upload.filename} is larger than {MAX_UPLOAD_BYTES // 1_000_000} MB")
    return data


def _uploads(form, name: str) -> list[UploadFile]:
    return [f for f in form.getlist(name) if isinstance(f, UploadFile) and f.filename]


def _lines(text: str) -> list[str]:
    return [l.strip() for l in (text or "").splitlines() if l.strip()]


def _csv_list(text: str) -> list[str]:
    return [p.strip() for p in (text or "").split(",") if p.strip()]


def _float(text: str | None) -> float | None:
    try:
        return float(str(text).replace(",", "")) if text not in (None, "") else None
    except ValueError:
        return None


def _save_trace(s: Session) -> None:
    s.trace.artifacts["session"] = s.to_dict()
    s.trace.save()


# --------------------------------------------------------------------------- upload + extract


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(request, "index.html", {"providers": PROVIDERS, "default_provider": _default_provider()})


@app.post("/runs")
async def create_run(request: Request):
    form = await request.form()
    provider = str(form.get("provider", "mock"))
    if provider not in PROVIDERS:
        raise HTTPException(400, "unknown provider")
    trace = Trace()
    workdir = Path(tempfile.mkdtemp(prefix=f"proofroom-{trace.run_id}-"))
    try:
        if form.get("use_demo"):
            deck_name, deck_bytes = "deck.pdf", (DEMO / "deck.pdf").read_bytes()
            csvs = [(p.name, p.read_bytes()) for p in (DEMO / "sales.csv", DEMO / "users.csv")]
            repo = Repo.open(DEMO / "repo")
        else:
            decks = _uploads(form, "deck")
            if not decks:
                raise HTTPException(400, "Upload a deck (PDF, .txt or .md) or use the demo data.")
            deck_name, deck_bytes = Path(decks[0].filename).name, await _read_upload(decks[0])
            csvs = [(Path(m.filename).name, await _read_upload(m)) for m in _uploads(form, "metrics")]
            repo = None
            zips = _uploads(form, "repo_zip")
            if zips:
                zpath = workdir / "repo.zip"
                zpath.write_bytes(await _read_upload(zips[0]))
                repo = Repo.from_zip(zpath, workdir / "repo")
        tables = {name: load_table(name, data) for name, data in csvs}
        deck = load_deck(deck_name, deck_bytes)
    except (RepoError, MetricError, UnicodeDecodeError, ValueError) as e:
        shutil.rmtree(workdir, ignore_errors=True)
        raise HTTPException(400, f"Could not read the uploads: {e}")

    trace.add_input(deck_name, deck_bytes)
    for name, data in csvs:
        trace.add_input(name, data)
    s = Session(deck, tables, repo, build_client(_provider_chain(provider), trace=trace))
    s.provider = provider
    SESSIONS[s.id] = s
    WORKDIRS[s.id] = workdir
    try:
        s.extract()
    except LLMError as e:
        _flash(s.id, f"Claim extraction failed: {e}")
    finally:
        _save_trace(s)
    return RedirectResponse(f"/runs/{s.id}", status_code=303)


@app.get("/runs/{run_id}")
def show_run(run_id: str):
    s = _session(run_id)
    page = {
        Stage.UPLOADED: "claims", Stage.EXTRACTED: "claims", Stage.AWAITING_PLAN_APPROVAL: "plan",
        Stage.INVESTIGATED: "review", Stage.SCEPTIC_DONE: "review", Stage.AWAITING_DECISIONS: "review", Stage.EXPORTABLE: "review",
    }[s.stage]
    return RedirectResponse(f"/runs/{run_id}/{page}", status_code=303)


@app.get("/runs/{run_id}/claims", response_class=HTMLResponse)
def claims_page(request: Request, run_id: str):
    return _render(request, "claims.html", _session(run_id))


# --------------------------------------------------------------------------- checkpoint 1


@app.post("/runs/{run_id}/plan")
def make_plan(run_id: str):
    s = _session(run_id)
    try:
        s.make_plan()
    except (LLMError, StateError) as e:
        _flash(run_id, f"Planning failed: {e}")
    finally:
        _save_trace(s)
    return RedirectResponse(f"/runs/{run_id}", status_code=303)


@app.get("/runs/{run_id}/plan", response_class=HTMLResponse)
def plan_page(request: Request, run_id: str):
    s = _session(run_id)
    if s.stage != Stage.AWAITING_PLAN_APPROVAL:
        return RedirectResponse(f"/runs/{run_id}", status_code=303)
    return _render(request, "plan.html", s, claims_by_id={c.id: c for c in s.claims})


def _plan_edits_from_form(s: Session, form) -> dict[str, dict]:
    edits = {}
    for cid, item in s.plan.items():
        e: dict = {"include": form.get(f"include_{cid}") == "on"}
        if item.kind == "metric":
            tool = form.get(f"tool_{cid}", item.tool)
            e["tool"] = tool
            e["file"] = form.get(f"file_{cid}", item.file)
            params = {}
            for name in METRIC_TOOLS.get(tool, {}).get("choices", {}):
                if form.get(f"param_{cid}_{name}"):
                    params[name] = form.get(f"param_{cid}_{name}")
            if tool == "active_users":
                params["window_days"] = form.get(f"param_{cid}_window_days", 30)
            e["params"] = params
            e["claimed_value"] = _float(form.get(f"claimed_{cid}"))
            e["comparison"] = form.get(f"comparison_{cid}") or None
        else:
            e["prove_patterns"] = _lines(form.get(f"prove_{cid}", ""))
            e["disprove_patterns"] = _lines(form.get(f"disprove_{cid}", ""))
            e["items"] = _csv_list(form.get(f"items_{cid}", ""))
            e["dependencies"] = _csv_list(form.get(f"deps_{cid}", ""))
        edits[cid] = e
    return edits


@app.post("/runs/{run_id}/approve")
async def approve_plan(request: Request, run_id: str):
    s = _session(run_id)
    form = await request.form()
    try:
        s.approve_plan(_plan_edits_from_form(s, form))
    except (LLMError, StateError, DecisionError) as e:
        _flash(run_id, f"Could not run the investigation: {e}")
    finally:
        _save_trace(s)
    return RedirectResponse(f"/runs/{run_id}", status_code=303)


# --------------------------------------------------------------------------- checkpoint 2


@app.get("/runs/{run_id}/review", response_class=HTMLResponse)
def review_page(request: Request, run_id: str):
    s = _session(run_id)
    if s.stage not in (Stage.AWAITING_DECISIONS, Stage.EXPORTABLE):
        return RedirectResponse(f"/runs/{run_id}", status_code=303)
    evidence = {r.id: r for r in s.ledger.records}
    order = {"CONTRADICTED": 0, "PARTIAL": 1, "UNPROVEN": 2, "SUPPORTED": 3, "UNTESTABLE": 4}
    claims = sorted(
        [c for c in s.claims if c.id in s.verdicts],
        key=lambda c: (not s.verdicts[c.id].needs_decision, order.get(s.verdicts[c.id].verdict, 9), c.id),
    )
    dropped = [c for c in s.claims if c.id not in s.verdicts]
    return _render(request, "review.html", s, claims=claims, dropped=dropped, evidence=evidence, pending=s.pending())


@app.post("/runs/{run_id}/decide/{claim_id}")
async def decide(request: Request, run_id: str, claim_id: str):
    s = _session(run_id)
    form = await request.form()
    action = str(form.get("action", ""))
    try:
        plan_changes, new_table = {}, None
        if action == "dispute":
            item = s.plan[claim_id]
            files = _uploads(form, "new_file")
            if files:
                name = Path(files[0].filename).name
                data = await _read_upload(files[0])
                new_table = (name, load_table(name, data))
                s.trace.add_input(name, data)
            if item.kind == "metric":
                for name in METRIC_TOOLS[item.tool]["choices"]:
                    v = form.get(f"param_{name}")
                    if v and v != item.params.get(name):
                        plan_changes.setdefault("params", dict(item.params))[name] = v
                claimed = _float(form.get("claimed"))
                if claimed is not None and claimed != item.claimed_value:
                    plan_changes["claimed_value"] = claimed
                comparison = form.get("comparison")
                if comparison and comparison != item.comparison:
                    plan_changes["comparison"] = comparison
            else:
                extra = _lines(form.get("extra_patterns", ""))
                if extra:
                    plan_changes["prove_patterns"] = item.prove_patterns + extra
        s.record_decision(
            claim_id, action, note=str(form.get("note", "")), new_wording=str(form.get("new_wording", "")),
            plan_changes=plan_changes or None, new_table=new_table,
        )
        if action == "dispute":
            _flash(run_id, f"{claim_id} was investigated again with your new evidence: now {s.verdicts[claim_id].verdict}. Record a decision.")
    except (DecisionError, StateError, MetricError, LLMError, KeyError) as e:
        _flash(run_id, f"{claim_id}: {e}")
    finally:
        _save_trace(s)
    return RedirectResponse(f"/runs/{run_id}/review#{claim_id}", status_code=303)


# --------------------------------------------------------------------------- export


def _report(s: Session) -> dict:
    report = build_report(s)
    _save_trace(s)
    return report


@app.get("/runs/{run_id}/export", response_class=HTMLResponse)
def export_page(request: Request, run_id: str):
    s = _session(run_id)
    try:
        report = _report(s)
    except ExportLocked as e:
        return _render(request, "locked.html", s, reason=str(e), pending=s.pending())
    except LLMError as e:
        _flash(run_id, f"Could not write the investor questions: {e}")
        return RedirectResponse(f"/runs/{run_id}/review", status_code=303)
    return _render(request, "export.html", s, r=report)


@app.get("/runs/{run_id}/export.md")
def export_md(run_id: str):
    s = _session(run_id)
    try:
        md = to_markdown(_report(s))
    except ExportLocked as e:
        return PlainTextResponse(str(e), status_code=423)
    return Response(md, media_type="text/markdown",
                    headers={"Content-Disposition": f'attachment; filename="proofroom-{run_id}.md"'})


@app.get("/runs/{run_id}/export.json")
def export_json(run_id: str):
    s = _session(run_id)
    try:
        body = json.dumps(_report(s), indent=2, ensure_ascii=False)
    except ExportLocked as e:
        return PlainTextResponse(str(e), status_code=423)
    return Response(body, media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="proofroom-{run_id}.json"'})
