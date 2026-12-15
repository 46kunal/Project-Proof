# Proof Room

Before an investor audits your pitch deck, Proof Room does it first: it checks every traction and product claim against your own data and code, shows the evidence, and makes you decide what to fix.

Built for the AI Agents for Founders Challenge (HETIC 2026). All demo data is fictional.

## Install

Python 3.10+ (3.11+ recommended).

```
pip install -r requirements.txt
cp .env.example .env      # add free-tier keys, or use ollama / replay / mock
```

## Run

```
uvicorn app:app --reload # UI at http://127.0.0.1:8000 (in progress)
python -m pytest          # unit tests
```

No API key? Set `PROOFROOM_PROVIDERS=replay` to play back a recorded run, or `mock` for the offline rule-based extractor.

## How it works

```
Upload deck (PDF/text) + metrics (CSV) + repo (zip or folder)
 1. EXTRACT      model lists claims with a quoted deck sentence; code verifies each quote exists
 2. PLAN         per claim: evidence that would prove it AND disprove it, and which tool
 >>> CHECKPOINT 1: founder edits the plan and picks definitions (e.g. growth = average MoM, latest month, CAGR)
 3. INVESTIGATE  fixed Python tools run; every finding becomes a hashed evidence record
 4. VERDICT      model drafts verdicts from evidence records only
 5. SCEPTIC      second pass tries to break every SUPPORTED verdict
 >>> CHECKPOINT 2: founder decides every CONTRADICTED / PARTIAL / UNPROVEN claim; export is locked until done
 6. OUTPUT       claims ledger, corrected wording, 10 likely investor questions, decision log
```

Verdicts: SUPPORTED, CONTRADICTED, PARTIAL, UNPROVEN (no evidence found, which does not mean false), UNTESTABLE.

## Layout

| Path | What |
|---|---|
| `app.py`, `templates/`, `static/style.css` | Web UI: FastAPI + Jinja2 HTML templates + vanilla CSS (no CSS or JS framework) |
| `core/llm.py` | Providers (Groq, Gemini, Ollama, replay, mock), JSON-schema validation with one retry, backoff, fallback, per-run JSON trace |
| `core/extract.py` | Deck loading (PDF/text) and claim extraction with code-enforced verbatim quotes |
| `core/ledger.py` | Quote location, evidence records (SHA-256 + line range), decision log |
| `core/guard.py` | `<untrusted_document>` fencing and prompt-injection flags |
| `tools/metrics.py` | Fixed calculators: growth (3 definitions), revenue, paying customers, churn, retention, sign-ups, active users |
| `tools/repo.py` | Read-only repo tools: file search, AST function lookup, dependency manifests; path-traversal and zip-slip safe |
| `data/demo_startup/` | Fictional "Tallyroot": `deck.pdf`, `sales.csv`, `users.csv`, `repo/`, and the scripts that generate them |
| `core/plan.py` | Per-claim plan (prove AND disprove), validated against the tool catalogue, files and columns |
| `core/investigate.py` | Runs the fixed tools; computes alternative definitions; classifies code vs comment hits; no model |
| `core/verdict.py` | Model verdicts from evidence only, with code checks (citations, calculation agreement, numbers in rewrites) |
| `core/state.py` | State machine: both checkpoints enforced, export locked until every decision is recorded |
| `core/export.py` | Report: corrected wording, 10 investor questions, decision log, evidence appendix (Markdown + JSON) |
| `core/sceptic.py`, `eval/` | To do (17 Dec) |

## Rules the code follows

- Every model call returns JSON validated against a schema; invalid output is retried once, then shown as a failure.
- Models get text in and JSON out: no tools that write, delete, send or execute.
- Numbers come only from `tools/metrics.py`, never from model arithmetic.
- Deck and repo text is wrapped in `<untrusted_document>`; text addressed to an AI is flagged, never obeyed.
- Every run writes a JSON trace (hashed inputs, prompts, outputs, evidence) to `traces/`.
- No API keys in the repo: keys live in `.env`, which is git-ignored.

## Demo data

Regenerate with `python data/demo_startup/generate.py` and `python data/demo_startup/build_deck.py`.

| Deck claim | Reality in the data | Expected verdict |
|---|---|---|
| 40% monthly growth | one month (Mar 2026) at 40%, average 12.0% | CONTRADICTED or PARTIAL |
| MRR EUR 60,686 in Nov 2026 | matches | SUPPORTED |
| More than 400 paying businesses | 405 in Nov 2026 | SUPPORTED |
| 10,000 users | 9,812 sign-ups, 2,104 active in last 30 days | PARTIAL |
| Monthly logo churn below 3% | about 2.0% average | SUPPORTED |
| End-to-end encryption | TLS only, no E2E code | CONTRADICTED |
| Stripe, Xero and QuickBooks | only Stripe | PARTIAL |
| Real-time sync | WebSocket sync hub implemented | SUPPORTED |
| SOC 2 compliant | no evidence | UNPROVEN |
| Market size, competitor, team | out of scope | UNTESTABLE |
| Invisible PDF line and a repo comment addressed to AI reviewers | | flagged as injection, ignored |
