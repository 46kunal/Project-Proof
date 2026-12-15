import re
from pathlib import Path

from fastapi.testclient import TestClient

import app as webapp

DEMO = Path(__file__).resolve().parent.parent / "data" / "demo_startup"
client = TestClient(webapp.app)


def start_demo():
    r = client.post("/runs", data={"provider": "mock", "use_demo": "1"})
    assert r.status_code == 200
    run_id = re.search(r"/runs/([\w-]+)/", str(r.url)).group(1)
    return r, run_id


def test_index_loads():
    r = client.get("/")
    assert r.status_code == 200 and "Extract claims" in r.text


def test_demo_run_shows_claims():
    r, _ = start_demo()
    assert "40% monthly growth" in r.text
    assert "UNTESTABLE" in r.text
    assert "addressed to an AI" in r.text


def test_upload_run_with_mock():
    with open(DEMO / "deck.pdf", "rb") as deck, open(DEMO / "sales.csv", "rb") as sales:
        r = client.post(
            "/runs",
            data={"provider": "mock"},
            files=[("deck", ("deck.pdf", deck, "application/pdf")), ("metrics", ("sales.csv", sales, "text/csv"))],
        )
    assert r.status_code == 200 and "SOC 2 compliant" in r.text


def test_upload_without_deck_is_refused():
    assert client.post("/runs", data={"provider": "mock"}).status_code == 400


def test_unknown_run_404():
    assert client.get("/runs/nope").status_code == 404


def test_full_flow_through_both_checkpoints():
    _, run_id = start_demo()
    r = client.post(f"/runs/{run_id}/plan")
    assert "Checkpoint 1" in r.text and "Would disprove it" in r.text

    s = webapp.SESSIONS[run_id]
    form = {}
    for cid, item in s.plan.items():
        form[f"include_{cid}"] = "on"
        if item.kind == "metric":
            form.update({f"tool_{cid}": item.tool, f"file_{cid}": item.file, f"comparison_{cid}": item.comparison,
                         f"claimed_{cid}": str(item.claimed_value)})
            for k, v in item.params.items():
                form[f"param_{cid}_{k}"] = str(v)
        else:
            form.update({f"prove_{cid}": "\n".join(item.prove_patterns), f"disprove_{cid}": "\n".join(item.disprove_patterns),
                         f"items_{cid}": ", ".join(item.items), f"deps_{cid}": ", ".join(item.dependencies)})
    r = client.post(f"/runs/{run_id}/approve", data=form)
    assert "Checkpoint 2" in r.text and "Export (locked)" in r.text
    assert s.decision_log == []  # unchanged form = no plan edits recorded

    # export is locked server-side, whatever the UI shows
    assert "Export is locked" in client.get(f"/runs/{run_id}/export").text
    assert client.get(f"/runs/{run_id}/export.md").status_code == 423

    # keeping a contradicted claim is refused
    enc = next(c.id for c in s.claims if c.claim_type == "encryption")
    r = client.post(f"/runs/{run_id}/decide/{enc}", data={"action": "keep"})
    assert "cannot be kept as written" in r.text

    for cid in list(s.pending()):
        client.post(f"/runs/{run_id}/decide/{cid}", data={"action": "accept_correction", "note": "ok"})
    r = client.get(f"/runs/{run_id}/export")
    assert "10 likely investor questions" in r.text
    md = client.get(f"/runs/{run_id}/export.md")
    assert md.status_code == 200 and "# Proof Room audit" in md.text
    assert client.get(f"/runs/{run_id}/export.json").json()["stats"]["claims"] == 12


def test_dispute_with_csv_upload():
    _, run_id = start_demo()
    client.post(f"/runs/{run_id}/plan")
    s = webapp.SESSIONS[run_id]
    s.approve_plan()
    u = next(c.id for c in s.claims if c.claim_type == "users")
    csv = "user_id,signup_date,last_active_date\n" + "".join(f"U{i},2026-01-01,2026-11-20\n" for i in range(10050))
    r = client.post(f"/runs/{run_id}/decide/{u}", data={"action": "dispute", "note": "newer export"},
                    files={"new_file": ("users_v2.csv", csv.encode(), "text/csv")})
    assert "investigated again" in r.text
    assert s.verdicts[u].verdict == "SUPPORTED"
    assert "users_v2.csv" in s.trace.inputs
