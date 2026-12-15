"""Stage 5: adversarial pass that tries to break every SUPPORTED verdict.

TODO (17 Dec): model proposes alternative definitions and missing code paths;
code re-runs any tool it asks for and attaches challenges to the verdict.
Until then this stage records that it was skipped, so the state machine and
the UI already have their final shape.
"""

from __future__ import annotations


def run_sceptic(session) -> dict:
    supported = [v.claim_id for v in session.verdicts.values() if v.verdict == "SUPPORTED"]
    return {"status": "skipped", "reason": "sceptic pass not built yet", "supported_claims": supported, "challenges": []}
