"""Evidence records, verbatim-quote checks and the decision log.

Every piece of evidence is stored with the SHA-256 of its source file plus a
line (or CSV line) range. If a record carries a quote, the quote must appear
verbatim inside that range in the source text: this is checked by code, and
records that fail are discarded and counted, never kept.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import re
import unicodedata
from dataclasses import asdict, dataclass, field

MIN_QUOTE_CHARS = 8

_TYPO = str.maketrans({
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "‐": "-", "‑": "-", "–": "-", "—": "-", "−": "-", " ": " ", " ": " ",
})


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize(text: str) -> str:
    """Typographic normalisation only: Unicode NFKC, straight quotes/dashes, collapsed whitespace.

    Case, digits and words are kept, so a quote with a changed number or word never matches.
    """
    text = unicodedata.normalize("NFKC", text).translate(_TYPO)
    return re.sub(r"\s+", " ", text).strip()


def locate_quote(lines: list[str], quote: str, start: int = 1, end: int | None = None) -> tuple[int, int] | None:
    """Find a quote verbatim (after normalize) within lines[start..end], 1-based inclusive.

    A quote may span several lines. Returns (first_line, last_line) or None.
    """
    nq = normalize(quote)
    if len(nq) < MIN_QUOTE_CHARS:
        return None
    end = len(lines) if end is None else min(end, len(lines))
    joined = ""
    spans: list[tuple[int, int, int]] = []  # (char_start, char_end, line_no)
    for no in range(max(start, 1), end + 1):
        nl = normalize(lines[no - 1])
        if not nl:
            continue
        if joined:
            joined += " "
        spans.append((len(joined), len(joined) + len(nl), no))
        joined += nl
    idx = joined.find(nq)
    if idx == -1:
        return None
    last_char = idx + len(nq) - 1
    first_line = next(no for s, e, no in spans if idx < e)
    last_line = next(no for s, e, no in reversed(spans) if s <= last_char)
    return first_line, last_line


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


@dataclass
class EvidenceRecord:
    claim_id: str
    tool: str  # e.g. "metrics.growth", "repo.search", "deck.quote"
    source: str  # file name or repo-relative path
    source_sha256: str
    lines: list[int]  # [first, last], 1-based inclusive (CSV: header = line 1)
    summary: str  # what this evidence shows, written by code from the tool output
    stance: str = "context"  # "supports", "contradicts", "context"
    quote: str | None = None
    result: dict = field(default_factory=dict)  # raw tool output
    id: str = ""
    created_at: str = field(default_factory=_now)

    def to_dict(self) -> dict:
        return asdict(self)


class Ledger:
    """Holds evidence records. Only records that pass verification are kept."""

    def __init__(self) -> None:
        self.records: list[EvidenceRecord] = []
        self.discarded: list[dict] = []
        self._next_id = 0  # ids are never reused, even after records are removed

    @property
    def discarded_quotes(self) -> int:
        return len(self.discarded)

    def add(self, record: EvidenceRecord, source_lines: list[str] | None = None, source_sha256: str | None = None) -> EvidenceRecord | None:
        """Verify and store a record. Returns it, or None if discarded.

        source_lines: the full text of the source file, needed when the record has a quote.
        source_sha256: the hash of the file actually read; must match the record's hash.
        """
        problem = self.verify(record, source_lines, source_sha256)
        if problem:
            self.discarded.append({"record": record.to_dict(), "reason": problem, "at": _now()})
            return None
        if not record.id:
            self._next_id += 1
            record.id = f"E{self._next_id:03d}"
        self.records.append(record)
        return record

    @staticmethod
    def verify(record: EvidenceRecord, source_lines: list[str] | None, source_sha256: str | None) -> str | None:
        if source_sha256 is not None and source_sha256 != record.source_sha256:
            return "source hash does not match the file that was read"
        if len(record.lines) != 2 or record.lines[0] < 1 or record.lines[1] < record.lines[0]:
            return f"bad line range {record.lines}"
        if record.quote is not None:
            if source_lines is None:
                return "quote given but source text not available to check it"
            if record.lines[1] > len(source_lines):
                return f"line range {record.lines} beyond end of file ({len(source_lines)} lines)"
            if locate_quote(source_lines, record.quote, record.lines[0], record.lines[1]) is None:
                return "quote does not appear verbatim in the cited lines"
        return None

    def for_claim(self, claim_id: str) -> list[EvidenceRecord]:
        return [r for r in self.records if r.claim_id == claim_id]

    def to_dict(self) -> dict:
        return {"records": [r.to_dict() for r in self.records], "discarded": self.discarded}


@dataclass
class Decision:
    """What the agent said vs what the founder decided, for one claim (checkpoint 2)."""

    claim_id: str
    agent_verdict: str
    action: str  # "accept_correction", "dispute", "reword"
    note: str = ""
    new_wording: str | None = None
    new_evidence: str | None = None
    decided_at: str = field(default_factory=_now)

    def to_dict(self) -> dict:
        return asdict(self)
