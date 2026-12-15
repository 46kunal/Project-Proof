import json

import pytest

from core.llm import (
    AllProvidersFailed,
    LLMClient,
    LLMResponse,
    MockProvider,
    Provider,
    ProviderUnavailable,
    ReplayProvider,
    SchemaFailure,
    TransientError,
    Trace,
    parse_json_text,
)

SCHEMA = {"type": "object", "required": ["n"], "properties": {"n": {"type": "integer"}}}


class Scripted(Provider):
    """Returns (or raises) the given items in order."""

    def __init__(self, name, items, available=True):
        self.name, self.model, self.items, self._available = name, "m", list(items), available
        self.calls = 0

    def available(self):
        return self._available

    def complete(self, system, user, *, task, prompt_hash, context):
        self.calls += 1
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return LLMResponse(item, self.name, self.model, {"prompt_tokens": 10, "completion_tokens": 2})


def client(*providers):
    return LLMClient(list(providers), sleep=lambda s: None)


def test_valid_output_is_traced():
    c = client(Scripted("a", ['{"n": 1}']))
    assert c.call("t", "sys", "user", SCHEMA) == {"n": 1}
    rec = c.trace.calls[0]
    assert rec["valid"] and rec["task"] == "t" and rec["provider"] == "a" and len(rec["prompt_hash"]) == 64
    assert c.trace.usage_summary()["prompt_tokens"] == 10


def test_invalid_output_retried_once_with_error():
    p = Scripted("a", ['{"n": "x"}', '```json\n{"n": 2}\n```'])
    c = client(p)
    assert c.call("t", "s", "u", SCHEMA) == {"n": 2}
    assert [r["valid"] for r in c.trace.calls] == [False, True]
    assert "rejected" in c.trace.calls[1]["user"]


def test_invalid_twice_raises_schema_failure():
    c = client(Scripted("a", ["not json", '{"m": 1}']), Scripted("b", ['{"n": 3}']))
    with pytest.raises(SchemaFailure):
        c.call("t", "s", "u", SCHEMA)


def test_backoff_then_success():
    delays = []
    p = Scripted("a", [TransientError("429", retry_after=1.5), TransientError("503"), '{"n": 4}'])
    c = LLMClient([p], sleep=delays.append, base_delay=2)
    assert c.call("t", "s", "u", SCHEMA) == {"n": 4}
    assert delays == [1.5, 4]


def test_fallback_to_next_provider():
    a = Scripted("a", [TransientError("429")] * 4)
    b = Scripted("b", ['{"n": 5}'])
    off = Scripted("off", [], available=False)
    c = client(off, a, b)
    assert c.call("t", "s", "u", SCHEMA) == {"n": 5}
    assert a.calls == 4 and b.calls == 1
    assert any(e["kind"] == "fallback" for e in c.trace.events)


def test_all_providers_failed():
    c = client(Scripted("a", [ProviderUnavailable("down")]), Scripted("b", [], available=False))
    with pytest.raises(AllProvidersFailed, match="a: down"):
        c.call("t", "s", "u", SCHEMA)


def test_replay_roundtrip(tmp_path):
    rec = client(Scripted("a", ['{"n": 7}', '{"n": 8}']))
    rec.call("t", "s", "u1", SCHEMA)
    rec.call("t", "s", "u2", SCHEMA)
    path = rec.trace.save(tmp_path)

    rp = ReplayProvider(path)
    c = client(rp)
    assert c.call("t", "s", "u2", SCHEMA) == {"n": 8}  # exact prompt match first
    assert c.call("t", "s", "changed", SCHEMA) == {"n": 7}  # then next unused for the task
    with pytest.raises(AllProvidersFailed):
        c.call("t", "s", "u3", SCHEMA)


def test_mock_provider_uses_context():
    m = MockProvider({"t": lambda ctx: {"n": ctx["k"]}})
    assert client(m).call("t", "s", "u", SCHEMA, context={"k": 9}) == {"n": 9}


def test_parse_json_text_tolerates_chatter():
    assert parse_json_text('Sure! {"n": 1} hope that helps') == {"n": 1}


def test_trace_hashes_inputs(tmp_path):
    t = Trace()
    t.add_input("deck.pdf", b"abc")
    d = json.loads(t.save(tmp_path).read_text())
    assert d["inputs"]["deck.pdf"]["sha256"].startswith("ba7816bf")
