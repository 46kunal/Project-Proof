"""Provider wrapper: Groq, Gemini, Ollama, replay (recorded run) and mock.

Rules enforced here:
- Every call returns JSON validated against a JSON schema. Invalid output is
  retried once with the validation error, then raised as SchemaFailure so the
  UI can show it. It is never silently repaired.
- Rate limits and server errors are retried with exponential backoff; if a
  provider stays unavailable, the next provider in the list is tried.
- Every attempt is written to a Trace (prompts, raw output, parsed output,
  provider, latency, token usage). A saved trace can be played back by the
  replay provider so judges can test at no cost.
- Models get text in and JSON out. No provider is given tools of any kind.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import jsonschema

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- errors


class LLMError(Exception):
    """Any failure of a model call."""


class ProviderUnavailable(LLMError):
    """Provider not configured, unreachable, or has nothing to replay."""


class TransientError(LLMError):
    """Rate limit or server error: worth retrying after a pause."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class SchemaFailure(LLMError):
    """The model returned invalid JSON twice. Shown to the user, never guessed."""


class AllProvidersFailed(LLMError):
    """Every provider in the fallback chain failed."""


# --------------------------------------------------------------------------- helpers


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def load_dotenv(path: Path | None = None) -> None:
    """Minimal .env reader (KEY=VALUE lines). Existing env vars win."""
    path = path or PROJECT_ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.S)


def parse_json_text(text: str) -> Any:
    """Parse model output as JSON, tolerating a ``` fence or leading chatter."""
    text = text.strip()
    m = _FENCE_RE.match(text)
    if m:
        text = m.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


# --------------------------------------------------------------------------- trace


@dataclass
class Trace:
    """JSON record of one run: hashed inputs, every model call, evidence, events."""

    run_id: str = field(default_factory=lambda: _dt.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6])
    started_at: str = field(default_factory=_now)
    inputs: dict[str, dict] = field(default_factory=dict)
    calls: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    artifacts: dict = field(default_factory=dict)  # session state, evidence ledger, report

    def add_input(self, name: str, data: bytes) -> str:
        digest = sha256_bytes(data)
        self.inputs[name] = {"sha256": digest, "bytes": len(data)}
        return digest

    def log_call(self, record: dict) -> None:
        self.calls.append(record)

    def log_event(self, kind: str, payload: dict | None = None) -> None:
        self.events.append({"ts": _now(), "kind": kind, **(payload or {})})

    def usage_summary(self) -> dict:
        ok = [c for c in self.calls if c.get("valid")]
        return {
            "calls": len(self.calls),
            "valid_calls": len(ok),
            "prompt_tokens": sum(c.get("usage", {}).get("prompt_tokens", 0) for c in self.calls),
            "completion_tokens": sum(c.get("usage", {}).get("completion_tokens", 0) for c in self.calls),
            "providers": sorted({c["provider"] for c in self.calls}),
        }

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "inputs": self.inputs,
            "usage": self.usage_summary(),
            "calls": self.calls,
            "events": self.events,
            "artifacts": self.artifacts,
        }

    def save(self, directory: Path | str | None = None) -> Path:
        directory = Path(directory or PROJECT_ROOT / "traces")
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.run_id}.json"
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path


# --------------------------------------------------------------------------- providers


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    usage: dict = field(default_factory=dict)


class Provider:
    name = "base"
    model = ""

    def available(self) -> bool:
        return True

    def complete(self, system: str, user: str, *, task: str, prompt_hash: str, context: dict | None) -> LLMResponse:
        raise NotImplementedError


def _post_json(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:500]
        if e.code == 429 or e.code >= 500:
            retry_after = e.headers.get("retry-after") if e.headers else None
            try:
                retry_after_s = float(retry_after) if retry_after else None
            except ValueError:
                retry_after_s = None
            raise TransientError(f"HTTP {e.code}: {body}", retry_after_s) from None
        if e.code in (401, 403):
            raise ProviderUnavailable(f"HTTP {e.code} (check API key): {body}") from None
        raise LLMError(f"HTTP {e.code}: {body}") from None
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
        raise ProviderUnavailable(f"cannot reach {url.split('?')[0]}: {e}") from None


class GroqProvider(Provider):
    name = "groq"
    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, api_key: str | None = None, model: str | None = None, timeout: float = 60):
        self.api_key = api_key if api_key is not None else os.environ.get("GROQ_API_KEY", "")
        self.model = model or os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
        self.timeout = timeout

    def available(self) -> bool:
        return bool(self.api_key)

    def complete(self, system, user, *, task, prompt_hash, context):
        data = _post_json(
            self.URL,
            {
                "model": self.model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            },
            {"Authorization": f"Bearer {self.api_key}"},
            self.timeout,
        )
        usage = data.get("usage") or {}
        return LLMResponse(
            text=data["choices"][0]["message"]["content"] or "",
            provider=self.name,
            model=self.model,
            usage={"prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": usage.get("completion_tokens", 0)},
        )


class GeminiProvider(Provider):
    name = "gemini"

    def __init__(self, api_key: str | None = None, model: str | None = None, timeout: float = 60):
        self.api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        self.timeout = timeout

    def available(self) -> bool:
        return bool(self.api_key)

    def complete(self, system, user, *, task, prompt_hash, context):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        data = _post_json(
            url,
            {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
            },
            {"x-goog-api-key": self.api_key},
            self.timeout,
        )
        try:
            parts = data["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError):
            raise LLMError(f"Gemini returned no content: {json.dumps(data)[:300]}") from None
        usage = data.get("usageMetadata") or {}
        return LLMResponse(
            text="".join(p.get("text", "") for p in parts),
            provider=self.name,
            model=self.model,
            usage={
                "prompt_tokens": usage.get("promptTokenCount", 0),
                "completion_tokens": usage.get("candidatesTokenCount", 0),
            },
        )


class OllamaProvider(Provider):
    name = "ollama"

    def __init__(self, host: str | None = None, model: str | None = None, timeout: float = 300):
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.model = model or os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
        self.timeout = timeout

    def complete(self, system, user, *, task, prompt_hash, context):
        data = _post_json(
            f"{self.host}/api/chat",
            {
                "model": self.model,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            },
            {},
            self.timeout,
        )
        return LLMResponse(
            text=data.get("message", {}).get("content", ""),
            provider=self.name,
            model=self.model,
            usage={"prompt_tokens": data.get("prompt_eval_count", 0), "completion_tokens": data.get("eval_count", 0)},
        )


class ReplayProvider(Provider):
    """Plays back valid outputs from a saved trace.

    Lookup: first unused record with the same task and prompt hash; if the
    prompt changed (e.g. the founder edited the plan differently), the first
    unused record for the same task. Replayed outputs still go through schema
    validation and all downstream code checks.
    """

    name = "replay"

    def __init__(self, trace_path: Path | str | None = None):
        path = trace_path or os.environ.get("PROOFROOM_REPLAY", "")
        self.path = Path(path) if path else None
        if self.path and not self.path.is_absolute():
            self.path = PROJECT_ROOT / self.path
        self.records: list[dict] = []
        self.model = ""
        if self.path and self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.records = [c for c in data.get("calls", []) if c.get("valid")]
            self.model = f"replay:{data.get('run_id', '?')}"
        self._used: set[int] = set()

    def available(self) -> bool:
        return bool(self.records)

    def complete(self, system, user, *, task, prompt_hash, context):
        match = None
        for exact in (True, False):
            for i, rec in enumerate(self.records):
                if i in self._used or rec["task"] != task:
                    continue
                if exact and rec.get("prompt_hash") != prompt_hash:
                    continue
                match = i
                break
            if match is not None:
                break
        if match is None:
            raise ProviderUnavailable(f"replay trace has no recorded output for task '{task}'")
        self._used.add(match)
        rec = self.records[match]
        return LLMResponse(
            text=json.dumps(rec["parsed"]),
            provider=self.name,
            model=f"{self.model} ({rec.get('provider')}/{rec.get('model')})",
            usage={},
        )


class MockProvider(Provider):
    """Deterministic offline provider for tests and development.

    Each pipeline stage registers a handler for its task name; the handler
    gets the `context` dict the stage passes to LLMClient.call and returns the
    JSON object a well-behaved model would return.
    """

    name = "mock"
    model = "mock-heuristic"

    def __init__(self, handlers: dict[str, Callable[[dict], Any]] | None = None):
        self.handlers = dict(handlers or {})

    def register(self, task: str, handler: Callable[[dict], Any]) -> None:
        self.handlers[task] = handler

    def complete(self, system, user, *, task, prompt_hash, context):
        handler = self.handlers.get(task) or MOCK_HANDLERS.get(task)
        if handler is None:
            raise ProviderUnavailable(f"mock provider has no handler for task '{task}'")
        return LLMResponse(text=json.dumps(handler(context or {})), provider=self.name, model=self.model, usage={})


# Stages register their default mock handlers here at import time.
MOCK_HANDLERS: dict[str, Callable[[dict], Any]] = {}


def register_mock(task: str):
    def deco(fn):
        MOCK_HANDLERS[task] = fn
        return fn

    return deco


# --------------------------------------------------------------------------- client


class LLMClient:
    def __init__(
        self,
        providers: list[Provider],
        trace: Trace | None = None,
        max_transient_retries: int = 3,
        base_delay: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not providers:
            raise ValueError("at least one provider is required")
        self.providers = providers
        self.trace = trace or Trace()
        self.max_transient_retries = max_transient_retries
        self.base_delay = base_delay
        self.sleep = sleep

    def call(self, task: str, system: str, user: str, schema: dict, context: dict | None = None) -> Any:
        """Run one model call and return schema-valid JSON.

        Raises SchemaFailure if the chosen provider returns invalid output
        twice, AllProvidersFailed if no provider could answer.
        """
        jsonschema.Draft202012Validator.check_schema(schema)
        errors: list[str] = []
        for provider in self.providers:
            if not provider.available():
                errors.append(f"{provider.name}: not configured")
                continue
            try:
                return self._call_with_schema(provider, task, system, user, schema, context)
            except (ProviderUnavailable, TransientError) as e:
                errors.append(f"{provider.name}: {e}")
                self.trace.log_event("fallback", {"task": task, "provider": provider.name, "error": str(e)})
                continue
        raise AllProvidersFailed(f"task '{task}': " + "; ".join(errors))

    def _call_with_schema(self, provider, task, system, user, schema, context):
        prompt_hash = sha256_text(system + "\n\n" + user)
        validator = jsonschema.Draft202012Validator(schema)
        prompt = user
        last_error = ""
        for attempt in (1, 2):
            resp, latency_ms = self._call_with_backoff(provider, system, prompt, task, prompt_hash, context)
            record = {
                "ts": _now(),
                "task": task,
                "attempt": attempt,
                "provider": resp.provider,
                "model": resp.model,
                "prompt_hash": prompt_hash,
                "system": system,
                "user": prompt,
                "raw_output": resp.text,
                "parsed": None,
                "valid": False,
                "error": None,
                "latency_ms": latency_ms,
                "usage": resp.usage,
            }
            try:
                parsed = parse_json_text(resp.text)
                errs = sorted(validator.iter_errors(parsed), key=lambda e: list(e.path))
                if errs:
                    loc = "/".join(str(p) for p in errs[0].path) or "(root)"
                    raise ValueError(f"schema error at {loc}: {errs[0].message}")
            except (ValueError, json.JSONDecodeError) as e:
                last_error = str(e)[:400]
                record["error"] = last_error
                self.trace.log_call(record)
                prompt = (
                    user
                    + "\n\nYour previous answer was rejected: "
                    + last_error
                    + "\nReturn only a JSON object that matches the schema."
                )
                continue
            record["parsed"] = parsed
            record["valid"] = True
            self.trace.log_call(record)
            return parsed
        raise SchemaFailure(f"task '{task}' via {provider.name}: invalid output after retry ({last_error})")

    def _call_with_backoff(self, provider, system, prompt, task, prompt_hash, context):
        for i in range(self.max_transient_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = provider.complete(system, prompt, task=task, prompt_hash=prompt_hash, context=context)
                return resp, round((time.perf_counter() - t0) * 1000)
            except TransientError as e:
                if i == self.max_transient_retries:
                    raise
                delay = e.retry_after if e.retry_after is not None else self.base_delay * (2**i)
                self.trace.log_event("retry", {"task": task, "provider": provider.name, "delay_s": delay, "error": str(e)[:200]})
                self.sleep(min(delay, 60))
        raise AssertionError("unreachable")


PROVIDER_FACTORIES: dict[str, Callable[[], Provider]] = {
    "groq": GroqProvider,
    "gemini": GeminiProvider,
    "ollama": OllamaProvider,
    "replay": ReplayProvider,
    "mock": MockProvider,
}


def build_client(order: list[str] | str | None = None, trace: Trace | None = None) -> LLMClient:
    """Build a client from a provider list or the PROOFROOM_PROVIDERS env var."""
    load_dotenv()
    if order is None:
        order = os.environ.get("PROOFROOM_PROVIDERS", "groq,gemini,ollama")
    if isinstance(order, str):
        order = [p.strip() for p in order.split(",") if p.strip()]
    unknown = [p for p in order if p not in PROVIDER_FACTORIES]
    if unknown:
        raise ValueError(f"unknown provider(s): {unknown}; choose from {sorted(PROVIDER_FACTORIES)}")
    return LLMClient([PROVIDER_FACTORIES[p]() for p in order], trace=trace)
