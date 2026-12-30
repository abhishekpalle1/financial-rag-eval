"""LLM client abstraction.

``GeminiClient`` is lazy and network-gated (``FINDER_ALLOW_NETWORK=1`` plus ``GEMINI_API_KEY``).
``ScriptedLLMClient`` and ``OfflineExtractiveClient`` are deterministic offline clients for tests
and dry runs; their outputs are never reportable generation results.

Every client appends one record per ``generate`` call to ``usage_log`` (see ``usage_record``) so
evaluation can count paid calls, cache hits and tokens. ``CachedLLMClient`` wraps any client with a
file cache keyed by the exact request (model parameters, system prompt, prompt and schema).
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import os
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol, TypeVar

from finder_lab.utils.env import require_env, require_network
from finder_lab.utils.hashing import hash_obj
from finder_lab.utils.tokenization import lexical_tokens

T = TypeVar("T")

REFUSAL_TEXT = (
    "I cannot answer this question from the provided 10-K excerpts: the retrieved evidence is "
    "insufficient or inconclusive."
)


class LLMError(RuntimeError):
    pass


class LLMTimeoutError(LLMError):
    pass


class LLMRateLimitError(LLMError):
    pass


class LLMClient(Protocol):
    name: str
    usage_log: list[dict[str, Any]]

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        json_schema: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> str: ...


def usage_record(
    model: str,
    *,
    billable: bool,
    status: str = "ok",
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    other_tokens: int | None = None,
    latency_ms: float | None = None,
    cached: bool = False,
    thinking_tokens: int | None = None,
) -> dict[str, Any]:
    """One LLM request. ``billable`` marks a request sent to a paid API (cache hits and offline
    stand-ins are not); ``None`` token counts mean the provider did not report usage.
    ``output_tokens`` excludes ``thinking_tokens`` (Gemini reports them separately), so each
    billed token is counted exactly once."""
    return {
        "model": model,
        "billable": billable,
        "cached": cached,
        "status": status,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "thinking_tokens": thinking_tokens,
        "other_tokens": other_tokens,
        "latency_ms": None if latency_ms is None else round(latency_ms, 3),
    }


def _status(exc: BaseException) -> str:
    if isinstance(exc, LLMTimeoutError):
        return "timeout"
    if isinstance(exc, LLMRateLimitError):
        return "rate_limited"
    return "error"


def call_with_timeout(fn: Callable[[], T], timeout_s: float | None) -> T:
    if not timeout_s:
        return fn()
    pool = cf.ThreadPoolExecutor(max_workers=1)
    future = pool.submit(fn)
    try:
        return future.result(timeout=timeout_s)
    except cf.TimeoutError as exc:
        raise LLMTimeoutError(f"LLM call exceeded {timeout_s}s") from exc
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


class GeminiClient:  # pragma: no cover - remote API
    def __init__(self, model: str, temperature: float = 0.0, max_output: int = 1024):
        self.name = model
        self.model = model
        self.temperature = temperature
        self.max_output = max_output
        self._client = None
        self.usage_log: list[dict[str, Any]] = []

    def _get(self):
        if self._client is None:
            require_network(f"Gemini model {self.model}")
            key = require_env("GEMINI_API_KEY", "Gemini API calls")
            from google import genai

            self._client = genai.Client(api_key=key)
        return self._client

    def generate(self, prompt, system=None, json_schema=None, timeout_s=None) -> str:
        from google.genai import errors, types

        cfg: dict[str, Any] = {
            "temperature": self.temperature,
            "max_output_tokens": self.max_output,
        }
        if system:
            cfg["system_instruction"] = system
        if json_schema is not None:
            cfg["response_mime_type"] = "application/json"
            cfg["response_json_schema"] = json_schema

        def _call() -> Any:
            return self._get().models.generate_content(
                model=self.model, contents=prompt, config=types.GenerateContentConfig(**cfg)
            )

        t0 = time.perf_counter()
        try:
            resp = call_with_timeout(_call, timeout_s)
        except errors.APIError as exc:
            rate_limited = getattr(exc, "code", None) == 429
            # A 429 is rejected before inference; other failures may still be billed (unknown).
            self.usage_log.append(usage_record(
                self.model, billable=not rate_limited,
                status="rate_limited" if rate_limited else "error",
                latency_ms=(time.perf_counter() - t0) * 1000))
            if rate_limited:
                raise LLMRateLimitError(str(exc)) from exc
            raise LLMError(str(exc)) from exc
        except LLMError as exc:
            self.usage_log.append(usage_record(self.model, billable=True, status=_status(exc),
                                               latency_ms=(time.perf_counter() - t0) * 1000))
            raise
        um = getattr(resp, "usage_metadata", None)
        thinking = other = None
        if um is not None:
            # candidates_token_count excludes thoughts; both are billed at the output rate on
            # the Gemini Developer API, priced once each via thinking_per_1m_tokens.
            thinking = getattr(um, "thoughts_token_count", None) or 0
            other = getattr(um, "tool_use_prompt_token_count", None) or 0
        self.usage_log.append(usage_record(
            self.model, billable=True,
            input_tokens=getattr(um, "prompt_token_count", None) if um is not None else None,
            output_tokens=getattr(um, "candidates_token_count", None) if um is not None else None,
            thinking_tokens=thinking, other_tokens=other,
            latency_ms=(time.perf_counter() - t0) * 1000))
        return resp.text or ""


class ScriptedLLMClient:
    """Returns queued responses (or a callable's output) and records every prompt.

    ``usage`` (token counts) simulates a billed provider; without it calls are non-billable unless
    ``billable=True``, which simulates a provider that does not report usage."""

    def __init__(
        self,
        responses: Sequence[str | Exception] | Callable[[str], str] = (),
        name: str = "scripted",
        delay_s: float = 0.0,
        usage: dict[str, int] | None = None,
        billable: bool | None = None,
    ):
        self.name = name
        self._fn = responses if callable(responses) else None
        self._queue = [] if callable(responses) else list(responses)
        self.delay_s = delay_s
        self.usage = usage
        self.billable = usage is not None if billable is None else billable
        self.calls: list[dict[str, Any]] = []
        self.usage_log: list[dict[str, Any]] = []

    def generate(self, prompt, system=None, json_schema=None, timeout_s=None) -> str:
        self.calls.append({"prompt": prompt, "system": system, "json_schema": json_schema})
        try:
            out = self._generate(prompt, timeout_s)
        except LLMError as exc:
            self.usage_log.append(
                usage_record(self.name, billable=self.billable, status=_status(exc)))
            raise
        self.usage_log.append(usage_record(self.name, billable=self.billable, **(self.usage or {})))
        return out

    def _generate(self, prompt: str, timeout_s: float | None) -> str:
        def _call() -> str:
            if self.delay_s:
                time.sleep(self.delay_s)
            if self._fn is not None:
                return self._fn(prompt)
            if not self._queue:
                raise LLMError("ScriptedLLMClient has no responses left")
            item = self._queue.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        return call_with_timeout(_call, timeout_s)


_REF_HEADER = re.compile(r"^\[Ref ID: (\d+) \|[^\]]*\]\s*$", re.M)
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9$(])|\n+")


class OfflineExtractiveClient:
    """Deterministic extractive 'generator': returns the context sentence with the highest lexical
    overlap with the question, cited with its Ref ID, or the refusal formula if overlap is too low.
    Relies on the prompt layout produced by ``finder_lab.generation.prompts``."""

    name = "offline-extractive"

    def __init__(self, min_overlap: int = 2):
        self.min_overlap = min_overlap
        self.usage_log: list[dict[str, Any]] = []

    def generate(self, prompt, system=None, json_schema=None, timeout_s=None) -> str:
        self.usage_log.append(usage_record(self.name, billable=False))
        q_match = re.search(r"^Question:\s*(.+)$", prompt, re.M)
        question = q_match.group(1) if q_match else ""
        q_terms = frozenset(lexical_tokens(question))
        headers = list(_REF_HEADER.finditer(prompt))
        best: tuple[int, int, str] | None = None
        for i, h in enumerate(headers):
            end = headers[i + 1].start() if i + 1 < len(headers) else prompt.find("\nQuestion:", h.end())
            body = prompt[h.end() : end if end > 0 else len(prompt)]
            for sent in _SENT.split(body):
                sent = sent.strip()
                if not sent or sent.startswith("|---"):
                    continue
                overlap = len(q_terms & frozenset(lexical_tokens(sent)))
                if best is None or overlap > best[0]:
                    best = (overlap, int(h.group(1)), sent)
        if best is None or best[0] < self.min_overlap:
            return REFUSAL_TEXT
        return f"{best[2]} [Ref {best[1]}]"


class CachedLLMClient:
    """File cache around a client. The key hashes ``namespace``, ``params`` (provider, model,
    temperature, output limit, prompt/schema versions, ...) and the exact system prompt, prompt and
    JSON schema, so any change to inputs or model settings misses. Failures are never cached; a
    hit is logged as ``cached`` and non-billable."""

    def __init__(
        self, inner: LLMClient, cache_dir: str | Path, namespace: str, params: dict[str, Any]
    ):
        self.inner = inner
        self.name = inner.name
        self.dir = Path(cache_dir) / namespace
        self.namespace = namespace
        self.params = params
        self.usage_log: list[dict[str, Any]] = []

    def key(self, prompt: str, system: str | None, json_schema: dict[str, Any] | None) -> str:
        return hash_obj({"namespace": self.namespace, "params": self.params, "system": system,
                         "prompt": prompt, "json_schema": json_schema}, length=32)

    def generate(self, prompt, system=None, json_schema=None, timeout_s=None) -> str:
        key = self.key(prompt, system, json_schema)
        path = self.dir / key[:2] / f"{key}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            self.usage_log.append({**data["usage"], "billable": False, "cached": True,
                                   "latency_ms": None})
            return data["text"]
        n0 = len(self.inner.usage_log)
        try:
            text = self.inner.generate(prompt, system, json_schema, timeout_s)
        finally:
            self.usage_log.extend(self.inner.usage_log[n0:])
        usage = self.inner.usage_log[-1] if len(self.inner.usage_log) > n0 else usage_record(
            self.name, billable=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"key": key, "namespace": self.namespace, "params": self.params,
                                   "text": text, "usage": usage}, ensure_ascii=False),
                       encoding="utf-8")
        os.replace(tmp, path)
        return text


def build_llm_client(provider: str, model: str, temperature: float = 0.0, max_output: int = 1024) -> LLMClient:
    if provider == "gemini":
        return GeminiClient(model, temperature, max_output)
    if provider == "offline_extractive":
        return OfflineExtractiveClient()
    raise ValueError(f"Unknown LLM provider: {provider}")