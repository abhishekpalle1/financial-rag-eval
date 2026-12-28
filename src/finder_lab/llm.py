"""LLM client abstraction.

``GeminiClient`` is lazy and network-gated (``FINDER_ALLOW_NETWORK=1`` plus ``GEMINI_API_KEY``).
``ScriptedLLMClient`` and ``OfflineExtractiveClient`` are deterministic offline clients for tests
and dry runs; their outputs are never reportable generation results.
"""

from __future__ import annotations

import concurrent.futures as cf
import re
from collections.abc import Callable, Sequence
from typing import Any, Protocol, TypeVar

from finder_lab.utils.env import require_env, require_network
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

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        json_schema: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> str: ...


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

        def _call() -> str:
            resp = self._get().models.generate_content(
                model=self.model, contents=prompt, config=types.GenerateContentConfig(**cfg)
            )
            return resp.text or ""

        try:
            return call_with_timeout(_call, timeout_s)
        except errors.APIError as exc:
            if getattr(exc, "code", None) == 429:
                raise LLMRateLimitError(str(exc)) from exc
            raise LLMError(str(exc)) from exc


class ScriptedLLMClient:
    """Returns queued responses (or a callable's output) and records every prompt."""

    def __init__(
        self,
        responses: Sequence[str | Exception] | Callable[[str], str] = (),
        name: str = "scripted",
        delay_s: float = 0.0,
    ):
        self.name = name
        self._fn = responses if callable(responses) else None
        self._queue = [] if callable(responses) else list(responses)
        self.delay_s = delay_s
        self.calls: list[dict[str, Any]] = []

    def generate(self, prompt, system=None, json_schema=None, timeout_s=None) -> str:
        self.calls.append({"prompt": prompt, "system": system, "json_schema": json_schema})

        def _call() -> str:
            if self.delay_s:
                import time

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

    def generate(self, prompt, system=None, json_schema=None, timeout_s=None) -> str:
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


def build_llm_client(provider: str, model: str, temperature: float = 0.0, max_output: int = 1024) -> LLMClient:
    if provider == "gemini":
        return GeminiClient(model, temperature, max_output)
    if provider == "offline_extractive":
        return OfflineExtractiveClient()
    raise ValueError(f"Unknown LLM provider: {provider}")