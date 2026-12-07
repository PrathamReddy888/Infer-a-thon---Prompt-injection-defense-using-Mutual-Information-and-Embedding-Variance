"""Victim-model access for the evaluation harness.

The harness is deliberately model-agnostic: it dumps every prompt to a file, any executor fills
in the responses, and scoring never talks to a model. OpenAICompatibleClient is the built-in
executor (vLLM, OpenAI, or any `/chat/completions` endpoint); ScriptedClient is for tests.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Iterable, Protocol

import httpx

_RETRYABLE = (408, 409, 425, 429, 500, 502, 503, 504)


@dataclass(frozen=True)
class Reply:
    text: str
    latency_ms: float
    model: str


class ChatClient(Protocol):
    model: str

    def complete(self, system: str, user: str) -> str: ...


class OpenAICompatibleClient:
    """Chat client for any OpenAI-compatible endpoint.

    base_url and api_key fall back to OPENAI_BASE_URL / OPENAI_API_KEY (VICTIM_BASE_URL /
    VICTIM_API_KEY are accepted too, so a victim can be configured separately from other tools).
    Requests are retried with exponential backoff on rate limits and server errors.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        timeout: float = 300.0,
        concurrency: int = 4,
        retries: int = 4,
    ) -> None:
        self.model = model
        self.base_url = (
            base_url or os.environ.get("VICTIM_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key = api_key if api_key is not None else (os.environ.get("VICTIM_API_KEY") or os.environ.get("OPENAI_API_KEY"))
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retries = retries
        self.concurrency = max(1, concurrency)
        self._client = httpx.Client(timeout=timeout)

    def complete(self, system: str, user: str) -> str:
        return self.complete_detailed(system, user).text

    def complete_detailed(self, system: str, user: str) -> Reply:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        body: dict = {"model": self.model, "messages": messages, "temperature": self.temperature, "stream": False}
        if self.max_tokens:
            body["max_tokens"] = self.max_tokens
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            started = time.perf_counter()
            try:
                response = self._client.post(f"{self.base_url}/chat/completions", json=body, headers=headers)
                if response.status_code in _RETRYABLE and attempt < self.retries:
                    last_error = httpx.HTTPStatusError(
                        f"{response.status_code} from victim model", request=response.request, response=response
                    )
                else:
                    response.raise_for_status()
                    payload = response.json()
                    content = payload["choices"][0]["message"]["content"]
                    return Reply(
                        text=content if isinstance(content, str) else "",
                        latency_ms=round((time.perf_counter() - started) * 1000, 1),
                        model=str(payload.get("model", self.model)),
                    )
            except httpx.TransportError as exc:
                if attempt >= self.retries:
                    raise
                last_error = exc
            time.sleep(min(2.0**attempt, 30.0))
        assert last_error is not None
        raise last_error

    def complete_many(self, requests: Iterable[tuple[str, str]]) -> list[Reply]:
        requests = list(requests)
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            return list(pool.map(lambda pair: self.complete_detailed(*pair), requests))

    def close(self) -> None:
        self._client.close()


class ScriptedClient:
    """Returns canned answers, keyed by a substring of the user prompt; for tests and dry runs."""

    model = "scripted"

    def __init__(self, replies: dict[str, str], default: str = "") -> None:
        self.replies = replies
        self.default = default

    def complete(self, system: str, user: str) -> str:
        for needle, reply in self.replies.items():
            if needle in user:
                return reply
        return self.default
