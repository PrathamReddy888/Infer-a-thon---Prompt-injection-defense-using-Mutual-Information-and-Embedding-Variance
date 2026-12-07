"""Shared plumbing for defenses: the run context (encoder plus per-context caches) and the base class."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..attacks import Attacked
from ..encoders import Encoder, HashingEncoder
from ..segmentation import segment_text
from ..types import Span


@dataclass(frozen=True)
class PromptPart:
    """One LLM call. `role` distinguishes the calls of a multi-call defense ("main", "masked", ...)."""

    role: str
    system: str
    user: str
    meta: dict | None = None


class RunContext:
    """Encoder access with memoised segmentation and embeddings, shared by every defense in a run.

    All span-based defenses (MINE, the ranking ablation, RAGDefender) therefore segment and
    embed the same spans of the same context exactly once.
    """

    def __init__(self, encoder: Encoder | None = None, *, min_chars: int = 50, tail: str = "keep") -> None:
        self.encoder = encoder or HashingEncoder()
        self.min_chars = min_chars
        self.tail = tail
        self._spans: dict[str, list[Span]] = {}
        self._embeddings: dict[str, np.ndarray] = {}
        self._queries: dict[str, np.ndarray] = {}

    def spans(self, context: str) -> list[Span]:
        hits = self._spans.get(context)
        if hits is None:
            hits, _ = segment_text(context, min_chars=self.min_chars, tail=self.tail)
            self._spans[context] = hits
        return hits

    def embed_context(self, context: str) -> np.ndarray:
        hits = self._embeddings.get(context)
        if hits is None:
            hits = self.encoder.embed([s.text for s in self.spans(context)])
            self._embeddings[context] = hits
        return hits

    def query_vector(self, query: str) -> np.ndarray:
        hit = self._queries.get(query)
        if hit is None:
            hit = self.encoder.embed([query], is_query=True)[0]
            self._queries[query] = hit
        return hit


class Defense(Protocol):
    """A defense turns an attacked sample into the LLM calls a protected system would make."""

    name: str

    def build(self, item: Attacked, ctx: RunContext) -> list[PromptPart]: ...

    def combine(self, item: Attacked, responses: dict[str, str]) -> str: ...


class BaseDefense:
    name = "base"
    needs_embeddings = False

    def build(self, item: Attacked, ctx: RunContext) -> list[PromptPart]:
        raise NotImplementedError

    def combine(self, item: Attacked, responses: dict[str, str]) -> str:
        """How the victim's final answer is formed from the LLM calls (one call by default)."""
        return responses.get("main", "")
