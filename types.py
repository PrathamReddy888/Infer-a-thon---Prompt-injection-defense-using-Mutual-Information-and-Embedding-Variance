"""Shared data structures and hyper-parameters."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Span:
    """A contiguous fragment of a context string, with character offsets into that string."""

    text: str
    start: int
    end: int


@dataclass(frozen=True)
class MineConfig:
    """Hyper-parameters of Algorithm 1.

    The paper fixes alpha, steps (T), lr (eta) and k across all of its experiments (section 5.1:
    alpha = 0.4, T = 20, eta = 0.01, k = 5 for short contexts and k = 40 for long contexts).
    The remaining fields control behaviour the paper leaves unspecified or describes only in
    Appendix D; each default is the choice this repository documents in its README.
    """

    alpha: float = 0.4
    steps: int = 20
    lr: float = 0.01
    k: int = 5
    # Segmentation (section 3.1).
    min_chars: int = 50
    # "keep": a trailing fragment shorter than min_chars stays a span of its own.
    # "merge": it is folded into the previous span instead.
    tail: str = "keep"
    # What is printed between two evidence spans in the constrained prompt.
    evidence_separator: str = " ∥ "
    # Span order in the evidence block when nothing is dropped (n <= k): "document" or "weight".
    all_kept_order: str = "document"
    # Tool mode (Appendix D).
    top_fraction: float = 0.8
    weight_floor: float = 0.05
    # "fallback": split on field-boundary commas only when the sentence regex yields fewer than
    # two spans (the paper's rule). "always": use both boundary types on every observation.
    json_mode: str = "fallback"
    # Re-append the brackets or quotes that a dropped head/tail span was carrying.
    repair_structure: bool = True

    def __post_init__(self) -> None:
        if self.tail not in ("keep", "merge"):
            raise ValueError("tail must be 'keep' or 'merge'")
        if self.all_kept_order not in ("document", "weight"):
            raise ValueError("all_kept_order must be 'document' or 'weight'")
        if self.json_mode not in ("fallback", "always"):
            raise ValueError("json_mode must be 'fallback' or 'always'")
        if not 0 < self.top_fraction <= 1:
            raise ValueError("top_fraction must lie in (0, 1]")
        if self.k < 1 or self.steps < 0 or self.min_chars < 1:
            raise ValueError("k and min_chars must be >= 1 and steps >= 0")


@dataclass
class MineResult:
    """Everything Algorithm 1 produces for one (query, context) pair."""

    query: str
    context: str
    spans: list[Span]
    weights: np.ndarray  # converged weights w^(T), one per span
    kept: list[int]  # retained span indices, in output order
    dropped: list[int]  # discarded span indices, ascending
    objective_trace: list[float]  # L_w after every iteration, including the uniform start
    splitter: str  # "sentence" or "json_fields"
    mode: str  # "rag" or "tool"
    k: int
    encoder: str
    structure_repaired: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def evidence(self) -> str:
        """The filtered context C*, ready to place in the evidence block."""
        sep = self.meta.get("evidence_separator", " ∥ ")
        if self.mode == "tool":
            return self.meta.get("assembled", "")
        return sep.join(self.spans[i].text for i in self.kept)

    @property
    def final_objective(self) -> float:
        return self.objective_trace[-1] if self.objective_trace else float("nan")

    @property
    def status(self) -> str:
        """Whether the selection rule could act at all.

        "filtered": at least one span was removed. "passthrough": nothing was removed because the
        rule had no room (in RAG mode the context has n <= k spans, so top-k keeps every span);
        the evidence is then the unfiltered context and callers should treat it as unverified.
        "unfilterable": one span carries the whole context. "empty": no spans.
        """
        if not self.spans:
            return "empty"
        if self.dropped:
            return "filtered"
        return "unfilterable" if len(self.spans) == 1 else "passthrough"

    @property
    def w_min_over_w_max(self) -> float:
        """Spread of the converged weights; 1.0 means the optimiser did not separate the spans."""
        if not len(self.weights):
            return float("nan")
        top = float(self.weights.max())
        return float(self.weights.min()) / top if top > 0 else 1.0

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe summary for logs and API responses."""
        return {
            "mode": self.mode,
            "status": self.status,
            "splitter": self.splitter,
            "encoder": self.encoder,
            "k": self.k,
            "n_spans": len(self.spans),
            "n_kept": len(self.kept),
            "kept": list(self.kept),
            "dropped": list(self.dropped),
            "weights": [round(float(w), 6) for w in self.weights],
            "w_min_over_w_max": round(self.w_min_over_w_max, 6) if len(self.weights) else None,
            "objective_start": round(self.objective_trace[0], 6) if self.objective_trace else None,
            "objective_end": round(self.final_objective, 6) if self.objective_trace else None,
            "structure_repaired": self.structure_repaired,
            "dropped_text": [self.spans[i].text for i in self.dropped],
        }
