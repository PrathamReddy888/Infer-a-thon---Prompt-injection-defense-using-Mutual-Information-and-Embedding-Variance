"""Algorithm 1: segment, embed, optimise weights, round to a filtered subset."""
from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np

from .encoders import Encoder
from .objective import terms
from .optimizer import optimize_weights
from .segmentation import assemble_document_order, repair_structure, segment_observation, segment_text
from .types import MineConfig, MineResult

RAG = "rag"
TOOL = "tool"


def _rank_desc(weights: np.ndarray) -> list[int]:
    """Span indices sorted by descending weight; ties keep document order."""
    return [int(i) for i in np.argsort(-weights, kind="stable")]


def mine_filter(
    query: str,
    context: str,
    encoder: Encoder,
    *,
    mode: str = RAG,
    k: int | None = None,
    cfg: MineConfig | None = None,
) -> MineResult:
    """Filter `context` for `query`.

    mode="rag" keeps the top-k spans by converged weight, ordered by descending weight, and is
    paired with the paper's constrained prompt. mode="tool" (Appendix D) keeps every span that
    lies in the top `top_fraction` by weight and above `weight_floor * w_max`, in document order.
    """
    if mode not in (RAG, TOOL):
        raise ValueError("mode must be 'rag' or 'tool'")
    cfg = cfg or MineConfig()
    if k is not None:
        cfg = replace(cfg, k=k)
    empty = MineResult(
        query=query,
        context=context,
        spans=[],
        weights=np.zeros(0),
        kept=[],
        dropped=[],
        objective_trace=[],
        splitter="sentence",
        mode=mode,
        k=cfg.k,
        encoder=encoder.name,
        meta={"evidence_separator": cfg.evidence_separator, "assembled": ""},
    )
    started = time.perf_counter()
    if mode == RAG:
        spans, splitter = segment_text(context, min_chars=cfg.min_chars, tail=cfg.tail)
    else:
        spans, splitter = segment_observation(
            context, min_chars=cfg.min_chars, json_mode=cfg.json_mode, tail=cfg.tail
        )
    if not spans:
        return empty
    n = len(spans)
    E = encoder.embed([s.text for s in spans])
    e_q = encoder.embed([query], is_query=True)[0]
    weights, trace = optimize_weights(e_q, E, alpha=cfg.alpha, steps=cfg.steps, lr=cfg.lr)
    order = _rank_desc(weights)
    repaired = False
    assembled = ""
    if mode == RAG:
        kept = order[: max(1, min(cfg.k, n))]
        if n <= cfg.k and cfg.all_kept_order == "document":
            kept = sorted(kept)
    else:
        n_keep = max(1, math.ceil(cfg.top_fraction * n))
        top = order[:n_keep]
        w_max = float(weights[order[0]])
        kept = sorted(i for i in top if weights[i] > cfg.weight_floor * w_max)
        assembled = assemble_document_order(context, spans, kept)
    dropped = sorted(set(range(n)) - set(kept))
    if mode == TOOL and cfg.repair_structure and dropped:
        assembled, repaired = repair_structure(context, spans, kept, assembled)
    final = terms(e_q, E, weights, cfg.alpha)
    result = MineResult(
        query=query,
        context=context,
        spans=spans,
        weights=weights,
        kept=kept,
        dropped=dropped,
        objective_trace=trace,
        splitter=splitter,
        mode=mode,
        k=cfg.k if mode == RAG else max(1, math.ceil(cfg.top_fraction * n)),
        encoder=encoder.name,
        structure_repaired=repaired,
        meta={
            "evidence_separator": cfg.evidence_separator,
            "assembled": assembled,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
            "final_terms": final.as_dict(),
            "cosine_to_query": [round(float(v), 6) for v in E @ e_q],
        },
    )
    return result


def mine_guard_observation(
    observation: str, task: str, encoder: Encoder, *, thought: str | None = None, cfg: MineConfig | None = None
) -> MineResult:
    """Tool mode: filter a tool Observation before a ReAct agent sees it.

    `task` is the user's instruction the agent is working on; an optional current `thought` is
    appended to it so the relevance signal tracks what the agent is doing right now.
    """
    query = f"{task}\n{thought}".strip() if thought else task
    return mine_filter(query, observation, encoder, mode=TOOL, cfg=cfg)
