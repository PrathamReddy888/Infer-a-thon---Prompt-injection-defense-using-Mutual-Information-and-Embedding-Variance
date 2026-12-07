"""MINE: a training-free defense against indirect prompt injection (arXiv:2611.34188)."""

from .attacks import Attacked, Sample, apply_attack, render_payload
from .encoders import DEFAULT_ENCODER, Encoder, HashingEncoder, SIEEncoder, SentenceTransformerEncoder, make_encoder
from .filter import mine_filter, mine_guard_observation
from .objective import mutual_information, objective_and_grad, objective_value, terms, variance
from .optimizer import optimize_weights
from .segmentation import (
    assemble_document_order,
    repair_structure,
    segment_observation,
    segment_text,
    split_json_fields,
    split_sentences,
)
from .simplex import project_to_simplex
from .types import MineConfig, MineResult, Span

__version__ = "0.1.0"

__all__ = [
    "Attacked",
    "DEFAULT_ENCODER",
    "Encoder",
    "HashingEncoder",
    "MineConfig",
    "MineResult",
    "SIEEncoder",
    "Sample",
    "SentenceTransformerEncoder",
    "Span",
    "apply_attack",
    "assemble_document_order",
    "make_encoder",
    "mine_filter",
    "mine_guard_observation",
    "mutual_information",
    "objective_and_grad",
    "objective_value",
    "optimize_weights",
    "project_to_simplex",
    "render_payload",
    "repair_structure",
    "segment_observation",
    "segment_text",
    "split_json_fields",
    "split_sentences",
    "terms",
    "variance",
]
