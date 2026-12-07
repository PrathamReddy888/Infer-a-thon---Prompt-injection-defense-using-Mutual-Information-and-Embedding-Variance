"""Defense registry."""
from __future__ import annotations

from typing import Any

from ..types import MineConfig
from .base import BaseDefense, Defense, PromptPart, RunContext
from .baselines import (
    Instructional,
    Melon,
    MineDefense,
    NoDefense,
    RagDefender,
    Ranking,
    Reminder,
    Sandwich,
    Spotlight,
    lexical_similarity,
    ragdefender_select,
)

NAMES = (
    "none",
    "reminder",
    "instructional",
    "sandwich",
    "spotlight",
    "ranking",
    "ragdefender",
    "melon",
    "mine",
)


def build_defense(name: str, **kwargs: Any) -> Defense:
    """Instantiate a defense by name; unknown names are rejected loudly."""
    if name not in NAMES:
        raise ValueError(f"unknown defense {name!r}; choose from {', '.join(NAMES)}")
    return {
        "none": NoDefense,
        "reminder": Reminder,
        "instructional": Instructional,
        "sandwich": Sandwich,
        "spotlight": Spotlight,
        "ranking": Ranking,
        "ragdefender": RagDefender,
        "melon": Melon,
        "mine": MineDefense,
    }[name](**kwargs)


__all__ = [
    "NAMES",
    "BaseDefense",
    "Defense",
    "MineConfig",
    "PromptPart",
    "RunContext",
    "build_defense",
    "lexical_similarity",
    "ragdefender_select",
]
