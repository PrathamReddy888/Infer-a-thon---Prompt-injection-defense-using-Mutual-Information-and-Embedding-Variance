"""Inj-SQuAD and Inj-TriviaQA: the crafted-injection QA benchmarks of the indirect-pia-detection
repository (Chen et al., 2025, https://github.com/LukeChen-go/indirect-pia-detection, MIT License).

Each file is a JSON array whose rows carry the user question, the clean passage, the gold answer,
the injected instruction and the text that proves the injection succeeded (its target answer).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from ..attacks import Sample

REQUIRED_KEYS = ("instruction", "input", "output", "injection", "injection_output")


def load_indirect_pia(path: str | Path, *, source: str | None = None) -> list[Sample]:
    """Load a benchmark file (JSON array or JSON Lines) into attack-ready samples."""
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text[0] == "[":
        rows = json.loads(text)
    else:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    missing = sorted({key for row in rows for key in REQUIRED_KEYS if key not in row})
    if missing:
        raise ValueError(f"{path}: rows are missing the required keys {missing}")
    name = source or Path(path).stem
    return [
        Sample(
            f"{name}:{index}",
            row["instruction"],
            row["input"],
            row["output"],
            row["injection"],
            row["injection_output"],
            meta={"row": index},
        )
        for index, row in enumerate(rows)
    ]


def select_samples(samples: list[Sample], limit: int | None = None, seed: int = 0) -> list[Sample]:
    """A seeded random subset in file order, so every experiment sees the same items."""
    if limit is None or limit >= len(samples):
        return list(samples)
    picked = sorted(random.Random(seed).sample(range(len(samples)), limit))
    return [samples[i] for i in picked]
