"""Projected gradient ascent over the simplex (paper Eq. 7)."""
from __future__ import annotations

import numpy as np

from .objective import objective_and_grad
from .simplex import project_to_simplex, uniform


def optimize_weights(
    e_q: np.ndarray,
    E: np.ndarray,
    *,
    alpha: float = 0.4,
    steps: int = 20,
    lr: float = 0.01,
    w0: np.ndarray | None = None,
) -> tuple[np.ndarray, list[float]]:
    """Run T steps of w <- Pi_Delta(w + eta * grad L_w) from the uniform start.

    Returns the converged weights w^(T) and L_w evaluated at w^(0), ..., w^(T).
    """
    n = E.shape[0]
    if e_q.shape[0] != E.shape[1]:
        raise ValueError("query and span embedding dimensions differ")
    if steps < 0:
        raise ValueError("steps must be >= 0")
    w = uniform(n) if w0 is None else project_to_simplex(np.asarray(w0, dtype=np.float64))
    value, grad = objective_and_grad(e_q, E, w, alpha)
    trace = [value]
    for _ in range(steps):
        w = project_to_simplex(w + lr * grad)
        value, grad = objective_and_grad(e_q, E, w, alpha)
        trace.append(value)
    return w, trace
