"""Euclidean projection onto the probability simplex (Duchi et al., 2008, Algorithm 1)."""
from __future__ import annotations

import numpy as np


def project_to_simplex(v: np.ndarray) -> np.ndarray:
    """Return argmin_w ||w - v||_2 over w >= 0, sum(w) = 1, in O(n log n)."""
    v = np.asarray(v, dtype=np.float64)
    n = v.size
    if n == 0:
        return v.copy()
    if not np.all(np.isfinite(v)):
        raise ValueError("projection input contains NaN or inf")
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    # rho = max{ j : u_j - (1/j) * (sum_{r<=j} u_r - 1) > 0 }; j = 1 always qualifies.
    candidates = u - (css - 1.0) / np.arange(1, n + 1)
    rho = int(np.nonzero(candidates > 0)[0][-1])
    theta = (css[rho] - 1.0) / (rho + 1)
    return np.maximum(v - theta, 0.0)


def uniform(n: int) -> np.ndarray:
    """The paper's initialisation w^(0) = 1/n."""
    if n < 1:
        raise ValueError("need at least one span")
    return np.full(n, 1.0 / n, dtype=np.float64)
