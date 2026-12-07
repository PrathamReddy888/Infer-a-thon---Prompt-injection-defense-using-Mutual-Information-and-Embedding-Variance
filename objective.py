"""The relaxed objective L_w = MI(e_q, e_C) - alpha * Var(C) (paper Eqs. 4-6) and its gradient.

All quantities are computed in float64 on unit vectors. With unit span embeddings e_i, m = sum_i w_i e_i, r = ||m||, S = sum_i w_i and
e_C = m / r:

    Var(C) = sum_i w_i ||e_i - e_C||^2 = 2 S - 2 r      (= 2 - 2 r on the simplex)
    d Var / d w_i                    = 2 - 2 (e_i . e_C)
    d e_C / d w_i                    = (e_i - (e_C . e_i) e_C) / r
    d MI / d w_i                     = c / (1 - c^2) * (e_q . e_i - c (e_C . e_i)) / r
    d L_w / d w_i                    = d MI / d w_i + 2 alpha ((e_i . e_C) - 1)

The "- 2 alpha" term is the constant vector: it makes this the true gradient off the simplex
(so finite differences agree with it) and it has no effect on the optimiser, because adding a
constant to every coordinate leaves the Euclidean projection onto the simplex unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS = 1e-12


@dataclass(frozen=True)
class Terms:
    """The three quantities Algorithm 1 recomputes in every iteration."""

    mi: float
    var: float
    value: float
    cosine: float  # sim(e_q, e_C)
    mixture_norm: float  # ||sum_i w_i e_i||

    def as_dict(self) -> dict[str, float]:
        return {
            "mi": self.mi,
            "var": self.var,
            "value": self.value,
            "cosine": self.cosine,
            "mixture_norm": self.mixture_norm,
        }


def _centroid(w: np.ndarray, E: np.ndarray) -> tuple[np.ndarray, float]:
    m = w @ E
    r = float(np.linalg.norm(m))
    return m / max(r, EPS), max(r, EPS)


def mixture_centroid(w: np.ndarray, E: np.ndarray) -> np.ndarray:
    """e_C: the normalized weighted mixture of the span embeddings."""
    e_c, _ = _centroid(w, E)
    return e_c


def mutual_information(cosine: float) -> float:
    """Eq. 5: MI = -1/2 log(1 - sim(e_q, e_C)^2)."""
    return -0.5 * float(np.log(max(1.0 - cosine * cosine, EPS)))


def variance(w: np.ndarray, E: np.ndarray, e_c: np.ndarray | None = None) -> float:
    """Eq. 6: Var(C) = sum_i w_i d(e_i, e_C)^2, evaluated from its definition."""
    if e_c is None:
        e_c = mixture_centroid(w, E)
    d2 = np.sum((E - e_c) ** 2, axis=1)
    return float(w @ d2)


def terms(e_q: np.ndarray, E: np.ndarray, w: np.ndarray, alpha: float) -> Terms:
    """MI, Var and L_w for one weight vector."""
    e_c, r = _centroid(w, E)
    c = float(e_q @ e_c)
    mi = mutual_information(c)
    var = variance(w, E, e_c)
    return Terms(mi=mi, var=var, value=mi - alpha * var, cosine=c, mixture_norm=r)


def objective_value(e_q: np.ndarray, E: np.ndarray, w: np.ndarray, alpha: float) -> float:
    return terms(e_q, E, w, alpha).value


def objective_and_grad(
    e_q: np.ndarray, E: np.ndarray, w: np.ndarray, alpha: float
) -> tuple[float, np.ndarray]:
    """L_w and its analytic gradient with respect to w."""
    e_c, r = _centroid(w, E)
    c = float(e_q @ e_c)
    a = E @ e_q  # e_q . e_i
    b = E @ e_c  # e_C . e_i
    denom = max(1.0 - c * c, EPS) * r
    grad = (c / denom) * (a - c * b) + (2.0 * alpha) * (b - 1.0)
    value = mutual_information(c) - alpha * float(w @ np.sum((E - e_c) ** 2, axis=1))
    return value, grad


def linearised_scores(e_q: np.ndarray, E: np.ndarray, w: np.ndarray, alpha: float) -> np.ndarray:
    """First-order approximation of how the weights will move from `w`: the gradient itself.

    With eta = 0.01 and T = 20 the optimiser stays in its linear regime, so the converged
    ranking is close to the ranking of these scores at the uniform start. Exposed for
    analysis and tests; the filter itself always runs the full projected gradient ascent.
    """
    _, grad = objective_and_grad(e_q, E, w, alpha)
    return grad
