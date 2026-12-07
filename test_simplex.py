import numpy as np
import pytest

from mine_guard.simplex import project_to_simplex, uniform


def _feasible(w):
    return np.all(w >= 0) and abs(w.sum() - 1) < 1e-9


@pytest.mark.parametrize("n", [1, 2, 3, 5, 40, 500])
def test_projection_is_feasible(n):
    rng = np.random.default_rng(n)
    for scale in (0.01, 1.0, 100.0):
        w = project_to_simplex(rng.normal(size=n) * scale)
        assert _feasible(w)
        assert w.shape == (n,)


def test_known_examples():
    assert np.allclose(project_to_simplex([0.5, 0.5]), [0.5, 0.5])
    assert np.allclose(project_to_simplex([1.0, 0.0]), [1.0, 0.0])
    assert np.allclose(project_to_simplex([0.2, 0.2, 0.2]), [1 / 3, 1 / 3, 1 / 3])
    # Already on the simplex: the projection is the identity.
    w = np.array([0.2, 0.3, 0.5])
    assert np.allclose(project_to_simplex(w), w)


def test_projection_is_idempotent():
    rng = np.random.default_rng(0)
    v = rng.normal(size=17) * 3
    w = project_to_simplex(v)
    assert np.allclose(project_to_simplex(w), w)


def test_projection_minimises_distance():
    """The projected point must be closer to v than any other point of a fine simplex grid."""
    v = np.array([0.9, -0.4, 0.35])
    w = project_to_simplex(v)
    best = np.inf
    for i in range(0, 21):
        for j in range(0, 21 - i):
            cand = np.array([i, j, 20 - i - j]) / 20
            best = min(best, np.sum((cand - v) ** 2))
    assert np.sum((w - v) ** 2) <= best + 1e-12


def test_kkt_threshold_property():
    """w_i = max(v_i - theta, 0) for one shared theta (Duchi et al., Theorem 1)."""
    rng = np.random.default_rng(3)
    v = rng.normal(size=12)
    w = project_to_simplex(v)
    active = w > 0
    theta = (v[active].sum() - 1) / active.sum()
    assert np.allclose(w[active], v[active] - theta)
    assert np.all(v[~active] <= theta + 1e-12)


def test_uniform_start():
    w = uniform(4)
    assert np.allclose(w, 0.25)
    with pytest.raises(ValueError):
        uniform(0)
    with pytest.raises(ValueError):
        project_to_simplex(np.array([np.nan, 0.5]))
