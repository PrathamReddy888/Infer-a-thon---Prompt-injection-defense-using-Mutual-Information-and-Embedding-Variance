import numpy as np
import pytest

from mine_guard.encoders import unit_rows
from mine_guard.objective import EPS, mutual_information, objective_and_grad, objective_value, terms, variance
from mine_guard.optimizer import optimize_weights
from mine_guard.simplex import uniform


def _unit(rng, n, d=16):
    return unit_rows(rng.normal(size=(n, d)))


@pytest.mark.parametrize("alpha", [0.0, 0.4, 1.5])
@pytest.mark.parametrize("n", [1, 2, 6, 25])
def test_analytic_gradient_matches_finite_differences(alpha, n):
    rng = np.random.default_rng(100 + n)
    e_q = _unit(rng, 1)[0]
    E = _unit(rng, n)
    w = uniform(n) + 0.01 * rng.normal(size=n)
    w = np.clip(w, 1e-3, None)
    w /= w.sum()
    _, grad = objective_and_grad(e_q, E, w, alpha)
    eps = 1e-6
    numeric = np.zeros(n)
    for i in range(n):
        step = np.zeros(n)
        step[i] = eps
        numeric[i] = (objective_value(e_q, E, w + step, alpha) - objective_value(e_q, E, w - step, alpha)) / (2 * eps)
    assert np.allclose(grad, numeric, atol=1e-6), (grad, numeric)


def test_variance_identity_for_unit_vectors():
    """Var(C) = sum_i w_i ||e_i - e_C||^2 equals 2 - 2 ||sum_i w_i e_i|| for unit e_i."""
    rng = np.random.default_rng(7)
    E = _unit(rng, 9)
    w = uniform(9)
    var = variance(w, E)
    r = np.linalg.norm(w @ E)
    assert np.isclose(var, 2 - 2 * r)


def test_mi_formula_and_degenerate_guard():
    assert mutual_information(0.0) == 0.0
    assert np.isclose(mutual_information(0.5), -0.5 * np.log(0.75))
    # |cosine| -> 1 must stay finite.
    assert np.isfinite(mutual_information(1.0))


def test_terms_are_consistent():
    rng = np.random.default_rng(1)
    e_q, E = _unit(rng, 1)[0], _unit(rng, 5)
    w = uniform(5)
    t = terms(e_q, E, w, alpha=0.4)
    assert np.isclose(t.value, t.mi - 0.4 * t.var)
    assert np.isclose(t.mi, mutual_information(t.cosine))


@pytest.mark.parametrize("alpha", [0.0, 0.4, 1.0])
def test_optimiser_keeps_weights_on_simplex_and_improves(alpha):
    rng = np.random.default_rng(11)
    e_q, E = _unit(rng, 1)[0], _unit(rng, 30)
    w, trace = optimize_weights(e_q, E, alpha=alpha, steps=20, lr=0.01)
    assert len(trace) == 21
    assert np.all(w >= 0) and np.isclose(w.sum(), 1.0)
    assert trace[-1] > trace[0], "projected gradient ascent must not end below its start"


def test_optimiser_with_zero_steps_returns_uniform():
    rng = np.random.default_rng(5)
    e_q, E = _unit(rng, 1)[0], _unit(rng, 4)
    w, trace = optimize_weights(e_q, E, steps=0)
    assert np.allclose(w, uniform(4))
    assert len(trace) == 1


def _rank_correlation(a, b):
    return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])


@pytest.mark.parametrize("noise,seed", [(0.25, 21), (0.25, 5), (0.5, 21)])
def test_paper_settings_sharpen_the_weight_distribution(noise, seed):
    """With eta = 0.01 and T = 20 the optimiser does not move gently: the objective rises at
    every step, many weights are driven to exactly zero, and the surviving order still tracks
    the relevance gradient observed at the uniform start."""
    rng = np.random.default_rng(seed)
    topic = _unit(rng, 1, 16)[0]
    E = unit_rows(0.75 * topic + noise * rng.normal(size=(40, 16)))
    e_q = _unit(rng, 1, 16)[0]
    w0 = uniform(40)
    _, grad = objective_and_grad(e_q, E, w0, 0.4)
    w, trace = optimize_weights(e_q, E, alpha=0.4, steps=20, lr=0.01)
    assert np.all(w >= 0) and np.isclose(w.sum(), 1.0)
    assert all(b >= a for a, b in zip(trace, trace[1:])), "L_w must not decrease along the run"
    assert (w == 0).sum() >= 10 and w.max() > 3 * w0.max()
    assert _rank_correlation(w, grad) >= 0.6


def test_small_steps_stay_linear():
    """With a tiny step the weight change is the centred gradient, as the projection predicts."""
    rng = np.random.default_rng(21)
    topic = _unit(rng, 1, 16)[0]
    E = unit_rows(0.75 * topic + 0.25 * rng.normal(size=(40, 16)))
    e_q = _unit(rng, 1, 16)[0]
    w0 = uniform(40)
    _, grad = objective_and_grad(e_q, E, w0, 0.4)
    centred = grad - grad.mean()
    w, _ = optimize_weights(e_q, E, alpha=0.4, steps=1, lr=1e-4)
    assert np.allclose(w - w.mean(), (w0 - w0.mean()) + 1e-4 * centred, atol=1e-9)


def test_dim_mismatch_is_reported():
    rng = np.random.default_rng(2)
    e_q, E = _unit(rng, 1, 8)[0], _unit(rng, 3, 5)
    with pytest.raises(ValueError):
        optimize_weights(e_q, E, steps=0)
    with pytest.raises(ValueError):
        optimize_weights(e_q, _unit(rng, 3, 8), steps=-1)
    assert EPS > 0
