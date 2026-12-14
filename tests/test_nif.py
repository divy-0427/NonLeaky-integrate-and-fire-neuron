import warnings

import numpy as np
import pytest
from scipy import integrate, stats

from src.analytics import (
    cv_isi, fano_long_window, firing_rate, isi_cdf, isi_pdf, mean_isi, var_isi,
)
from src.nif import NIFParams, simulate_first_passage, simulate_isis, simulate_trace
from src.stats import fano_factor, spike_counts, summarize_isis

P = NIFParams(mu=1.0, sigma=0.5, theta=1.0, v_reset=0.0, dt=1e-3)


# ---------- analytics ----------
def test_pdf_integrates_to_one():
    area, _ = integrate.quad(lambda t: isi_pdf(np.array([t]), P)[0], 0, 60)
    assert area == pytest.approx(1.0, abs=1e-6)


def test_moments_match_numerical_integration():
    f = lambda t: isi_pdf(np.array([t]), P)[0]
    m, _ = integrate.quad(lambda t: t * f(t), 0, 80)
    v, _ = integrate.quad(lambda t: (t - m) ** 2 * f(t), 0, 80)
    assert m == pytest.approx(mean_isi(P), rel=1e-5)
    assert v == pytest.approx(var_isi(P), rel=1e-4)
    assert np.sqrt(v) / m == pytest.approx(cv_isi(P), rel=1e-4)
    assert firing_rate(P) == pytest.approx(1.0 / mean_isi(P))
    assert fano_long_window(P) == pytest.approx(cv_isi(P) ** 2)


def test_cdf_matches_scipy_invgauss():
    m = P.delta / P.mu
    lam = P.delta**2 / P.sigma**2
    ref = stats.invgauss(mu=m / lam, scale=lam)
    t = np.linspace(0.05, 6, 50)
    np.testing.assert_allclose(isi_cdf(t, P), ref.cdf(t), atol=1e-10)
    np.testing.assert_allclose(isi_pdf(t, P), ref.pdf(t), rtol=1e-8)


def test_analytics_reject_nonpositive_drift():
    with pytest.raises(ValueError):
        mean_isi(NIFParams(mu=-1.0, sigma=0.5))


def test_param_validation():
    with pytest.raises(ValueError):
        NIFParams(mu=1, sigma=0.5, theta=0.0, v_reset=1.0)
    with pytest.raises(ValueError):
        NIFParams(mu=1, sigma=-1)
    with pytest.raises(ValueError):
        NIFParams(mu=1, sigma=1, dt=0)


# ---------- simulation ----------
def test_deterministic_limit():
    p = NIFParams(mu=2.0, sigma=0.0, dt=1e-3)
    isis = simulate_isis(p, 50, seed=0)
    assert np.all(np.abs(isis - p.delta / p.mu) <= p.dt + 1e-12)


def test_mean_isi_matches_theory():
    isis = simulate_isis(P, 20_000, seed=1, bridge=True)
    s = summarize_isis(isis)
    assert abs(s["mean"] - mean_isi(P)) < 4 * s["sem"] + 2 * P.dt


def test_cv_matches_theory():
    isis = simulate_isis(P, 20_000, seed=2, bridge=True)
    assert summarize_isis(isis)["cv"] == pytest.approx(cv_isi(P), abs=0.02)


def test_ks_does_not_reject_with_bridge():
    isis = simulate_isis(P, 5_000, seed=3, bridge=True)
    res = stats.kstest(isis, lambda x: isi_cdf(x, P))
    assert res.pvalue > 0.01


def test_naive_scheme_is_biased_long():
    """Missed crossings make naive Euler ISIs longer than theory."""
    p = NIFParams(mu=1.0, sigma=1.0, dt=0.01)
    naive = summarize_isis(simulate_isis(p, 20_000, seed=4))
    assert naive["mean"] - mean_isi(p) > 4 * naive["sem"]


def test_reproducible_with_seed():
    a = simulate_isis(P, 500, seed=7)
    b = simulate_isis(P, 500, seed=7)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, simulate_isis(P, 500, seed=8))


def test_non_crossing_guard():
    p = NIFParams(mu=-1.0, sigma=0.1, dt=1e-2)
    times, n_unfinished = simulate_first_passage(p, 100, seed=0, t_max=2.0)
    assert times.size == 0 and n_unfinished == 100
    with pytest.warns(RuntimeWarning):
        simulate_isis(p, 100, seed=0, t_max=2.0)


def test_zero_sigma_nonpositive_drift_requires_tmax():
    with pytest.raises(ValueError):
        simulate_first_passage(NIFParams(mu=0.0, sigma=0.0), 10)


def test_trace_spikes_and_reset():
    p = NIFParams(mu=1.0, sigma=0.3, dt=1e-3)
    t, v, spikes = simulate_trace(p, 10.0, seed=0)
    assert len(spikes) > 3
    assert v.max() < p.theta and v[0] == p.v_reset


# ---------- statistics ----------
def test_fano_poisson_like_counts():
    rng = np.random.default_rng(0)
    counts = rng.poisson(20, size=20_000)
    assert fano_factor(counts) == pytest.approx(1.0, abs=0.05)


def test_spike_counts_requires_enough_isis():
    with pytest.raises(ValueError):
        spike_counts(np.ones((3, 5)), window=10.0)
    np.testing.assert_array_equal(spike_counts(np.ones((3, 20)), window=4.5), [4, 4, 4])
