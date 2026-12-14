"""Exact first-passage results for drift-diffusion to a single boundary.

For mu > 0 the ISI T is inverse Gaussian with mean m = delta/mu and shape
lambda = delta^2/sigma^2.
"""
from __future__ import annotations

import numpy as np
from scipy.special import log_ndtr

from .nif import NIFParams


def _check(p: NIFParams, need_sigma: bool = False) -> None:
    if p.mu <= 0:
        raise ValueError("analytic ISI results require mu > 0")
    if need_sigma and p.sigma <= 0:
        raise ValueError("this quantity requires sigma > 0")


def mean_isi(p: NIFParams) -> float:
    """<T> = delta / mu."""
    _check(p)
    return p.delta / p.mu


def var_isi(p: NIFParams) -> float:
    """Var(T) = delta sigma^2 / mu^3."""
    _check(p)
    return p.delta * p.sigma**2 / p.mu**3


def cv_isi(p: NIFParams) -> float:
    """CV = sigma / sqrt(mu delta)."""
    _check(p)
    return p.sigma / np.sqrt(p.mu * p.delta)


def firing_rate(p: NIFParams) -> float:
    """r = mu / delta."""
    _check(p)
    return p.mu / p.delta


def fano_long_window(p: NIFParams) -> float:
    """Long-window Fano factor of a renewal process: CV^2."""
    return cv_isi(p) ** 2


def isi_pdf(t, p: NIFParams) -> np.ndarray:
    """Inverse-Gaussian density f(T)."""
    _check(p, need_sigma=True)
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    pos = t > 0
    tp = t[pos]
    out[pos] = (
        p.delta / np.sqrt(2.0 * np.pi * p.sigma**2 * tp**3)
        * np.exp(-((p.delta - p.mu * tp) ** 2) / (2.0 * p.sigma**2 * tp))
    )
    return out


def isi_cdf(t, p: NIFParams) -> np.ndarray:
    """Inverse-Gaussian CDF.

    F(t) = Phi(sqrt(lam/t)(t/m - 1)) + exp(2 lam/m) Phi(-sqrt(lam/t)(t/m + 1)),
    evaluated in log space for numerical stability.
    """
    _check(p, need_sigma=True)
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    pos = t > 0
    tp = t[pos]
    m = p.delta / p.mu
    lam = p.delta**2 / p.sigma**2
    a = np.sqrt(lam / tp) * (tp / m - 1.0)
    b = -np.sqrt(lam / tp) * (tp / m + 1.0)
    out[pos] = np.exp(log_ndtr(a)) + np.exp(2.0 * lam / m + log_ndtr(b))
    return np.clip(out, 0.0, 1.0)
