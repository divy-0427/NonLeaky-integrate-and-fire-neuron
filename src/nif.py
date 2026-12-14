"""Non-leaky integrate-and-fire (NIF) neuron driven by Brownian motion with drift.

Model:  dV = mu dt + sigma dW,  spike and reset to v_reset when V >= theta.
Each inter-spike interval (ISI) is a first-passage time of drift-diffusion
to a boundary at distance delta = theta - v_reset.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NIFParams:
    """Model and numerical parameters (all in consistent arbitrary units)."""

    mu: float                 # mean input drift
    sigma: float              # noise amplitude
    theta: float = 1.0        # firing threshold
    v_reset: float = 0.0      # reset potential
    dt: float = 1e-3          # Euler-Maruyama time step

    def __post_init__(self) -> None:
        if self.theta <= self.v_reset:
            raise ValueError("theta must be greater than v_reset")
        if self.sigma < 0:
            raise ValueError("sigma must be non-negative")
        if self.dt <= 0:
            raise ValueError("dt must be positive")

    @property
    def delta(self) -> float:
        """Distance from reset to threshold."""
        return self.theta - self.v_reset


def default_t_max(p: NIFParams, n_mean: float = 50.0) -> float:
    """Maximum simulated time per trial.

    For mu > 0 the ISI tail decays roughly like exp(-mu^2 T / (2 sigma^2)), so we
    take the larger of n_mean mean ISIs and ~45 sigma^2/mu^2 (about e^-22 tail).
    """
    if p.mu > 0:
        return max(n_mean * p.delta / p.mu, 45.0 * p.sigma**2 / p.mu**2)
    if p.sigma > 0:
        return n_mean * p.delta**2 / p.sigma**2
    raise ValueError("t_max must be given explicitly when mu <= 0 and sigma == 0")


def simulate_first_passage(
    p: NIFParams,
    n_trials: int,
    seed: int | None = None,
    t_max: float | None = None,
    bridge: bool = False,
) -> tuple[np.ndarray, int]:
    """Monte Carlo first-passage times of n_trials independent neurons.

    All trials are advanced together (vectorised); finished trials are removed
    from the active set.

    Parameters
    ----------
    bridge : bool
        If True, apply the Brownian-bridge correction: between two steps that
        both lie below threshold, the continuous path crossed with probability
        exp(-2 (theta - V_n)(theta - V_{n+1}) / (sigma^2 dt)).

    Returns
    -------
    times : ndarray
        First-passage times of the trials that crossed before t_max.
    n_unfinished : int
        Number of trials that had not crossed by t_max.
    """
    rng = np.random.default_rng(seed)
    if t_max is None:
        t_max = default_t_max(p)
    n_steps = int(math.ceil(t_max / p.dt))

    drift = p.mu * p.dt
    sd = p.sigma * math.sqrt(p.dt)
    use_bridge = bridge and p.sigma > 0

    v = np.full(n_trials, p.v_reset, dtype=float)
    idx = np.arange(n_trials)
    times = np.full(n_trials, np.nan)

    for step in range(1, n_steps + 1):
        if v.size == 0:
            break
        v_new = v + drift + sd * rng.standard_normal(v.size)
        crossed = v_new >= p.theta

        if use_bridge:
            below = ~crossed
            p_cross = np.zeros(v.size)
            p_cross[below] = np.exp(
                -2.0 * (p.theta - v[below]) * (p.theta - v_new[below])
                / (p.sigma**2 * p.dt)
            )
            crossed |= below & (rng.random(v.size) < p_cross)

        if crossed.any():
            times[idx[crossed]] = step * p.dt
            keep = ~crossed
            v_new = v_new[keep]
            idx = idx[keep]
        v = v_new

    finished = ~np.isnan(times)
    return times[finished], int(n_trials - finished.sum())


def simulate_isis(
    p: NIFParams,
    n_trials: int,
    seed: int | None = None,
    t_max: float | None = None,
    bridge: bool = False,
) -> np.ndarray:
    """Sampled ISIs (convenience wrapper that warns about unfinished trials)."""
    times, n_unfinished = simulate_first_passage(p, n_trials, seed, t_max, bridge)
    if n_unfinished:
        warnings.warn(
            f"{n_unfinished} of {n_trials} trials did not reach threshold before "
            "t_max and were dropped; statistics are biased toward short ISIs.",
            RuntimeWarning,
            stacklevel=2,
        )
    return times


def simulate_trace(
    p: NIFParams, t_max: float, seed: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One voltage trajectory with spikes and resets (for plotting).

    Returns (t, v, spike_times).
    """
    rng = np.random.default_rng(seed)
    n = int(math.ceil(t_max / p.dt))
    t = np.arange(n + 1) * p.dt
    v = np.empty(n + 1)
    v[0] = p.v_reset
    noise = p.sigma * math.sqrt(p.dt) * rng.standard_normal(n)
    drift = p.mu * p.dt
    spikes: list[float] = []
    cur = p.v_reset
    for i in range(n):
        cur += drift + noise[i]
        if cur >= p.theta:
            spikes.append((i + 1) * p.dt)
            cur = p.v_reset
        v[i + 1] = cur
    return t, v, np.array(spikes)


def simulate_renewal_isi_matrix(
    p: NIFParams,
    n_trains: int,
    n_spikes: int,
    seed: int | None = None,
    bridge: bool = False,
) -> np.ndarray:
    """(n_trains, n_spikes) matrix of ISIs; rows are independent spike trains.

    Because the NIF neuron restarts at v_reset after every spike, the ISIs are
    i.i.d. (a renewal process), so independent first-passage samples can be
    reshaped into trains.
    """
    times, n_unfinished = simulate_first_passage(p, n_trains * n_spikes, seed, None, bridge)
    if n_unfinished:
        raise RuntimeError(
            f"{n_unfinished} trials did not finish; increase t_max or change parameters"
        )
    return times.reshape(n_trains, n_spikes)
