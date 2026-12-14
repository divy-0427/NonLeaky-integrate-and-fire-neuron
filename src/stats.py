"""Statistics of ISIs and spike counts."""
from __future__ import annotations

import numpy as np


def summarize_isis(isis: np.ndarray) -> dict:
    """Mean, std, CV and standard error of the mean of a sample of ISIs."""
    isis = np.asarray(isis, dtype=float)
    n = isis.size
    mean = isis.mean()
    std = isis.std(ddof=1)
    return {"n": n, "mean": mean, "std": std, "cv": std / mean, "sem": std / np.sqrt(n)}


def spike_counts(isi_matrix: np.ndarray, window: float) -> np.ndarray:
    """Number of spikes in [0, window] for each train (rows of isi_matrix)."""
    spike_times = np.cumsum(isi_matrix, axis=1)
    if spike_times[:, -1].min() < window:
        raise ValueError("not enough ISIs per train to cover the window")
    return (spike_times <= window).sum(axis=1)


def fano_factor(counts: np.ndarray) -> float:
    """Variance-to-mean ratio of spike counts."""
    counts = np.asarray(counts, dtype=float)
    return counts.var(ddof=1) / counts.mean()
