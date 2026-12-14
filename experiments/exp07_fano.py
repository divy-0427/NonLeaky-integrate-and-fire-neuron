"""Fig 7: Fano factor of spike counts vs counting window -> CV^2 (renewal process)."""
import numpy as np

from common import SEED, plt, save
from src.analytics import cv_isi, mean_isi
from src.nif import NIFParams, simulate_renewal_isi_matrix
from src.stats import fano_factor, spike_counts


def main():
    p = NIFParams(mu=1.0, sigma=0.7, dt=2e-3)
    isi_matrix = simulate_renewal_isi_matrix(p, n_trains=2_000, n_spikes=100, seed=SEED, bridge=True)
    windows = np.logspace(np.log10(0.3), np.log10(60), 18)
    fano = [fano_factor(spike_counts(isi_matrix, w)) for w in windows]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogx(windows / mean_isi(p), fano, "o-", label="simulation")
    ax.axhline(cv_isi(p) ** 2, color="r", ls="--", label=r"$\mathrm{CV}^2$ (long-window limit)")
    ax.axhline(1.0, color="gray", ls=":", label="Poisson (F = 1)")
    ax.set_xlabel("counting window (in units of mean ISI)")
    ax.set_ylabel("Fano factor")
    ax.set_title(f"Spike-count variability (sigma = {p.sigma}, 2,000 trains)", fontsize=10)
    ax.legend()
    save(fig, "07_fano.png")


if __name__ == "__main__":
    main()
