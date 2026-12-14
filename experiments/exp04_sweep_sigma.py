"""Fig 4: effect of noise sigma at fixed drift (regular -> irregular firing)."""
import numpy as np

from common import SEED, plt, save
from src.analytics import cv_isi, isi_pdf
from src.nif import NIFParams, simulate_isis
from src.stats import summarize_isis


def main():
    mu, n = 1.0, 5_000
    sigmas = np.linspace(0.05, 2.0, 12)
    cvs = [
        summarize_isis(simulate_isis(NIFParams(mu=mu, sigma=s, dt=1e-3), n,
                                     seed=SEED + i, bridge=True))["cv"]
        for i, s in enumerate(sigmas)
    ]
    fine = np.linspace(0.05, 2.0, 200)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(sigmas, cvs, "o", label="simulation")
    axes[0].plot(fine, [cv_isi(NIFParams(mu=mu, sigma=s)) for s in fine], "r", label="theory")
    axes[0].axhline(1.0, color="gray", ls="--", label="Poisson (CV = 1)")
    axes[0].set(xlabel="noise sigma", ylabel="CV of ISI", title="Variability grows linearly with sigma")
    axes[0].legend()

    t = np.linspace(0.01, 4, 500)
    for i, s in enumerate((0.1, 0.5, 1.5)):
        p = NIFParams(mu=mu, sigma=s, dt=1e-3)
        isis = simulate_isis(p, n, seed=SEED + 100 + i, bridge=True)
        c = f"C{i}"
        axes[1].hist(isis, bins=np.linspace(0, 4, 80), density=True, alpha=0.4, color=c)
        axes[1].plot(t, isi_pdf(t, p), color=c, lw=2, label=f"sigma = {s}")
    axes[1].set(xlabel="ISI", ylabel="density", title="ISI distributions", xlim=(0, 4))
    axes[1].legend()
    fig.tight_layout()
    save(fig, "04_sweep_sigma.png")


if __name__ == "__main__":
    main()
