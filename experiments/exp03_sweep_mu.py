"""Fig 3: mean ISI, CV and firing rate vs drift mu (simulation vs theory)."""
import numpy as np

from common import SEED, plt, save
from src.analytics import cv_isi, firing_rate, mean_isi
from src.nif import NIFParams, simulate_isis
from src.stats import summarize_isis


def main():
    sigma, n = 0.5, 5_000
    mus = np.linspace(0.4, 3.0, 9)
    means, sems, cvs = [], [], []
    for i, mu in enumerate(mus):
        p = NIFParams(mu=mu, sigma=sigma, dt=1e-3)
        s = summarize_isis(simulate_isis(p, n, seed=SEED + i, bridge=True))
        means.append(s["mean"]); sems.append(s["sem"]); cvs.append(s["cv"])
    means, sems, cvs = map(np.array, (means, sems, cvs))

    fine = np.linspace(mus[0], mus[-1], 200)
    th = [NIFParams(mu=m, sigma=sigma) for m in fine]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].errorbar(mus, means, 2 * sems, fmt="o", capsize=3, label="simulation (2 SE)")
    axes[0].plot(fine, [mean_isi(q) for q in th], "r", label="theory")
    axes[0].set(xlabel="drift mu", ylabel="mean ISI", title="Mean ISI = delta / mu")
    axes[1].plot(mus, cvs, "o", label="simulation")
    axes[1].plot(fine, [cv_isi(q) for q in th], "r", label="theory")
    axes[1].set(xlabel="drift mu", ylabel="CV", title="CV = sigma / sqrt(mu delta)")
    axes[2].plot(mus, 1 / means, "o", label="simulation")
    axes[2].plot(fine, [firing_rate(q) for q in th], "r", label="theory")
    axes[2].set(xlabel="drift mu", ylabel="rate", title="Rate = mu / delta")
    axes[0].legend()
    fig.suptitle(f"Sweep over drift (sigma = {sigma}, N = {n} per point)")
    fig.tight_layout()
    save(fig, "03_sweep_mu.png")


if __name__ == "__main__":
    main()
