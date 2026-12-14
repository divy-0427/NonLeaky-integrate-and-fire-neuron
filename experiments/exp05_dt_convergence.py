"""Fig 5: discretisation bias of the mean ISI vs time step dt (naive vs bridge)."""
import numpy as np

from common import SEED, plt, save
from src.analytics import mean_isi
from src.nif import NIFParams, simulate_isis
from src.stats import summarize_isis

BETA = 0.5826  # Broadie-Glasserman-Kou barrier shift constant


def main():
    mu, sigma, n = 1.0, 1.0, 40_000
    dts = np.array([0.04, 0.02, 0.01, 0.005, 0.0025, 0.00125])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, bridge, marker in (("naive Euler", False, "o"), ("with bridge correction", True, "s")):
        rel, err = [], []
        for i, dt in enumerate(dts):
            p = NIFParams(mu=mu, sigma=sigma, dt=dt)
            s = summarize_isis(simulate_isis(p, n, seed=SEED + i, bridge=bridge))
            th = mean_isi(p)
            rel.append((s["mean"] - th) / th)
            err.append(2 * s["sem"] / th)
        ax.errorbar(dts, rel, err, fmt=marker + "-", capsize=3, label=label)
    p0 = NIFParams(mu=mu, sigma=sigma)
    ax.plot(dts, BETA * sigma * np.sqrt(dts) / p0.delta, "k--",
            label=r"$0.5826\,\sigma\sqrt{dt}/\Delta$ (barrier-shift estimate)")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("time step dt")
    ax.set_ylabel("relative bias of mean ISI")
    ax.set_title(f"Time-step convergence (mu = {mu}, sigma = {sigma}, N = {n}; bars = 2 SE)", fontsize=10)
    ax.legend(fontsize=8)
    save(fig, "05_dt_convergence.png")


if __name__ == "__main__":
    main()
