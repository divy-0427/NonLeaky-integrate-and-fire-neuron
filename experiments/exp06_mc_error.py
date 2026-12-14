"""Fig 6: Monte Carlo sampling error vs number of trials N (expect slope -1/2)."""
import numpy as np

from common import SEED, plt, save
from src.analytics import var_isi
from src.nif import NIFParams, simulate_isis


def main():
    p = NIFParams(mu=1.0, sigma=0.5, dt=2e-3)
    pool = simulate_isis(p, 200_000, seed=SEED, bridge=True)
    ns = np.array([100, 300, 1_000, 3_000, 10_000, 20_000])
    spread = []
    for n in ns:
        k = pool.size // n
        chunk_means = pool[: k * n].reshape(k, n).mean(axis=1)
        spread.append(chunk_means.std(ddof=1))
    slope = np.polyfit(np.log(ns), np.log(spread), 1)[0]

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.loglog(ns, spread, "o", label="std of estimator (disjoint batches)")
    ax.loglog(ns, np.sqrt(var_isi(p)) / np.sqrt(ns), "r", label=r"theory $\mathrm{SD}(T)/\sqrt{N}$")
    ax.set_xlabel("number of trials N")
    ax.set_ylabel("std of mean-ISI estimate")
    ax.set_title(f"Monte Carlo error: fitted log-log slope = {slope:.2f} (expected -0.5)", fontsize=10)
    ax.legend()
    save(fig, "06_mc_error.png")


if __name__ == "__main__":
    main()
