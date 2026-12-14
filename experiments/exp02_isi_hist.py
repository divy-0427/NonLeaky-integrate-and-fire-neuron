"""Fig 2: simulated ISI histogram vs analytic inverse-Gaussian density."""
import numpy as np
from scipy import stats

from common import SEED, plt, save
from src.analytics import cv_isi, isi_cdf, isi_pdf, mean_isi
from src.nif import NIFParams, simulate_isis
from src.stats import summarize_isis


def main():
    p = NIFParams(mu=1.0, sigma=0.5, dt=1e-3)
    isis = simulate_isis(p, 50_000, seed=SEED, bridge=True)
    s = summarize_isis(isis)
    ks = stats.kstest(isis, lambda x: isi_cdf(x, p))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(isis, bins=80, density=True, alpha=0.6, label="Monte Carlo (N = 50,000)")
    t = np.linspace(0.01, isis.max(), 600)
    ax.plot(t, isi_pdf(t, p), "r", lw=2, label="inverse Gaussian (exact)")
    ax.set_xlabel("ISI")
    ax.set_ylabel("density")
    ax.set_title(
        f"mean {s['mean']:.4f} +/- {s['sem']:.4f} (theory {mean_isi(p):.4f});  "
        f"CV {s['cv']:.3f} (theory {cv_isi(p):.3f});  KS p = {ks.pvalue:.2f}",
        fontsize=9,
    )
    ax.legend()
    save(fig, "02_isi_hist.png")


if __name__ == "__main__":
    main()
