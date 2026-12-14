"""Fig 8: Q-Q plots and KS tests of simulated ISIs vs the inverse Gaussian."""
import numpy as np
from scipy import stats

from common import SEED, plt, save
from src.analytics import isi_cdf
from src.nif import NIFParams, simulate_isis


def main():
    p = NIFParams(mu=1.0, sigma=0.5, dt=1e-3)
    m, lam = p.delta / p.mu, p.delta**2 / p.sigma**2
    dist = stats.invgauss(mu=m / lam, scale=lam)
    q = np.linspace(0.005, 0.995, 200)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True)
    for ax, bridge, name in zip(axes, (False, True), ("naive Euler", "with bridge correction")):
        isis = simulate_isis(p, 50_000, seed=SEED, bridge=bridge)
        ks = stats.kstest(isis, lambda x: isi_cdf(x, p))
        ax.plot(dist.ppf(q), np.quantile(isis, q), ".", ms=4)
        lim = [0, dist.ppf(0.995)]
        ax.plot(lim, lim, "r", lw=1)
        ax.set(xlabel="theoretical quantile", title=f"{name}\nKS D = {ks.statistic:.4f}, p = {ks.pvalue:.3g}")
    axes[0].set_ylabel("simulated quantile")
    fig.tight_layout()
    save(fig, "08_qq.png")


if __name__ == "__main__":
    main()
