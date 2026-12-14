"""Fig 1: sample voltage traces at low and high noise."""
from common import SEED, plt, save
from src.nif import NIFParams, simulate_trace


def main():
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 5))
    for ax, sigma in zip(axes, (0.1, 0.8)):
        p = NIFParams(mu=1.0, sigma=sigma, dt=1e-3)
        t, v, spikes = simulate_trace(p, 8.0, seed=SEED)
        ax.plot(t, v, lw=0.8)
        ax.axhline(p.theta, color="r", ls="--", lw=1, label="threshold")
        ax.axhline(p.v_reset, color="gray", ls=":", lw=1, label="reset")
        ax.vlines(spikes, p.theta, p.theta + 0.15, color="k", lw=1)
        ax.set_ylabel("V")
        ax.set_title(f"sigma = {sigma}  ({len(spikes)} spikes)", loc="left")
    axes[0].legend(loc="lower right")
    axes[1].set_xlabel("time")
    fig.suptitle("Non-leaky integrate-and-fire: drift mu = 1, threshold = 1")
    save(fig, "01_traces.png")


if __name__ == "__main__":
    main()
