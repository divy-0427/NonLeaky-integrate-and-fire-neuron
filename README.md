# Non-Leaky Integrate-and-Fire Neuron: Brownian Motion & Monte Carlo First-Passage Statistics

A from-scratch Python study of a **non-leaky integrate-and-fire (NLIF) neuron driven by noisy input**, modelled as Brownian motion with drift. Inter-spike intervals (ISIs) are estimated by **Monte Carlo simulation** and checked against the **exact analytic first-passage-time distribution** (inverse Gaussian).

> **Central question:** How does input noise turn a perfectly regular integrator into an irregular spiker, and can a Monte Carlo simulation reproduce the exact theory, including its numerical errors?

---

## Contents

1. [Motivation](#motivation)
2. [Model](#model)
3. [Analytic results](#analytic-results)
4. [Numerical methods](#numerical-methods)
5. [Experiments and figures](#experiments-and-figures)
6. [Results](#results)
7. [Validation and tests](#validation-and-tests)
8. [Repository structure](#repository-structure)
9. [Installation and usage](#installation-and-usage)
10. [Limitations](#limitations)
11. [Possible extensions](#possible-extensions)
12. [References](#references)

---

## Motivation

Cortical neurons fire irregularly: repeated identical stimuli give different spike trains. A simple way to capture this is to let the membrane potential **integrate a mean input plus noise**, and to fire when it hits a threshold. Mathematically, each ISI is then a **first-passage time** of a stochastic process.

The non-leaky case is the cleanest starting point because it has an **exact closed-form ISI distribution**. That makes it ideal for learning Monte Carlo methods: every simulated quantity can be compared with a known answer.

This project:

- implements the stochastic simulation with no neuroscience libraries,
- derives and tests the analytic ISI statistics,
- quantifies discretization bias and Monte Carlo sampling error,
- connects ISI variability to spike-count variability (CV and Fano factor).

---

## Model

The membrane potential $V(t)$ obeys a drift-diffusion stochastic differential equation:

$$
dV = \mu\,dt + \sigma\,dW_t
$$

| Symbol | Meaning |
|---|---|
| $\mu$ | mean input drift (potential units per unit time) |
| $\sigma$ | noise amplitude (potential units per $\sqrt{\text{time}}$) |
| $W_t$ | standard Wiener process (Brownian motion) |
| $\theta$ | firing threshold |
| $V_r$ | reset potential |
| $\Delta = \theta - V_r$ | distance from reset to threshold |

**Spiking rule:** when $V(t) \ge \theta$, a spike is emitted and $V$ is reset to $V_r$. There is **no leak term**, so the neuron integrates perfectly and has no memory loss between inputs.

Because the process restarts at $V_r$ after every spike, successive ISIs are **independent and identically distributed**, which makes the spike train a **renewal process**.

### Special cases

- **$\sigma = 0$:** deterministic ramp. Every ISI equals $\Delta / \mu$, so firing is perfectly regular.
- **$\mu = 0$, $\sigma > 0$:** pure diffusion. Crossings still happen, but the mean ISI is infinite (heavy-tailed distribution).
- **$\mu < 0$:** crossings are not guaranteed. The simulation must cap its run time.

---

## Analytic results

For $\mu > 0$, the ISI $T$ is the first-passage time of Brownian motion with drift to a boundary at distance $\Delta$. It follows an **inverse Gaussian** distribution:

$$
f(T) = \frac{\Delta}{\sqrt{2\pi\sigma^{2}T^{3}}}\,
\exp\!\left[-\frac{(\Delta - \mu T)^{2}}{2\sigma^{2}T}\right], \qquad T > 0
$$

Moments:

| Quantity | Expression |
|---|---|
| Mean ISI | $\langle T\rangle = \dfrac{\Delta}{\mu}$ |
| Variance of ISI | $\mathrm{Var}(T) = \dfrac{\Delta\,\sigma^{2}}{\mu^{3}}$ |
| Coefficient of variation | $\mathrm{CV} = \dfrac{\sigma}{\sqrt{\mu\Delta}}$ |
| Mean firing rate | $r = \dfrac{\mu}{\Delta}$ |
| Fano factor (long counting window) | $F \to \mathrm{CV}^{2} = \dfrac{\sigma^{2}}{\mu\Delta}$ |

The last row is a standard property of renewal processes: for long windows the Fano factor of the spike count approaches the squared CV of the ISIs.

> **Note:** derivations are in [`docs/derivations.md`](docs/derivations.md).

---

## Numerical methods

### 1. Euler-Maruyama discretization

With time step $\delta t$:

$$
V_{n+1} = V_n + \mu\,\delta t + \sigma\sqrt{\delta t}\;\xi_n, \qquad \xi_n \sim \mathcal{N}(0,1)
$$

### 2. Monte Carlo estimation

- Simulate $N$ independent neurons, each from $V_r$ until its first threshold crossing.
- The set of crossing times gives $N$ samples of the ISI.
- Estimate the mean, variance, CV, and histogram from these samples.
- Report uncertainty on the estimated mean as the standard error $s/\sqrt{N}$.

### 3. Vectorization

All $N$ trajectories advance together as NumPy arrays; finished trajectories are masked out. This is far faster than a Python loop over neurons.

### 4. Discretization bias and the bridge correction

A trajectory can cross the threshold *between* two time steps and come back below it, so a naive step-wise check **misses crossings** and makes ISIs slightly too long. This is a known weak-convergence issue of Euler schemes for first-passage problems.

**Brownian-bridge correction (optional extension).** Given $V_n < \theta$ and $V_{n+1} < \theta$, the probability that the underlying continuous path crossed $\theta$ within the step is

$$
p_{\text{cross}} = \exp\!\left[-\frac{2(\theta - V_n)(\theta - V_{n+1})}{\sigma^{2}\,\delta t}\right]
$$

A uniform random number is compared to $p_{\text{cross}}$ to decide whether to register a crossing.

### 5. Reproducibility

Random numbers come from `numpy.random.default_rng(seed)`. Every figure in this README is generated by a script with a fixed seed.

---

## Experiments and figures

Each experiment has a script in `experiments/` that saves its figure to `figures/`.

### 1. Sample Voltage Traces
![Sample voltage traces](figures/01_traces.png)
*Sample voltage traces with threshold and reset marked, for low and high noise.*

### 2. ISI Histogram vs. Analytic Density
![ISI histogram](figures/02_isi_hist.png)
*ISI histogram with the analytic inverse-Gaussian density overlaid.*

### 3. Drift Sweep ($\mu$)
![Drift sweep](figures/03_sweep_mu.png)
*Mean ISI, CV, and firing rate versus drift $\mu$: simulation versus theory.*

### 4. Noise Sweep ($\sigma$)
![Noise sweep](figures/04_sweep_sigma.png)
*Effect of noise $\sigma$ at fixed $\mu$: regular to irregular firing.*

### 5. Time-Step Convergence ($\delta t$)
![Time-step convergence](figures/05_dt_convergence.png)
*Time-step convergence: bias in mean ISI versus $\delta t$ (with and without bridge correction).*

### 6. Monte Carlo Error Scaling
![Monte Carlo error](figures/06_mc_error.png)
*Monte Carlo error versus number of trials $N$ (log-log, expected slope $-1/2$).*

### 7. Fano Factor
![Fano factor](figures/07_fano.png)
*Fano factor of spike counts versus window length, approaching $\text{CV}^2$.*

### 8. Goodness-of-Fit (Q-Q / KS Test)
![Q-Q plot](figures/08_qq.png)
*Q-Q plot or KS test of simulated ISIs against the inverse Gaussian.*
---

## Results

*Fill this section in after running the experiments. Use your own numbers and observations. Suggested structure:*

**Parameters used:** $\mu = $ [ ], $\sigma = $ [ ], $\theta = $ [ ], $V_r = $ [ ], $\delta t = $ [ ], $N = $ [ ].

1. **Agreement with theory.** State how closely simulated mean ISI, CV, and the histogram match the analytic values (give numbers and uncertainties).
2. **Noise effect.** Describe how CV changes with $\sigma$, and at what point firing looks Poisson-like.
3. **Discretization bias.** Report the size of the bias at your chosen $\delta t$ and how it shrinks as $\delta t$ decreases. State whether the bridge correction helped.
4. **Monte Carlo error.** Confirm or refute the $1/\sqrt{N}$ scaling.
5. **Spike-count variability.** Report where the Fano factor settles relative to $\mathrm{CV}^2$.
6. **Anything surprising.**

---

## Validation and tests

Run with `pytest`. Tests included:

- **Deterministic limit:** with $\sigma = 0$, every ISI equals $\Delta/\mu$ within one time step.
- **Mean ISI:** the simulated mean agrees with $\Delta/\mu$ within a few standard errors.
- **CV:** the simulated CV agrees with $\sigma/\sqrt{\mu\Delta}$.
- **Distribution:** a Kolmogorov-Smirnov test of simulated ISIs against the analytic inverse-Gaussian CDF does not reject at a sensible significance level.
- **Reproducibility:** the same seed gives identical output.
- **Non-crossing guard:** with $\mu \le 0$, the simulator respects the maximum run time and reports unfinished trajectories rather than hanging.

---

## Repository structure

```
nif-brownian-monte-carlo/
├── README.md
├── requirements.txt
├── LICENSE
├── src/
│   ├── nif.py            # simulation: parameters dataclass, first-passage sampler
│   ├── analytics.py      # inverse-Gaussian pdf/cdf and moment formulas
│   └── stats.py          # ISI statistics, CV, Fano factor, standard errors
├── experiments/          # one script per figure
├── notebooks/
│   └── walkthrough.ipynb # guided tour of the model and results
├── figures/
├── docs/
│   └── derivations.md
└── tests/
    └── test_nif.py
```

---

## Installation and usage

```bash
git clone https://github.com/divy-0427/nif-brownian-monte-carlo.git
cd nif-brownian-monte-carlo
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Minimal example:

```python
from src.nif import NIFParams, simulate_isis
from src.analytics import mean_isi, cv_isi

p = NIFParams(mu=1.0, sigma=0.5, theta=1.0, v_reset=0.0, dt=1e-3)
isis = simulate_isis(p, n_trials=50_000, seed=42)

print("simulated mean ISI:", isis.mean())
print("analytic  mean ISI:", mean_isi(p))
```

Regenerate all figures:

```bash
python experiments/run_all.py
```

Run the tests:

```bash
pytest -v
```

**Requirements:** Python 3.10+, NumPy, SciPy, Matplotlib, pytest (see `requirements.txt`).

---

## Limitations

- **No leak.** Real membranes lose charge, and the non-leaky model lets weak inputs eventually reach threshold. Real neurons with weak input may never fire.
- **No refractory period.** Spikes can follow each other arbitrarily quickly.
- **White (uncorrelated) noise.** Real synaptic input is temporally correlated.
- **Single neuron, constant drift.** No network effects and no time-varying stimulus.
- **Euler-Maruyama is only first-order accurate** for first-passage problems, and the bridge correction only partly addresses this.

---

## Possible extensions

- **Leaky model (Ornstein-Uhlenbeck):** add $-V/\tau$ to the drift. First-passage times no longer have a simple closed form, so this is where Monte Carlo becomes essential. Compare ISI statistics with the non-leaky case.
- **Refractory period** and its effect on CV and Fano factor.
- **Colored noise** (Ornstein-Uhlenbeck input current).
- **Time-varying drift** and the response of firing rate to a stimulus step.
- **Variance reduction** or importance sampling for rare long ISIs.
- Compare with an established simulator such as Brian2 once the from-scratch version is validated.

---

## References

- Gerstner, W., Kistler, W. M., Naud, R., & Paninski, L. (2014). *Neuronal Dynamics.* Cambridge University Press. (free online)
- Dayan, P., & Abbott, L. F. (2001). *Theoretical Neuroscience.* MIT Press.
- Rieke, F., Warland, D., de Ruyter van Steveninck, R., & Bialek, W. (1997). *Spikes: Exploring the Neural Code.* MIT Press.
- Kloeden, P. E., & Platen, E. (1992). *Numerical Solution of Stochastic Differential Equations.* Springer.
- Folks, J. L., & Chhikara, R. S. (1978). The inverse Gaussian distribution and its statistical application: a review. *Journal of the Royal Statistical Society B*, 40(3), 263-289.


---


## License

MIT (see `LICENSE`).

