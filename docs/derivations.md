# Derivations (to be completed by you)

Write these out yourself; they are the part of the project that shows understanding.

## 1. First-passage density
Start from dV = mu dt + sigma dW with absorbing boundary at distance Delta.
- Write the Fokker-Planck equation for the density of V before absorption.
- Solve with the method of images (or via the Girsanov / Laplace-transform route).
- Show the first-passage density is the inverse Gaussian f(T) in the README.

## 2. Moments
- <T> = Delta / mu, Var(T) = Delta sigma^2 / mu^3 (e.g. from the Laplace transform
  E[exp(-sT)] = exp((Delta/sigma^2)(mu - sqrt(mu^2 + 2 sigma^2 s)))).
- CV = sigma / sqrt(mu Delta).

## 3. Renewal process and the Fano factor
- ISIs are i.i.d., so spike counts form a renewal process.
- Show that F(T) -> CV^2 as T -> infinity.

## 4. Discretisation bias
- Why Euler-Maruyama misses crossings between steps.
- Derive the Brownian-bridge crossing probability exp(-2 a b / (sigma^2 dt)).
- Barrier-shift argument: naive scheme behaves like a boundary moved outward by about 0.5826 sigma sqrt(dt).
