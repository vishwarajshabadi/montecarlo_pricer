# Monte Carlo Option Pricing & Greeks Engine

A Python Monte Carlo pricing tool I built to learn stochastic simulation concepts (GBM path generation, variance reduction, numerical Greeks, and convergence validation) alongside my backtester project.

## Why Monte Carlo

Formulas like Black-Scholes work well for standard European options because there is a closed-form equation for the price. For path-dependent options like arithmetic Asian options, which depend on the average stock price across monitoring dates, there is no simple closed-form formula.

To price them, you simulate many price paths under the risk-neutral measure and average the discounted payoffs. I built this project to practice simulating GBM paths without discretization bias, reducing variance with antithetic sampling, estimating numerical Greeks with standard errors, and checking the results against Black-Scholes.

## Architecture

The engine separates path generation from payoffs, pricing, and Greeks:

1. `GBMSimulator` generates batches of stock paths using exact log-returns (and exposes `iter_normals` / `paths_from_normals` so bumped volatility runs can reuse the same shocks).
2. `EuropeanOption` and `AsianOption` compute 1D payoff arrays from each simulated batch.
3. `MonteCarloPricer.price(...)` streams batches through `RunningStats` (Chan's parallel variance update) to estimate the discounted price, standard error, and 95% confidence interval without holding all paths in memory.
4. `GreeksEngine.delta_gamma(...)` scales each simulated batch by $(S_0 \pm \epsilon) / S_0$ to compute paired central-difference estimates and standard errors for Delta and Gamma.
5. `GreeksEngine.vega(...)` reuses the same normal draws across $\sigma \pm \Delta\sigma$ (Common Random Numbers) to compute paired central-difference Vega estimates and standard errors.

## Key Design Decisions

- **Log-space simulation:** Simulating log-returns keeps stock prices strictly positive and avoids Euler time-stepping error under GBM. For European options, even a single step ($M=1$) is exact in distribution; Asian options use all monitoring steps.
- **Antithetic sampling (even path counts enforced):** For every random shock $Z$, the simulator pairs it with $-Z$. Both `n_paths` and `batch_size` must be even when `antithetic=True` so every pair is properly matched and weighted. Standard errors are computed across the $N/2$ independent pair averages.

```python
half = current // 2
z_half = rng.standard_normal((self.n_steps, half))
z = np.concatenate([z_half, -z_half], axis=1)

drift = (self.r - 0.5 * vol**2) * self.dt
diffusion = vol * np.sqrt(self.dt) * z
log_paths = np.vstack([np.zeros((1, n_paths)), np.cumsum(drift + diffusion, axis=0)])
paths = self.s0 * np.exp(log_paths)
```

- **Batched simulation with online variance:** Instead of allocating one giant `(n_steps + 1, n_paths)` array for large runs, paths are generated in chunks (`batch_size=50_000` by default) and combined incrementally with Chan's parallel mean/variance update.
- **Common Random Numbers (CRN) with uncertainty estimates:** Reusing scaled paths for Delta/Gamma and identical normal shocks for Vega substantially reduces finite-difference variance, though it does not eliminate statistical uncertainty or discretization bias. Every Greek therefore returns a `GreekEstimate(value, std_err, ci)` calculated over independent antithetic pairs.
- **Input validation:** Constructors and simulation methods check parameter ranges (`s0 > 0`, `sigma >= 0`, `t > 0`, integer `n_steps >= 1`, `strike > 0`, valid bump bounds `0 < bump < s0` and `0 < bump < sigma`, and finite values) and raise `ValueError` on invalid inputs.

## Mathematical Formulation & Conventions

| Concept / Metric | Formulation | Implementation Detail |
| :--- | :--- | :--- |
| **GBM Step** | $S_{t+\Delta t} = S_t \exp\left(\left(r - \frac{1}{2}\sigma^2\right)\Delta t + \sigma \sqrt{\Delta t} Z\right)$ | Vectorized log-returns via `np.cumsum(..., axis=0)` |
| **European Payoff** | $h(S_T) = \max(\phi(S_T - K), 0)$ | Terminal slice: `paths[-1]` |
| **Asian Payoff (Arithmetic)** | $h(\bar{S}) = \max\left(\phi\left(\frac{1}{M}\sum_{i=1}^M S_{t_i} - K\right), 0\right)$ | Monitoring mean: `paths[1:].mean(axis=0)` |
| **Antithetic Pair Payoff** | $\bar{V}_j = e^{-rT}\frac{h(S^{(j,+)}) + h(S^{(j,-)})}{2}$ | Paired before computing mean and variance ($j = 1, \dots, N/2$) |
| **Confidence Interval (95%)** | $\hat{V} \pm 1.96 \cdot \frac{\hat{\sigma}_{\text{pair}}}{\sqrt{N/2}}$ | Uses $N$ for standard MC, $N/2$ independent pairs for antithetic MC |
| **Delta ($\Delta$)** | $\frac{\bar{V}(S_0 + \epsilon) - \bar{V}(S_0 - \epsilon)}{2\epsilon}$ | Central difference per pair using rescaled paths |
| **Gamma ($\Gamma$)** | $\frac{\bar{V}(S_0 + \epsilon) - 2\bar{V}(S_0) + \bar{V}(S_0 - \epsilon)}{\epsilon^2}$ | Second-order central difference per pair using rescaled paths |
| **Vega ($\nu$)** | $\frac{\bar{V}(\sigma + \Delta\sigma) - \bar{V}(\sigma - \Delta\sigma)}{2\Delta\sigma}$ | Central difference per pair sharing normal draws (CRN) |

*(where $\phi = 1$ for Calls, $-1$ for Puts; $Z \sim \mathcal{N}(0, 1)$)*

## Project Structure

```text
montecarlo_pricer/
├── .github/workflows/
│   └── ci.yml           # Automated pytest runs on push/PR
├── engine/
│   ├── __init__.py
│   ├── simulator.py     # Validated, batched GBM path generator
│   ├── options.py       # European & Asian payoff dataclasses
│   ├── pricer.py        # RunningStats and batched Monte Carlo pricer
│   └── greeks.py        # Delta, Gamma, Vega with SE and 95% CI
├── tests/
│   └── test_pricer.py   # Validation, BS regimes, Asian parity, convergence tests
├── main.py              # Quick pricing + Greeks example
├── benchmark.py         # Standard vs Antithetic benchmark & Greeks bump study
├── pyproject.toml       # Package + dependencies
└── README.md
```

## Quickstart

**Requirements:** Python 3.10+

```bash
pip install -e ".[dev]"
python main.py
python benchmark.py
pytest -v
```

## Sample Output

```text
$ python main.py
Pricing Parameters: S0=100.0, K=105.0, r=0.03, vol=0.2, T=1.0y
  European Call : 7.1652  (SE: 0.0328)
  Asian Call    : 3.1753  (SE: 0.0167)
  Sensitivities : Delta=0.5028 (SE: 0.0010) | Gamma=0.01917 (SE: 0.00050) | Vega(1%)=0.4012 (SE: 0.0020)
```

The Asian call is around 55% cheaper than the European call ($3.1753$ vs $7.1652$) because averaging 252 daily prices smooths out extreme moves, which reduces both the option value and the simulation standard error.

## Numerical Validation & Benchmarks

All numbers below come directly from running `python benchmark.py` (`S0=100, K=105, r=0.03, sigma=0.20, T=1.0, seed=42`).

### Standard vs. Antithetic Monte Carlo (European Call, `n_steps=252`)

Analytical Black-Scholes reference price: **7.1281**

| Method | Paths | Price | SE | 95% CI | Error vs. BS | Time (s) |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: |
| Standard | 10,000 | 7.2594 | 0.1263 | [7.0118, 7.5070] | +0.1313 | 0.071 |
| Antithetic | 10,000 | 7.3030 | 0.1043 | [7.0985, 7.5074] | +0.1749 | 0.065 |
| Standard | 50,000 | 7.1570 | 0.0564 | [7.0465, 7.2676] | +0.0290 | 0.348 |
| Antithetic | 50,000 | 7.2268 | 0.0464 | [7.1358, 7.3179] | +0.0988 | 0.296 |
| Standard | 200,000 | 7.1567 | 0.0282 | [7.1015, 7.2119] | +0.0287 | 1.429 |
| Antithetic | 200,000 | 7.1415 | 0.0231 | [7.0962, 7.1868] | +0.0134 | 1.250 |

At every path count, antithetic sampling lowers the standard error by ~18% (about a $1.5\times$ variance reduction) while also running slightly faster since only half as many normal draws are generated. Standard errors shrink at the expected $O(1/\sqrt{N})$ rate.

### Greeks Convergence vs. Path Count (`bump_s=1.0`, `bump_vol=0.01`)

Analytical Black-Scholes references: **Delta = 0.5024**, **Gamma = 0.01995**, **Vega = 39.893**

| Paths | Delta (SE, Error) | Gamma (SE, Error) | Vega (SE, Error) |
| ---: | :--- | :--- | :--- |
| 10,000 | 0.5024 (0.0031, -0.0000) | 0.01913 (0.00109, -0.00082) | 39.703 (0.630, -0.190) |
| 50,000 | 0.5018 (0.0014, -0.0006) | 0.02065 (0.00051, +0.00071) | 39.944 (0.281, +0.050) |
| 200,000 | 0.5021 (0.0007, -0.0003) | 0.01989 (0.00025, -0.00006) | 40.075 (0.141, +0.181) |
| 500,000 | 0.5024 (0.0004, -0.0000) | 0.02007 (0.00016, +0.00012) | 39.937 (0.089, +0.043) |

### Spot Bump Sensitivity Study (`n_paths=200,000`)

| Spot Bump ($\epsilon$) | Delta | Delta SE | Delta Err | Gamma | Gamma SE | Gamma Err |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 0.5022 | 0.0007 | -0.0002 | 0.01964 | 0.00117 | -0.00031 |
| 0.10 | 0.5022 | 0.0007 | -0.0002 | 0.01922 | 0.00081 | -0.00073 |
| 0.50 | 0.5022 | 0.0007 | -0.0002 | 0.01991 | 0.00036 | -0.00003 |
| 1.00 | 0.5021 | 0.0007 | -0.0003 | 0.01989 | 0.00025 | -0.00006 |
| 2.00 | 0.5018 | 0.0007 | -0.0006 | 0.01993 | 0.00017 | -0.00002 |
| 5.00 | 0.5013 | 0.0006 | -0.0011 | 0.01989 | 0.00010 | -0.00006 |
| 10.00 | 0.4993 | 0.0005 | -0.0031 | 0.01964 | 0.00007 | -0.00031 |
| 15.00 | 0.4961 | 0.0004 | -0.0063 | 0.01915 | 0.00006 | -0.00080 |

This shows the bias-variance tradeoff for Gamma on a piecewise-linear payoff: very small bumps (`0.05–0.10`) inflate Gamma standard error because few paths cross the strike kink, while large bumps (`10.0–15.0`) introduce clear finite-difference bias well outside the confidence interval. Around $0.5\%$ to $2\%$ of $S_0$ (`0.50–2.00` here) gives stable estimates with low SE and negligible bias. For Vega, bumps from `0.001` to `0.02` all give virtually identical estimates (`40.075 ± 0.141`), with noticeable bias only appearing at larger bumps like `0.05`.

## Testing & Limitations

The test suite (`pytest -v`, 77 tests) runs automatically via GitHub Actions and covers:

- Input validation (`ValueError` for invalid `s0`, `sigma`, `t`, `n_steps`, `n_paths`, `batch_size`, `strike`, `bump`, and odd path counts with antithetic sampling).
- European Call and Put pricing across deep ITM, ATM, and deep OTM strikes, different volatilities, maturities, and multiple independent seeds.
- Put-call parity for both European and discrete arithmetic Asian options, plus the `Asian Call < European Call` bound.
- Delta, Gamma, and Vega accuracy against analytical Black-Scholes across strikes, volatilities, maturities, and seeds.
- $O(1/\sqrt{N})$ standard-error decay, Gamma bump tradeoff checks, and `RunningStats` equivalence to NumPy.

**Current limitations:**

- Assumes standard Black-Scholes GBM dynamics (constant interest rate, constant volatility, no dividends or jumps).
- Greeks use central finite differences rather than likelihood-ratio or pathwise adjoint estimators, so choosing a reasonable bump size relative to $S_0$ still matters for Gamma.
- Only European and discrete-monitoring arithmetic Asian payoffs are implemented.
