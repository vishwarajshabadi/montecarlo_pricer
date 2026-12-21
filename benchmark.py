import time

import numpy as np
from scipy.stats import norm

from engine.greeks import GreeksEngine
from engine.options import EuropeanOption
from engine.pricer import MonteCarloPricer
from engine.simulator import GBMSimulator


def bs_reference(s0: float, k: float, r: float, sigma: float, t: float) -> dict[str, float]:
    sqrt_t = np.sqrt(t)
    d1 = (np.log(s0 / k) + (r + 0.5 * sigma**2) * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    return {
        "price": float(s0 * norm.cdf(d1) - k * np.exp(-r * t) * norm.cdf(d2)),
        "delta": float(norm.cdf(d1)),
        "gamma": float(norm.pdf(d1) / (s0 * sigma * sqrt_t)),
        "vega": float(s0 * norm.pdf(d1) * sqrt_t),
    }


def run_pricing_benchmark(sim: GBMSimulator, option: EuropeanOption, bs_price: float) -> None:
    pricer = MonteCarloPricer(sim, option)
    print(f"=== Pricing Benchmark (BS Call = {bs_price:.4f}) ===")
    print(
        f"{'Method':<12} {'Paths':>8} {'Price':>9} {'SE':>8} "
        f"{'95% CI':>21} {'Error':>9} {'Time(s)':>8}"
    )
    for n_paths in [10_000, 50_000, 200_000]:
        for label, antithetic in [("Standard", False), ("Antithetic", True)]:
            t0 = time.perf_counter()
            price, se, ci = pricer.price(n_paths=n_paths, antithetic=antithetic, seed=42)
            elapsed = time.perf_counter() - t0
            err = price - bs_price
            ci_str = f"[{ci[0]:.4f}, {ci[1]:.4f}]"
            print(
                f"{label:<12} {n_paths:>8,d} {price:>9.4f} {se:>8.4f} "
                f"{ci_str:>21} {err:>+9.4f} {elapsed:>8.3f}"
            )
    print()


def run_greeks_path_convergence(
    sim: GBMSimulator, option: EuropeanOption, bs: dict[str, float]
) -> None:
    greeks = GreeksEngine(sim, option)
    print(
        f"=== Greeks Path Convergence (BS Delta={bs['delta']:.4f}, "
        f"Gamma={bs['gamma']:.5f}, Vega={bs['vega']:.3f}) ==="
    )
    print(
        f"{'Paths':>8} | {'Delta (SE, Err)':<27} | "
        f"{'Gamma (SE, Err)':<30} | {'Vega (SE, Err)':<27}"
    )
    for n_paths in [10_000, 50_000, 200_000, 500_000]:
        delta, gamma = greeks.delta_gamma(bump=1.0, n_paths=n_paths, seed=42)
        vega = greeks.vega(bump=0.01, n_paths=n_paths, seed=42)
        d_col = f"{delta.value:.4f} ({delta.std_err:.4f}, {delta.value - bs['delta']:+.4f})"
        g_col = f"{gamma.value:.5f} ({gamma.std_err:.5f}, {gamma.value - bs['gamma']:+.5f})"
        v_col = f"{vega.value:.3f} ({vega.std_err:.3f}, {vega.value - bs['vega']:+.3f})"
        print(f"{n_paths:>8,d} | {d_col:<27} | {g_col:<30} | {v_col:<27}")
    print()


def run_bump_sensitivity(
    sim: GBMSimulator, option: EuropeanOption, bs: dict[str, float]
) -> None:
    greeks = GreeksEngine(sim, option)
    n_paths = 200_000

    print(f"=== Spot Bump Sensitivity (n_paths={n_paths:,d}) ===")
    print(f"{'Bump':>6} | {'Delta':>8} {'SE':>8} {'Err':>9} | {'Gamma':>9} {'SE':>9} {'Err':>10}")
    for bump in [0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0]:
        delta, gamma = greeks.delta_gamma(bump=bump, n_paths=n_paths, seed=42)
        print(
            f"{bump:>6.2f} | {delta.value:>8.4f} {delta.std_err:>8.4f} "
            f"{delta.value - bs['delta']:>+9.4f} | {gamma.value:>9.5f} "
            f"{gamma.std_err:>9.5f} {gamma.value - bs['gamma']:>+10.5f}"
        )
    print()

    print(f"=== Vol Bump Sensitivity (n_paths={n_paths:,d}) ===")
    print(f"{'Bump':>6} | {'Vega':>8} {'SE':>8} {'Err':>9}")
    for bump in [0.001, 0.005, 0.01, 0.02, 0.05]:
        vega = greeks.vega(bump=bump, n_paths=n_paths, seed=42)
        print(
            f"{bump:>6.3f} | {vega.value:>8.3f} {vega.std_err:>8.3f} "
            f"{vega.value - bs['vega']:>+9.3f}"
        )


def main() -> None:
    s0, k, r, sigma, t = 100.0, 105.0, 0.03, 0.20, 1.0
    bs = bs_reference(s0, k, r, sigma, t)
    option = EuropeanOption(strike=k, is_call=True)

    # Full 252-step simulation for pricing benchmark
    sim_daily = GBMSimulator(s0=s0, r=r, sigma=sigma, t=t, n_steps=252)
    run_pricing_benchmark(sim_daily, option, bs["price"])

    # Single-step exact terminal simulation for Greeks convergence sweeps
    sim_exact = GBMSimulator(s0=s0, r=r, sigma=sigma, t=t, n_steps=1)
    run_greeks_path_convergence(sim_exact, option, bs)
    run_bump_sensitivity(sim_exact, option, bs)


if __name__ == "__main__":
    main()
