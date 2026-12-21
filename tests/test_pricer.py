import numpy as np
import pytest
from scipy.stats import norm

from engine.greeks import GreeksEngine
from engine.options import AsianOption, EuropeanOption
from engine.pricer import MonteCarloPricer, RunningStats
from engine.simulator import GBMSimulator


def black_scholes_price(
    s0: float, k: float, r: float, sigma: float, t: float, is_call: bool = True
) -> float:
    d1 = (np.log(s0 / k) + (r + 0.5 * sigma**2) * t) / (sigma * np.sqrt(t))
    d2 = d1 - sigma * np.sqrt(t)
    if is_call:
        return float(s0 * norm.cdf(d1) - k * np.exp(-r * t) * norm.cdf(d2))
    return float(k * np.exp(-r * t) * norm.cdf(-d2) - s0 * norm.cdf(-d1))


def test_european_call_matches_black_scholes():
    s0, k, r, sigma, t = 100.0, 100.0, 0.05, 0.2, 1.0
    analytical = black_scholes_price(s0, k, r, sigma, t, is_call=True)

    sim = GBMSimulator(s0=s0, r=r, sigma=sigma, t=t, n_steps=252)
    option = EuropeanOption(strike=k, is_call=True)
    price, std_err, _ = MonteCarloPricer(sim, option).price(
        n_paths=150_000, antithetic=True, seed=42
    )

    assert abs(price - analytical) < 2.58 * std_err


def test_put_call_parity_holds():
    s0, k, r, sigma, t = 100.0, 105.0, 0.03, 0.20, 1.0
    sim = GBMSimulator(s0=s0, r=r, sigma=sigma, t=t, n_steps=252)

    call = EuropeanOption(strike=k, is_call=True)
    put = EuropeanOption(strike=k, is_call=False)

    c_price, _, _ = MonteCarloPricer(sim, call).price(
        n_paths=100_000, antithetic=True, seed=42
    )
    p_price, _, _ = MonteCarloPricer(sim, put).price(
        n_paths=100_000, antithetic=True, seed=42
    )

    parity_lhs = c_price - p_price
    parity_rhs = s0 - k * np.exp(-r * t)

    assert abs(parity_lhs - parity_rhs) < 0.15


def test_antithetic_variance_reduction():
    sim = GBMSimulator(s0=100.0, r=0.05, sigma=0.2, t=1.0, n_steps=100)
    option = EuropeanOption(strike=100.0, is_call=True)

    _, se_standard, _ = MonteCarloPricer(sim, option).price(
        n_paths=50_000, antithetic=False, seed=42
    )
    _, se_antithetic, _ = MonteCarloPricer(sim, option).price(
        n_paths=50_000, antithetic=True, seed=42
    )

    assert se_antithetic < se_standard


def test_greeks_match_black_scholes():
    s0, k, r, sigma, t = 100.0, 105.0, 0.03, 0.20, 1.0
    d1 = (np.log(s0 / k) + (r + 0.5 * sigma**2) * t) / (sigma * np.sqrt(t))
    bs_delta = norm.cdf(d1)
    bs_gamma = norm.pdf(d1) / (s0 * sigma * np.sqrt(t))
    bs_vega = s0 * norm.pdf(d1) * np.sqrt(t)

    sim = GBMSimulator(s0=s0, r=r, sigma=sigma, t=t, n_steps=252)
    option = EuropeanOption(strike=k, is_call=True)

    delta, gamma = GreeksEngine(sim, option).delta_gamma(
        bump=0.5, n_paths=200_000, seed=42
    )
    vega = GreeksEngine(sim, option).vega(bump=0.01, n_paths=200_000, seed=42)

    assert delta.std_err > 0 and delta.ci[0] < delta.value < delta.ci[1]
    assert gamma.std_err > 0 and gamma.ci[0] < gamma.value < gamma.ci[1]
    assert vega.std_err > 0 and vega.ci[0] < vega.value < vega.ci[1]

    assert abs(delta.value - bs_delta) < 3.0 * delta.std_err + 1e-3
    assert abs(gamma.value - bs_gamma) < 3.0 * gamma.std_err + 1e-3
    assert abs(vega.value - bs_vega) < 3.0 * vega.std_err + 0.1


@pytest.mark.parametrize("n_paths", [1, 3, 101])
def test_antithetic_rejects_odd_paths(n_paths):
    sim = GBMSimulator(s0=100.0, r=0.05, sigma=0.2, t=1.0, n_steps=10)
    option = EuropeanOption(strike=100.0, is_call=True)

    with pytest.raises(ValueError, match="even"):
        sim.simulate(n_paths=n_paths, antithetic=True, seed=42)
    with pytest.raises(ValueError, match="even"):
        MonteCarloPricer(sim, option).price(n_paths=n_paths, antithetic=True, seed=42)
    with pytest.raises(ValueError, match="even"):
        GreeksEngine(sim, option).delta_gamma(n_paths=n_paths, seed=42)
    with pytest.raises(ValueError, match="even"):
        GreeksEngine(sim, option).vega(n_paths=n_paths, seed=42)


def test_standard_mc_allows_odd_paths():
    sim = GBMSimulator(s0=100.0, r=0.05, sigma=0.2, t=1.0, n_steps=10)
    option = EuropeanOption(strike=100.0, is_call=True)

    paths = sim.simulate(n_paths=5, antithetic=False, seed=42)
    assert paths.shape == (11, 5)

    price, se, ci = MonteCarloPricer(sim, option).price(
        n_paths=1, antithetic=False, seed=42
    )
    assert np.isfinite(price) and se == 0.0 and ci == (price, price)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"s0": 0.0, "r": 0.05, "sigma": 0.2, "t": 1.0, "n_steps": 10},
        {"s0": -100.0, "r": 0.05, "sigma": 0.2, "t": 1.0, "n_steps": 10},
        {"s0": float("nan"), "r": 0.05, "sigma": 0.2, "t": 1.0, "n_steps": 10},
        {"s0": 100.0, "r": float("inf"), "sigma": 0.2, "t": 1.0, "n_steps": 10},
        {"s0": 100.0, "r": 0.05, "sigma": -0.1, "t": 1.0, "n_steps": 10},
        {"s0": 100.0, "r": 0.05, "sigma": 0.2, "t": 0.0, "n_steps": 10},
        {"s0": 100.0, "r": 0.05, "sigma": 0.2, "t": -1.0, "n_steps": 10},
        {"s0": 100.0, "r": 0.05, "sigma": 0.2, "t": 1.0, "n_steps": 0},
        {"s0": 100.0, "r": 0.05, "sigma": 0.2, "t": 1.0, "n_steps": -5},
        {"s0": 100.0, "r": 0.05, "sigma": 0.2, "t": 1.0, "n_steps": 10.5},
        {"s0": 100.0, "r": 0.05, "sigma": 0.2, "t": 1.0, "n_steps": True},
    ],
)
def test_invalid_simulator_parameters(kwargs):
    with pytest.raises(ValueError):
        GBMSimulator(**kwargs)


@pytest.mark.parametrize("n_paths", [0, -10, 10.5, True])
def test_invalid_n_paths(n_paths):
    sim = GBMSimulator(s0=100.0, r=0.05, sigma=0.2, t=1.0, n_steps=10)
    with pytest.raises(ValueError):
        sim.simulate(n_paths=n_paths, antithetic=False)


@pytest.mark.parametrize("strike", [0.0, -10.0, float("nan"), float("inf")])
def test_invalid_option_strike(strike):
    with pytest.raises(ValueError):
        EuropeanOption(strike=strike)
    with pytest.raises(ValueError):
        AsianOption(strike=strike)


def test_invalid_greeks_bumps():
    sim = GBMSimulator(s0=100.0, r=0.05, sigma=0.2, t=1.0, n_steps=10)
    greeks = GreeksEngine(sim, EuropeanOption(strike=100.0))

    for bad_bump in [0.0, -0.5, 100.0, 150.0, float("nan")]:
        with pytest.raises(ValueError):
            greeks.delta_gamma(bump=bad_bump, n_paths=100)

    for bad_bump in [0.0, -0.01, 0.2, 0.5, float("nan")]:
        with pytest.raises(ValueError):
            greeks.vega(bump=bad_bump, n_paths=100)


def test_running_stats_matches_numpy():
    rng = np.random.default_rng(7)
    data = rng.normal(loc=3.5, scale=2.2, size=10_000)

    stats = RunningStats()
    for chunk in np.array_split(data, [1, 17, 500, 3211]):
        stats.update(chunk)

    mean, se, ci = stats.summary()
    expected_mean = float(np.mean(data))
    expected_se = float(np.std(data, ddof=1) / np.sqrt(len(data)))

    assert abs(mean - expected_mean) < 1e-12
    assert abs(se - expected_se) < 1e-12
    assert abs(ci[0] - (expected_mean - 1.96 * expected_se)) < 1e-12
    assert abs(ci[1] - (expected_mean + 1.96 * expected_se)) < 1e-12


def test_batched_simulation_and_invalid_batch_size():
    sim = GBMSimulator(s0=100.0, r=0.05, sigma=0.2, t=1.0, n_steps=50)
    option = EuropeanOption(strike=100.0, is_call=True)
    analytical = black_scholes_price(100.0, 100.0, 0.05, 0.2, 1.0, is_call=True)

    price, se, _ = MonteCarloPricer(sim, option).price(
        n_paths=40_000, antithetic=True, seed=42, batch_size=8_000
    )
    assert abs(price - analytical) < 3.0 * se

    with pytest.raises(ValueError, match="batch_size"):
        MonteCarloPricer(sim, option).price(n_paths=100, antithetic=True, batch_size=0)
    with pytest.raises(ValueError, match="even"):
        MonteCarloPricer(sim, option).price(n_paths=100, antithetic=True, batch_size=15)
