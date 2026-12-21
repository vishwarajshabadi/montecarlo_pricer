from dataclasses import dataclass
import math

import numpy as np

from engine.options import AsianOption, EuropeanOption
from engine.simulator import GBMSimulator


@dataclass(frozen=True)
class GreekEstimate:
    value: float
    std_err: float
    ci: tuple[float, float]


def _pair_average(payoffs: np.ndarray) -> np.ndarray:
    half = len(payoffs) // 2
    return 0.5 * (payoffs[:half] + payoffs[half:])


def _summarize(samples: np.ndarray) -> GreekEstimate:
    value = float(np.mean(samples))
    if len(samples) > 1:
        std_err = float(np.std(samples, ddof=1) / np.sqrt(len(samples)))
    else:
        std_err = 0.0
    ci = (value - 1.96 * std_err, value + 1.96 * std_err)
    return GreekEstimate(value=value, std_err=std_err, ci=ci)


class GreeksEngine:
    def __init__(self, base_sim: GBMSimulator, option: EuropeanOption | AsianOption):
        self.sim = base_sim
        self.option = option

    def delta_gamma(
        self, bump: float = 0.5, n_paths: int = 100_000, seed: int | None = 42
    ) -> tuple[GreekEstimate, GreekEstimate]:
        if not math.isfinite(bump) or bump <= 0 or bump >= self.sim.s0:
            raise ValueError("bump must be finite and satisfy 0 < bump < s0")

        paths = self.sim.simulate(n_paths=n_paths, antithetic=True, seed=seed)
        df = np.exp(-self.sim.r * self.sim.t)

        # Rescale existing simulated paths without re-sampling normals
        paths_up = paths * ((self.sim.s0 + bump) / self.sim.s0)
        paths_down = paths * ((self.sim.s0 - bump) / self.sim.s0)

        v_mid = _pair_average(self.option.payoff(paths)) * df
        v_up = _pair_average(self.option.payoff(paths_up)) * df
        v_down = _pair_average(self.option.payoff(paths_down)) * df

        delta_samples = (v_up - v_down) / (2.0 * bump)
        gamma_samples = (v_up - 2.0 * v_mid + v_down) / (bump**2)
        return _summarize(delta_samples), _summarize(gamma_samples)

    def vega(
        self, bump: float = 0.01, n_paths: int = 100_000, seed: int | None = 42
    ) -> GreekEstimate:
        if not math.isfinite(bump) or bump <= 0 or bump >= self.sim.sigma:
            raise ValueError("bump must be finite and satisfy 0 < bump < sigma")

        sim_up = GBMSimulator(
            self.sim.s0,
            self.sim.r,
            self.sim.sigma + bump,
            self.sim.t,
            self.sim.n_steps,
        )
        sim_down = GBMSimulator(
            self.sim.s0,
            self.sim.r,
            self.sim.sigma - bump,
            self.sim.t,
            self.sim.n_steps,
        )

        paths_up = sim_up.simulate(n_paths=n_paths, antithetic=True, seed=seed)
        paths_down = sim_down.simulate(n_paths=n_paths, antithetic=True, seed=seed)
        df = np.exp(-self.sim.r * self.sim.t)

        v_up = _pair_average(self.option.payoff(paths_up)) * df
        v_down = _pair_average(self.option.payoff(paths_down)) * df

        vega_samples = (v_up - v_down) / (2.0 * bump)
        return _summarize(vega_samples)
