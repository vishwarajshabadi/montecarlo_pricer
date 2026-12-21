from dataclasses import dataclass
import math

import numpy as np

from engine.options import AsianOption, EuropeanOption
from engine.pricer import RunningStats
from engine.simulator import GBMSimulator


@dataclass(frozen=True)
class GreekEstimate:
    value: float
    std_err: float
    ci: tuple[float, float]


def _pair_average(payoffs: np.ndarray) -> np.ndarray:
    half = len(payoffs) // 2
    return 0.5 * (payoffs[:half] + payoffs[half:])


class GreeksEngine:
    def __init__(self, base_sim: GBMSimulator, option: EuropeanOption | AsianOption):
        self.sim = base_sim
        self.option = option

    def delta_gamma(
        self,
        bump: float = 0.5,
        n_paths: int = 100_000,
        seed: int | None = 42,
        batch_size: int = 50_000,
    ) -> tuple[GreekEstimate, GreekEstimate]:
        if not math.isfinite(bump) or bump <= 0 or bump >= self.sim.s0:
            raise ValueError("bump must be finite and satisfy 0 < bump < s0")

        df = np.exp(-self.sim.r * self.sim.t)
        up_scale = (self.sim.s0 + bump) / self.sim.s0
        down_scale = (self.sim.s0 - bump) / self.sim.s0

        delta_stats = RunningStats()
        gamma_stats = RunningStats()

        for paths in self.sim.simulate_batches(
            n_paths=n_paths,
            batch_size=batch_size,
            antithetic=True,
            seed=seed,
        ):
            # Rescale existing simulated paths without re-sampling normals
            v_mid = _pair_average(self.option.payoff(paths)) * df
            v_up = _pair_average(self.option.payoff(paths * up_scale)) * df
            v_down = _pair_average(self.option.payoff(paths * down_scale)) * df

            delta_stats.update((v_up - v_down) / (2.0 * bump))
            gamma_stats.update((v_up - 2.0 * v_mid + v_down) / (bump**2))

        return GreekEstimate(*delta_stats.summary()), GreekEstimate(
            *gamma_stats.summary()
        )

    def vega(
        self,
        bump: float = 0.01,
        n_paths: int = 100_000,
        seed: int | None = 42,
        batch_size: int = 50_000,
    ) -> GreekEstimate:
        if not math.isfinite(bump) or bump <= 0 or bump >= self.sim.sigma:
            raise ValueError("bump must be finite and satisfy 0 < bump < sigma")

        df = np.exp(-self.sim.r * self.sim.t)
        vega_stats = RunningStats()

        for z in self.sim.iter_normals(
            n_paths=n_paths,
            batch_size=batch_size,
            antithetic=True,
            seed=seed,
        ):
            paths_up = self.sim.paths_from_normals(z, sigma=self.sim.sigma + bump)
            paths_down = self.sim.paths_from_normals(z, sigma=self.sim.sigma - bump)

            v_up = _pair_average(self.option.payoff(paths_up)) * df
            v_down = _pair_average(self.option.payoff(paths_down)) * df

            vega_stats.update((v_up - v_down) / (2.0 * bump))

        return GreekEstimate(*vega_stats.summary())
