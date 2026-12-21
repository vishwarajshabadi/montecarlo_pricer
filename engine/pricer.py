import numpy as np

from engine.options import AsianOption, EuropeanOption
from engine.simulator import GBMSimulator


class RunningStats:
    def __init__(self) -> None:
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, values: np.ndarray) -> None:
        n = len(values)
        if n == 0:
            return
        batch_mean = float(np.mean(values))
        batch_m2 = float(np.sum((values - batch_mean) ** 2))
        if self.count == 0:
            self.count = n
            self.mean = batch_mean
            self.m2 = batch_m2
            return

        total = self.count + n
        delta = batch_mean - self.mean
        self.mean += delta * n / total
        self.m2 += batch_m2 + delta**2 * self.count * n / total
        self.count = total

    def summary(self) -> tuple[float, float, tuple[float, float]]:
        if self.count > 1:
            variance = self.m2 / (self.count - 1)
            std_err = float(np.sqrt(variance / self.count))
        else:
            std_err = 0.0
        ci = (self.mean - 1.96 * std_err, self.mean + 1.96 * std_err)
        return self.mean, std_err, ci


class MonteCarloPricer:
    def __init__(self, simulator: GBMSimulator, option: EuropeanOption | AsianOption):
        self.simulator = simulator
        self.option = option

    def price(
        self,
        n_paths: int = 100_000,
        antithetic: bool = True,
        seed: int | None = None,
        batch_size: int = 50_000,
    ) -> tuple[float, float, tuple[float, float]]:
        discount_factor = np.exp(-self.simulator.r * self.simulator.t)
        stats = RunningStats()

        for paths in self.simulator.simulate_batches(
            n_paths=n_paths,
            batch_size=batch_size,
            antithetic=antithetic,
            seed=seed,
        ):
            payoffs = self.option.payoff(paths)
            if antithetic:
                half = len(payoffs) // 2
                samples = 0.5 * (payoffs[:half] + payoffs[half:]) * discount_factor
            else:
                samples = payoffs * discount_factor
            stats.update(samples)

        return stats.summary()
