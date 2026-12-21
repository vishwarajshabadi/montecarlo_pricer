import math

import numpy as np


def _is_valid_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class GBMSimulator:
    def __init__(self, s0: float, r: float, sigma: float, t: float, n_steps: int):
        if not math.isfinite(s0) or s0 <= 0:
            raise ValueError("s0 must be finite and > 0")
        if not math.isfinite(r):
            raise ValueError("r must be finite")
        if not math.isfinite(sigma) or sigma < 0:
            raise ValueError("sigma must be finite and >= 0")
        if not math.isfinite(t) or t <= 0:
            raise ValueError("t must be finite and > 0")
        if not _is_valid_int(n_steps) or n_steps < 1:
            raise ValueError("n_steps must be an integer >= 1")

        self.s0 = float(s0)
        self.r = float(r)
        self.sigma = float(sigma)
        self.t = float(t)
        self.n_steps = n_steps
        self.dt = self.t / self.n_steps

    def simulate(
        self, n_paths: int, antithetic: bool = True, seed: int | None = None
    ) -> np.ndarray:
        if not _is_valid_int(n_paths) or n_paths < 1:
            raise ValueError("n_paths must be an integer >= 1")
        if antithetic and n_paths % 2 != 0:
            raise ValueError("n_paths must be even when antithetic=True")

        rng = np.random.default_rng(seed)

        if antithetic:
            half_paths = n_paths // 2
            z_half = rng.standard_normal((self.n_steps, half_paths))
            z = np.concatenate([z_half, -z_half], axis=1)
        else:
            z = rng.standard_normal((self.n_steps, n_paths))

        drift = (self.r - 0.5 * self.sigma**2) * self.dt
        diffusion = self.sigma * np.sqrt(self.dt) * z
        log_returns = drift + diffusion

        log_paths = np.vstack([np.zeros((1, n_paths)), np.cumsum(log_returns, axis=0)])
        return self.s0 * np.exp(log_paths)
