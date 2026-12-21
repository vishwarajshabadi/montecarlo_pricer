from collections.abc import Iterator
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

    def paths_from_normals(
        self, z: np.ndarray, sigma: float | None = None
    ) -> np.ndarray:
        vol = self.sigma if sigma is None else float(sigma)
        if not math.isfinite(vol) or vol < 0:
            raise ValueError("sigma must be finite and >= 0")

        drift = (self.r - 0.5 * vol**2) * self.dt
        diffusion = vol * np.sqrt(self.dt) * z
        log_returns = drift + diffusion

        n_paths = z.shape[1]
        log_paths = np.vstack([np.zeros((1, n_paths)), np.cumsum(log_returns, axis=0)])
        return self.s0 * np.exp(log_paths)

    def iter_normals(
        self,
        n_paths: int,
        batch_size: int = 50_000,
        antithetic: bool = True,
        seed: int | None = None,
    ) -> Iterator[np.ndarray]:
        if not _is_valid_int(n_paths) or n_paths < 1:
            raise ValueError("n_paths must be an integer >= 1")
        if not _is_valid_int(batch_size) or batch_size < 1:
            raise ValueError("batch_size must be an integer >= 1")
        if antithetic and n_paths % 2 != 0:
            raise ValueError("n_paths must be even when antithetic=True")
        if antithetic and batch_size % 2 != 0:
            raise ValueError("batch_size must be even when antithetic=True")

        rng = np.random.default_rng(seed)
        remaining = n_paths

        while remaining > 0:
            current = min(batch_size, remaining)
            if antithetic:
                half = current // 2
                z_half = rng.standard_normal((self.n_steps, half))
                yield np.concatenate([z_half, -z_half], axis=1)
            else:
                yield rng.standard_normal((self.n_steps, current))
            remaining -= current

    def simulate_batches(
        self,
        n_paths: int,
        batch_size: int = 50_000,
        antithetic: bool = True,
        seed: int | None = None,
    ) -> Iterator[np.ndarray]:
        for z in self.iter_normals(
            n_paths=n_paths,
            batch_size=batch_size,
            antithetic=antithetic,
            seed=seed,
        ):
            yield self.paths_from_normals(z)

    def simulate(
        self, n_paths: int, antithetic: bool = True, seed: int | None = None
    ) -> np.ndarray:
        return next(
            self.simulate_batches(
                n_paths=n_paths,
                batch_size=n_paths,
                antithetic=antithetic,
                seed=seed,
            )
        )
