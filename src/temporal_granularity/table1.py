"""Seeded GBM reference run for the at-the-money case in Table 1."""

from collections.abc import Iterator
from math import sqrt
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from .hedging import terminal_errors

SPOT = 1.0
STRIKE = 1.0
DRIFT = 0.1
VOLATILITY = 0.3
DEFAULT_SEED = 2000
DEFAULT_PATH_COUNT = 250_000
DEFAULT_INTERVALS = 10


class RmseSummary(TypedDict):
    rmse: float
    mc_standard_error: float | None


def _reference_batches(
    path_count: int, intervals: int, seed: int, batch_size: int
) -> Iterator[NDArray[np.float64]]:
    rng = np.random.Generator(np.random.PCG64(seed))
    log_drift = (DRIFT - 0.5 * VOLATILITY**2) / intervals
    log_diffusion = VOLATILITY / sqrt(intervals)

    for start in range(0, path_count, batch_size):
        size = min(batch_size, path_count - start)
        increments = rng.standard_normal((size, intervals))
        increments *= log_diffusion
        increments += log_drift
        np.cumsum(increments, axis=1, out=increments)
        prices = np.empty((size, intervals + 1))
        prices[:, 0] = SPOT
        np.exp(increments, out=prices[:, 1:])
        prices[:, 1:] *= SPOT
        yield prices


def reference_errors(
    *,
    path_count: int = DEFAULT_PATH_COUNT,
    intervals: int = DEFAULT_INTERVALS,
    seed: int = DEFAULT_SEED,
    batch_size: int = 8192,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Run both hedges on identical paths, retaining terminal errors in RNG order."""
    if path_count < 2:
        raise ValueError("path_count must be at least two to estimate uncertainty")
    if intervals < 1 or batch_size < 1:
        raise ValueError("intervals and batch_size must be positive")
    if seed < 0:
        raise ValueError("seed must be nonnegative")

    call = np.empty(path_count)
    put = np.empty(path_count)
    start = 0
    for paths in _reference_batches(path_count, intervals, seed, batch_size):
        stop = start + len(paths)
        call[start:stop] = terminal_errors(
            paths, strike=STRIKE, volatility=VOLATILITY, kind="call"
        )
        put[start:stop] = terminal_errors(
            paths, strike=STRIKE, volatility=VOLATILITY, kind="put"
        )
        start = stop
    return call, put


def rmse_summary(errors: NDArray[np.float64]) -> RmseSummary:
    """Estimate RMSE and its delta-method standard error for independent paths."""
    if errors.ndim != 1 or errors.size < 2:
        raise ValueError("provide at least two terminal errors in a vector")
    squared_errors = np.square(errors)
    rmse = sqrt(float(squared_errors.mean()))
    se = None
    if rmse > 0:
        se = float(squared_errors.std(ddof=1)) / (2 * rmse * sqrt(errors.size))
    return {"rmse": rmse, "mc_standard_error": se}
