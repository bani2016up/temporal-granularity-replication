"""Seeded GBM hedges for Tables 1–3, defaulting to the Table 1 ATM benchmark."""

from math import sqrt
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from . import simulation
from .hedging import terminal_errors

SPOT = simulation.SPOT
STRIKE = 1.0
DRIFT = simulation.DRIFT
VOLATILITY = simulation.VOLATILITY
DEFAULT_SEED = 2000
DEFAULT_PATH_COUNT = 250_000
DEFAULT_INTERVALS = simulation.HEDGING_INTERVALS[0]


class RmseSummary(TypedDict):
    rmse: float
    mc_standard_error: float | None


def reference_errors(
    *,
    path_count: int = DEFAULT_PATH_COUNT,
    intervals: int = DEFAULT_INTERVALS,
    seed: int = DEFAULT_SEED,
    batch_size: int = 8192,
    spot: float = SPOT,
    drift: float = DRIFT,
    volatility: float = VOLATILITY,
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
    rng = np.random.Generator(np.random.PCG64(seed))
    for start in range(0, path_count, batch_size):
        stop = min(start + batch_size, path_count)
        paths = simulation.gbm_paths(
            path_count=stop - start,
            intervals=intervals,
            rng=rng,
            spot=spot,
            drift=drift,
            volatility=volatility,
        )
        call[start:stop] = terminal_errors(
            paths, strike=STRIKE, volatility=volatility, kind="call"
        )
        put[start:stop] = terminal_errors(
            paths, strike=STRIKE, volatility=volatility, kind="put"
        )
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
