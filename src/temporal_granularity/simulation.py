"""Geometric Brownian motion inputs for the paper's unit-time experiments."""

from math import isfinite, sqrt
from numbers import Integral, Real

import numpy as np
from numpy.typing import NDArray

# Bertsimas, Kogan, and Lo (2000), Section 4.1 and Tables 1–3.
SPOT = 1.0
DRIFT = 0.1
VOLATILITY = 0.3
HEDGING_INTERVALS = (10, 20, 50, 100)
TABLE1_SPOTS = (0.50, 0.75, SPOT, 1.25, 1.50)
TABLE2_VOLATILITIES = (VOLATILITY, 0.2, 0.1)
TABLE3_DRIFTS = (0.0, DRIFT, 0.2, 0.3)
TABLE3_INTERVALS = 20


def gbm_paths(
    *,
    path_count: int,
    intervals: int,
    rng: np.random.Generator,
    spot: float = SPOT,
    drift: float = DRIFT,
    volatility: float = VOLATILITY,
) -> NDArray[np.float64]:
    """Draw exact GBM transitions on [0, 1], using the supplied random stream.

    Drift is the physical rate in dS/S. Each row has intervals + 1 prices
    in time order, starting at spot and ending at expiry. Draws are consumed
    in row order, so consecutive batches can share a generator.
    """
    for name, value in (("path_count", path_count), ("intervals", intervals)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name, value in (("spot", spot), ("drift", drift), ("volatility", volatility)):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite real number")
    if spot <= 0 or volatility < 0:
        raise ValueError("spot must be positive and volatility must be nonnegative")

    log_drift = (drift - 0.5 * volatility**2) / intervals
    log_diffusion = volatility / sqrt(intervals)
    increments = rng.standard_normal((path_count, intervals))
    increments *= log_diffusion
    increments += log_drift
    np.cumsum(increments, axis=1, out=increments)
    prices = np.empty((path_count, intervals + 1))
    prices[:, 0] = spot
    np.exp(increments, out=prices[:, 1:])
    prices[:, 1:] *= spot
    return prices
