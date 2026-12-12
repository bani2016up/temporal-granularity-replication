"""Self-financing European option hedges on an equidistant unit-time grid."""

from math import isfinite, sqrt
from numbers import Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr


def _positive_scalar(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite positive scalar")
    return float(value)


def terminal_errors(
    paths: ArrayLike,
    *,
    strike: float,
    volatility: float,
    kind: Literal["call", "put"],
) -> NDArray[np.float64]:
    """Return payoff minus final hedge value for each row, at zero interest."""
    errors, _ = hedge_with_turnover(
        paths, strike=strike, volatility=volatility, kind=kind
    )
    return errors


def hedge_with_turnover(
    paths: ArrayLike,
    *,
    strike: float,
    volatility: float,
    kind: Literal["call", "put"],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return frictionless errors and gross stock value traded for cash settlement.

    Include the initial trade, absolute changes in shares at rebalance prices,
    and liquidation at expiry. Volatility is for the entire supplied horizon.
    """
    prices = np.asarray(paths)
    if prices.ndim != 2 or prices.shape[0] == 0 or prices.shape[1] < 2:
        raise ValueError("paths must contain at least one row and two observations")
    if prices.dtype.kind not in "iuf":
        raise ValueError("paths must contain real numeric prices")
    prices = prices.astype(np.float64, copy=False)
    if not np.isfinite(prices).all() or np.any(prices <= 0):
        raise ValueError("stock prices must be finite and positive")
    strike = _positive_scalar(strike, "strike")
    volatility = _positive_scalar(volatility, "volatility")
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")

    sign = 1 if kind == "call" else -1
    intervals = prices.shape[1] - 1
    log_strike = np.log(strike)
    d1 = (np.log(prices[:, 0]) - log_strike) / volatility + volatility / 2
    shares = sign * ndtr(sign * d1)
    # At zero interest, the initial option price minus the stock holding
    # is the strike term of the Black–Scholes price.
    cash = -sign * strike * ndtr(sign * (d1 - volatility))

    turnover = np.abs(shares) * prices[:, 0]
    for step in range(1, intervals):
        spot = prices[:, step]
        remaining_volatility = volatility * sqrt((intervals - step) / intervals)
        d1 = (np.log(spot) - log_strike) / remaining_volatility
        d1 += remaining_volatility / 2
        next_shares = sign * ndtr(sign * d1)
        cash += (shares - next_shares) * spot
        turnover += np.abs(next_shares - shares) * spot
        shares = next_shares

    final_spot = prices[:, -1]
    payoff = np.maximum(sign * (final_spot - strike), 0.0)
    turnover += np.abs(shares) * final_spot
    return payoff - (cash + shares * final_spot), turnover
