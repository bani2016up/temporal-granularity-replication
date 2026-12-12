"""Closed-form temporal granularity and limiting tracking-error densities."""

from functools import lru_cache
from math import isfinite, log, pi, sqrt
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import roots_legendre


def _positive_scalar(value: float, name: str) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite positive scalar")
    return float(value)


def _nonnegative_scalar(value: float, name: str) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite nonnegative scalar")
    return float(value)


def _finite_scalar(value: float, name: str) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite real scalar")
    return float(value)


def _int_at_least(value: int, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    integer = int(value)
    if integer < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return integer


def _evaluation_points(x: ArrayLike) -> NDArray[np.float64]:
    points = np.asarray(x)
    if points.ndim != 1 or points.size == 0:
        raise ValueError("x must be a non-empty 1D array")
    if points.dtype.kind not in "iuf":
        raise ValueError("x must contain real numeric values")
    points = points.astype(np.float64, copy=False)
    if not np.isfinite(points).all():
        raise ValueError("x must contain finite values")
    return points


@lru_cache(maxsize=16)
def _legendre_unit_nodes(
    order: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    # Substitute t = 1 - u^2 for u in [0, 1] so dt / sqrt(1 - t) = 2 du removes
    # the integrable endpoint singularity at t -> 1^-.
    nodes, weights = roots_legendre(order)
    u = 0.5 * (nodes + 1.0)
    one_minus_t = u * u
    t = 1.0 - one_minus_t
    for array in (t, one_minus_t, weights):
        array.setflags(write=False)
    return t, one_minus_t, weights


def gbm_granularity(
    *,
    spot: float = 1.0,
    strike: float = 1.0,
    drift: float = 0.1,
    volatility: float = 0.3,
    quadrature_order: int = 64,
) -> float:
    """Return temporal granularity g from Eq. (3.2) under geometric Brownian motion."""
    spot = _positive_scalar(spot, "spot")
    strike = _positive_scalar(strike, "strike")
    drift = _finite_scalar(drift, "drift")
    volatility = _nonnegative_scalar(volatility, "volatility")
    quadrature_order = _int_at_least(quadrature_order, "quadrature_order", 1)

    if volatility == 0.0:
        return 0.0

    t, _, weights = _legendre_unit_nodes(quadrature_order)
    scaled = (
        drift * t + log(spot / strike) - 0.5 * volatility * volatility
    ) / volatility
    one_plus_t = 1.0 + t
    integrand = np.exp(-(scaled * scaled) / one_plus_t) / (
        4.0 * pi * np.sqrt(one_plus_t)
    )
    return float(strike * volatility * sqrt(float(np.dot(weights, integrand))))


def gbm_asymptotic_rmse(
    *,
    intervals: int,
    spot: float = 1.0,
    strike: float = 1.0,
    drift: float = 0.1,
    volatility: float = 0.3,
    quadrature_order: int = 64,
) -> float:
    """Return the asymptotic RMSE g / sqrt(N) for N equally spaced hedging intervals."""
    intervals = _int_at_least(intervals, "intervals", 1)
    granularity = gbm_granularity(
        spot=spot,
        strike=strike,
        drift=drift,
        volatility=volatility,
        quadrature_order=quadrature_order,
    )
    return granularity / sqrt(intervals)


def ou_granularity(
    *,
    spot: float,
    strike: float,
    drift: float,
    volatility: float,
    alpha: float,
    mean_reversion: float,
    quadrature_order: int = 64,
) -> float:
    """Return temporal granularity g from Eq. (3.5) under log-price OU dynamics."""
    spot = _positive_scalar(spot, "spot")
    strike = _positive_scalar(strike, "strike")
    drift = _finite_scalar(drift, "drift")
    volatility = _nonnegative_scalar(volatility, "volatility")
    alpha = _finite_scalar(alpha, "alpha")
    mean_reversion = _nonnegative_scalar(mean_reversion, "mean_reversion")
    quadrature_order = _int_at_least(quadrature_order, "quadrature_order", 1)

    if volatility == 0.0:
        return 0.0
    if mean_reversion == 0.0:
        return gbm_granularity(
            spot=spot,
            strike=strike,
            drift=drift,
            volatility=volatility,
            quadrature_order=quadrature_order,
        )

    t, one_minus_t, weights = _legendre_unit_nodes(quadrature_order)
    log_moneyness = log(spot / strike)
    if mean_reversion < 1e-7:
        gamma_t = mean_reversion * t
        mean_term = (
            drift * t
            + log_moneyness
            - 0.5 * volatility * volatility
            + (log_moneyness - alpha) * np.expm1(-gamma_t)
        )
        # Taylor-expand (1 - t) - expm1(-2 * gamma * t) / gamma to avoid 0/0 cancellation.
        var_factor = one_minus_t + 2.0 * t * (
            1.0 - gamma_t + (2.0 / 3.0) * gamma_t**2 - (1.0 / 3.0) * gamma_t**3
        )
    else:
        mean_term = (
            alpha
            + drift * t
            + (log_moneyness - alpha) * np.exp(-mean_reversion * t)
            - 0.5 * volatility * volatility
        )
        var_factor = one_minus_t - np.expm1(-2.0 * mean_reversion * t) / mean_reversion

    scaled = mean_term / volatility
    integrand = np.exp(-(scaled * scaled) / var_factor) / (
        4.0 * pi * np.sqrt(var_factor)
    )
    return float(strike * volatility * sqrt(float(np.dot(weights, integrand))))


def limiting_density_curve(
    x: ArrayLike,
    *,
    spot: float = 1.0,
    strike: float = 1.0,
    drift: float = 0.1,
    volatility: float = 0.3,
    path_count: int = 100_000,
    time_steps: int = 400,
    seed: int = 2000,
    batch_size: int = 8192,
) -> NDArray[np.float64]:
    """Evaluate the PDF of the limiting normalized tracking error G from Eq. (2.17)."""
    points = _evaluation_points(x)
    spot = _positive_scalar(spot, "spot")
    strike = _positive_scalar(strike, "strike")
    drift = _finite_scalar(drift, "drift")
    volatility = _positive_scalar(volatility, "volatility")
    path_count = _int_at_least(path_count, "path_count", 1)
    time_steps = _int_at_least(time_steps, "time_steps", 1)
    seed = _int_at_least(seed, "seed", 0)
    batch_size = _int_at_least(batch_size, "batch_size", 1)

    u = 1.0 - (np.arange(time_steps, dtype=np.float64) + 0.5) / time_steps
    u_sq = u * u
    t = 1.0 - u_sq
    dt = np.empty_like(t)
    dt[0] = t[0]
    dt[1:] = np.diff(t)

    log_drift = (drift - 0.5 * volatility * volatility) * dt
    log_diffusion = volatility * np.sqrt(dt)
    log_moneyness0 = log(spot / strike)
    half_sig2_u2 = 0.5 * volatility * volatility * u_sq
    sig_u = volatility * u
    u_inv = 1.0 / u
    var_coeff = (volatility * strike) ** 2 / (2.0 * pi * time_steps)
    x_sq = np.square(points)

    rng = np.random.Generator(np.random.PCG64(seed))
    pdf_sum = np.zeros(points.shape, dtype=np.float64)

    for start in range(0, path_count, batch_size):
        size = min(batch_size, path_count - start)
        log_paths = rng.standard_normal((size, time_steps))
        log_paths *= log_diffusion
        log_paths += log_drift
        np.cumsum(log_paths, axis=1, out=log_paths)
        log_paths += log_moneyness0
        log_paths -= half_sig2_u2
        log_paths /= sig_u
        np.square(log_paths, out=log_paths)
        np.negative(log_paths, out=log_paths)
        np.exp(log_paths, out=log_paths)
        variances = var_coeff * (log_paths @ u_inv)

        positive = variances[variances > 0.0]
        if positive.size:
            inv_two_var = (0.5 / positive)[:, None]
            norm_const = (1.0 / np.sqrt(2.0 * pi * positive))[:, None]
            densities = np.exp(-x_sq[None, :] * inv_two_var)
            densities *= norm_const
            pdf_sum += densities.sum(axis=0)

    return pdf_sum / path_count
