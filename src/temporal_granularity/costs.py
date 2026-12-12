"""Paired frequency experiments for a short ATM call with proportional trading fees."""

from dataclasses import dataclass
from math import sqrt

import numpy as np
from numpy.typing import NDArray

from .hedging import hedge_with_turnover
from .simulation import DRIFT, VOLATILITY, gbm_paths
from .sp500 import MONTH, YEAR, windows
from .table1 import rmse_summary

FEES_BP = (0, 1, 5, 10, 25, 50, 100)
GRIDS = {YEAR: (1, 4, 12, 21, 42, 63, 126, 252), MONTH: (1, 2, 4, 5, 10, 20)}
BLOCK = 4
REPLICATES = 5000
SPLIT = np.datetime64("2023-01-01")


@dataclass
class Hedges:
    """Rows are paths and columns are schedules, with daily last."""

    grid: tuple[int, ...]
    errors: NDArray[np.float64]
    turnover: NDArray[np.float64]

    def net(self, bp):
        # Zero funding rate and unchanged deltas make all fees additive.
        return self.errors + (bp / 10_000) * self.turnover

    def subset(self, mask):
        return Hedges(self.grid, self.errors[mask], self.turnover[mask])


def schedules(paths, sigma, grid):
    days = paths.shape[1] - 1
    if grid[-1] != days or any(n <= 0 or days % n for n in grid):
        raise ValueError("Schedules must divide the horizon and end with daily")
    errors = np.empty((len(paths), len(grid)))
    turnover = np.empty_like(errors)
    for j, n in enumerate(grid):
        errors[:, j], turnover[:, j] = hedge_with_turnover(
            paths[:, :: days // n], strike=1.0, volatility=sigma, kind="call"
        )
    return Hedges(grid, errors, turnover)


def simulated(days, count, seed, batch_size=4096):
    """Rescale annual coefficients to unit time and subsample a common daily grid."""
    if count < 2 or batch_size < 1:
        raise ValueError("Need at least two paths and a positive batch size")
    rng = np.random.Generator(np.random.PCG64(seed))
    grid = GRIDS[days]
    sigma = VOLATILITY * sqrt(days / YEAR)
    errors = np.empty((count, len(grid)))
    turnover = np.empty_like(errors)
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        paths = gbm_paths(
            path_count=stop - start,
            intervals=days,
            rng=rng,
            drift=DRIFT * days / YEAR,
            volatility=sigma,
        )
        batch = schedules(paths, sigma, grid)
        errors[start:stop] = batch.errors
        turnover[start:stop] = batch.turnover
    return Hedges(grid, errors, turnover)


def historical(dates, closes, lookback=60, offset=0):
    starts, ends, errors, turnover = [], [], [], []
    grid = GRIDS[MONTH]
    for start, end, path, sigma in windows(dates, closes, lookback, offset):
        batch = schedules(path, sigma, grid)
        starts.append(start)
        ends.append(end)
        errors.append(batch.errors[0])
        turnover.append(batch.turnover[0])
    if not starts:
        raise ValueError("No complete windows")
    return (
        np.array(starts),
        np.array(ends),
        Hedges(grid, np.array(errors), np.array(turnover)),
    )


def block_indices(size, seed, block=BLOCK, repeats=REPLICATES):
    """Circular moving blocks of consecutive contracts, shared across policies."""
    rng = np.random.default_rng(seed)
    starts = rng.integers(size, size=(repeats, (size + block - 1) // block))
    sample = (starts[:, :, None] + np.arange(block)) % size
    return sample.reshape(repeats, -1)[:, :size]


def rms(errors):
    return np.sqrt(np.mean(errors**2, axis=0))


def intervals(errors, bootstrap=None):
    """Pointwise 95% intervals for RMSE and paired contrasts to daily."""
    point = rms(errors)
    if bootstrap is not None:
        draws = np.sqrt(np.mean(np.square(errors)[bootstrap], axis=1))
        return (
            np.quantile(draws, [0.025, 0.975], axis=0),
            np.quantile(draws - draws[:, -1:], [0.025, 0.975], axis=0),
        )
    # Delta method on the same simulated paths, preserving covariance.
    influence = (errors**2 - point**2) / (2 * point)
    paired = influence - influence[:, -1:]

    def bounds(mean, values):
        margin = 1.96 * values.std(axis=0, ddof=1) / sqrt(len(values))
        return np.stack((mean - margin, mean + margin))

    return bounds(point, influence), bounds(point - point[-1], paired)


def results(sample, hedges, bootstrap=None):
    for bp in FEES_BP:
        errors = hedges.net(bp)
        point = rms(errors)
        ci, diff_ci = intervals(errors, bootstrap)
        for j, n in enumerate(hedges.grid):
            traded = hedges.turnover[:, j].mean()
            yield dict(
                sample=sample,
                observations=len(errors),
                fee_bp=bp,
                intervals=n,
                mean_turnover=traded,
                mean_cost=bp / 10000 * traded,
                mean_shortfall=errors[:, j].mean(),
                rmse=point[j],
                mc_se=rmse_summary(errors[:, j])["mc_standard_error"]
                if bootstrap is None
                else None,
                low=ci[0, j],
                high=ci[1, j],
                vs_daily=point[j] - point[-1],
                diff_low=diff_ci[0, j],
                diff_high=diff_ci[1, j],
            )


def holdout(starts, ends, hedges, seed):
    training = hedges.subset(ends < SPLIT)
    test = hedges.subset(starts >= SPLIT)
    indices = block_indices(len(test.errors), seed)
    for bp in FEES_BP:
        train = rms(training.net(bp))
        selected = int(train.argmin())
        errors = test.net(bp)[:, [selected, -1]]
        actual = rms(errors)
        _, ci = intervals(errors, indices)
        yield dict(
            fee_bp=bp,
            train_count=len(training.errors),
            test_count=len(test.errors),
            selected_n=hedges.grid[selected],
            train_rmse=train[selected],
            test_rmse=actual[0],
            daily_rmse=actual[1],
            vs_daily=actual[0] - actual[1],
            diff_low=ci[0, 0],
            diff_high=ci[1, 0],
        )


def gbm_crossovers(sample, hedges):
    """Fee in bp equating daily and every-other-day MSE on paired GBM paths."""
    daily = hedges.grid[-1]
    alternate = hedges.grid.index(daily // 2)
    e = hedges.errors[:, [-1, alternate]]
    k = hedges.turnover[:, [-1, alternate]] / 10_000

    # MSE(b) = E[e²] + 2 b E[e k] + b² E[k²].
    def difference(x):
        return x[:, 0] - x[:, 1]

    a = difference(k**2).mean()
    b = 2 * difference(e * k).mean()
    c = difference(e**2).mean()
    for root in np.roots([a, b, c]):
        if not np.isreal(root) or not 0 <= root.real <= max(FEES_BP):
            continue
        rate = float(root.real)
        slope = abs(2 * a * rate + b)
        gap = difference((e + rate * k) ** 2)
        se = gap.std(ddof=1) / (sqrt(len(gap)) * slope) if slope else None
        yield dict(
            sample=sample,
            daily_n=daily,
            alternate_n=daily // 2,
            fee_bp=rate,
            mc_se_bp=se,
        )


def log_slope(hedges):
    """Descriptive slope on the tested zero-cost grid, with an intercept."""
    return float(np.polyfit(np.log(hedges.grid), np.log(rms(hedges.errors)), 1)[0])


def year_influence(starts, ends, hedges):
    """Omit one entry cohort at a time without splicing paths or refitting volatility."""
    years = starts.astype("datetime64[Y]")
    daily_squared = hedges.errors[:, -1] ** 2
    total = daily_squared.sum()
    for year in np.unique(years):
        cohort = years == year
        worst = np.flatnonzero(cohort)[daily_squared[cohort].argmax()]
        retained = hedges.errors[~cohort]
        row = dict(
            entry_year=str(year),
            contracts=int(cohort.sum()),
            daily_sse_share=daily_squared[cohort].sum() / total,
            largest_start=str(starts[worst]),
            largest_expiry=str(ends[worst]),
            largest_daily_sse_share=daily_squared[worst] / total,
        )
        for n, value in zip(hedges.grid, rms(retained), strict=True):
            row[f"rmse_excluding_n{n}"] = value
        yield row
