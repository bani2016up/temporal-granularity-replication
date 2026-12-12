"""Run the transaction-cost extension with simulated and historical paths."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .baseline import write_rows
from .cost_figures import plot_costs, plot_findings, plot_holdout
from .costs import (
    BLOCK,
    FEES_BP,
    GRIDS,
    REPLICATES,
    SPLIT,
    block_indices,
    gbm_crossovers,
    historical,
    holdout,
    log_slope,
    results,
    rms,
    simulated,
    year_influence,
)
from .simulation import DRIFT, VOLATILITY
from .sp500 import DATA, DIGEST, MONTH, SOURCE, YEAR, download, verified_prices
from .table1 import DEFAULT_PATH_COUNT, DEFAULT_SEED


def sensitivity(dates, prices):
    """Alternative starts overlap across offsets. Keep each experiment separate."""
    for lookback in (60, YEAR):
        for offset in range(MONTH):
            _, _, sample = historical(dates, prices, lookback, offset)
            for bp in FEES_BP:
                point = rms(sample.net(bp))
                for n, value in zip(sample.grid, point, strict=True):
                    yield dict(
                        lookback=lookback,
                        offset=offset,
                        observations=len(sample.errors),
                        fee_bp=bp,
                        intervals=n,
                        rmse=value,
                        vs_daily=value - point[-1],
                        minimum=int(n == sample.grid[point.argmin()]),
                    )


def run(dates, prices, output, *, count, seed):
    starts, ends, observed = historical(dates, prices)
    details = dict(
        source=SOURCE,
        series="SP500",
        normalized_sha256=DIGEST,
        first_close=str(dates[0]),
        last_close=str(dates[-1]),
        closes=len(dates),
        first_entry=str(starts[0]),
        last_expiry=str(ends[-1]),
        windows=len(starts),
        split=str(SPLIT),
        last_train_expiry=str(ends[ends < SPLIT][-1]),
        first_test_entry=str(starts[starts >= SPLIT][0]),
        lookback=60,
        grids=GRIDS,
        fees_bp=FEES_BP,
        option="ATM cash-settled call",
        spot=1,
        strike=1,
        rate=0,
        gbm_annual_drift=DRIFT,
        gbm_annual_volatility=VOLATILITY,
        paths_per_horizon=count,
        seed=seed,
        rng="PCG64",
        block_contracts=BLOCK,
        bootstrap_repeats=REPLICATES,
        numpy=np.__version__,
    )
    summary = []
    crossovers = []
    annual = simulated(YEAR, count, seed)
    monthly = simulated(MONTH, count, seed)
    for days, sample in [(YEAR, annual), (MONTH, monthly)]:
        summary.extend(results(f"gbm_{days}", sample))
        crossovers.extend(gbm_crossovers(f"gbm_{days}", sample))
    summary.extend(results("sp500_20", observed, block_indices(len(starts), seed)))
    years = list(year_influence(starts, ends, observed))
    slopes = dict(
        gbm_252=log_slope(annual),
        gbm_20=log_slope(monthly),
        sp500_20=log_slope(observed),
    )
    test = list(holdout(starts, ends, observed, seed))
    robustness = list(sensitivity(dates, prices))
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        dest = Path(temp)
        write_rows(dest / "estimates.csv", summary)
        write_rows(dest / "year-influence.csv", years)
        (dest / "zero-fee-slopes.json").write_text(
            json.dumps(slopes, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        plot_findings(dest, annual, slopes["gbm_252"], years, crossovers)
        # A small smoke run may have no crossing inside the fee range.
        with (dest / "crossovers.json").open("w") as file:
            json.dump(crossovers, file, indent=2, allow_nan=False)
            file.write("\n")
        write_rows(dest / "holdout.csv", test)
        write_rows(dest / "sensitivity.csv", robustness)
        (dest / "settings.json").write_text(
            json.dumps(details, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        plot_costs(dest, summary)
        plot_holdout(dest, test, robustness)
        for file in dest.iterdir():
            file.replace(output / file.name)
    print(
        f"{count:,} paths per horizon, {len(starts)} historical contracts. Saved {output}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing FRED data, reusing verified cache",
    )
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--path-count", type=int, default=DEFAULT_PATH_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.path_count < 2 or args.seed < 0:
        parser.error("Use at least two paths and a nonnegative seed")
    if not args.download and not args.data.is_file():
        parser.error(
            "Supply --download on the first run or --data with the original FRED CSV"
        )
    try:
        dates, prices = (download if args.download else verified_prices)(args.data)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    output = (
        args.output_dir
        or Path("outputs") / f"costs-paths{args.path_count}-seed{args.seed}"
    )
    run(dates, prices, output, count=args.path_count, seed=args.seed)


if __name__ == "__main__":
    main()
