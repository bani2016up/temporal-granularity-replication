"""Write a reproducible Table 1 run for the baseline analysis."""

import argparse
import json
from math import erf, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .table1 import (
    DEFAULT_INTERVALS,
    DEFAULT_PATH_COUNT,
    DEFAULT_SEED,
    DRIFT,
    SPOT,
    STRIKE,
    VOLATILITY,
    reference_errors,
    rmse_summary,
)

# Printed (simulated RMSE, asymptotic approximation) at unit spot and strike.
PAPER_TABLE1 = {
    10: (0.0327, 0.0334),
    20: (0.0227, 0.0236),
    50: (0.0145, 0.0149),
    100: (0.0104, 0.0106),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intervals", type=int, default=DEFAULT_INTERVALS)
    parser.add_argument("--path-count", type=int, default=DEFAULT_PATH_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, help="Destination .npz file")
    args = parser.parse_args()
    try:
        call, put = reference_errors(
            path_count=args.path_count, intervals=args.intervals, seed=args.seed
        )
    except ValueError as exc:
        parser.error(str(exc))

    # At zero rates and unit spot and strike, call and put have the same price.
    initial_price = SPOT * erf(VOLATILITY / (2 * sqrt(2)))
    call_stats = rmse_summary(call)
    put_stats = rmse_summary(put)
    paper = PAPER_TABLE1.get(args.intervals)
    relative_error = None
    if paper and call_stats["rmse"] > 0:
        relative_error = 100 * abs(paper[1] - call_stats["rmse"]) / call_stats["rmse"]
    report = {
        "path_source": "seeded_reference_gbm",
        "rng": "PCG64",
        "seed": args.seed,
        "intervals": args.intervals,
        "path_count": args.path_count,
        "spot": SPOT,
        "strike": STRIKE,
        "physical_drift": DRIFT,
        "volatility": VOLATILITY,
        "interest_rate": 0.0,
        "horizon": 1.0,
        "terminal_error": "payoff minus final hedge value",
        "initial_option_price": initial_price,
        "call": {**call_stats, "rmse_over_price": call_stats["rmse"] / initial_price},
        "put": {**put_stats, "rmse_over_price": put_stats["rmse"] / initial_price},
        "max_abs_call_put_difference": float(np.max(np.abs(call - put))),
        "relative_error_pct_using_printed_approximation": relative_error,
        "paper_table1": {"rmse": paper[0], "asymptotic_rmse": paper[1]}
        if paper
        else None,
    }

    destination = args.output or Path("outputs") / (
        f"table1-n{args.intervals}-paths{args.path_count}-seed{args.seed}.npz"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata = json.dumps(report, indent=2, allow_nan=False)
    with TemporaryDirectory(dir=destination.parent) as temp_dir:
        archive = Path(temp_dir) / "run.npz"
        np.savez_compressed(
            archive, call_errors=call, put_errors=put, metadata=metadata
        )
        archive.replace(destination)
    print(metadata)
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
