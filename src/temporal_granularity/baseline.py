"""Reproduce Bertsimas, Kogan & Lo (2000), Tables 1–3 and Figures 1–2."""

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .analytical import table1_analytical_benchmark
from .baseline_figures import plot_densities, plot_rmse
from .simulation import DRIFT, SPOT, VOLATILITY
from .table1 import (
    DEFAULT_PATH_COUNT,
    DEFAULT_SEED,
    STRIKE,
    reference_errors,
    rmse_summary,
)

# Figure 2b's caption omits N. Its five interior points match Table 1 at N=50.
FIGURE2_INTERVALS = 50
FIGURE2_SPOTS = tuple(i / 4 for i in range(9))


@dataclass(frozen=True)
class Case:
    intervals: int
    spot: float = SPOT
    drift: float = DRIFT
    volatility: float = VOLATILITY


def rounding_check(row):
    """Bound 100 |a / r - 1| using the last printed digits of a and r."""

    def bounds(name):
        printed = row[name]
        half_unit = 0.5 * 10 ** -len(printed.split(".")[1])
        return float(printed) - half_unit, float(printed) + half_unit

    a_min, a_max = bounds("asymptotic_rmse")
    r_min, r_max = bounds("rmse")
    re_min, re_max = bounds("relative_error_pct")
    low, high = a_min / r_max - 1, a_max / r_min - 1
    lower = 100 * max(0, low, -high)
    upper = 100 * max(abs(low), abs(high))
    return {
        "paper_re_min_pct": lower,
        "paper_re_max_pct": upper,
        "paper_re_consistent": int(lower <= re_max and upper >= re_min),
    }


def paper_rows():
    """Keep distinct printed references even for identical parameter sets."""
    with Path(__file__).with_name("paper_tables.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            table = int(row.pop("table"))
            case = Case(
                int(row.pop("intervals")),
                float(row.pop("spot")),
                float(row.pop("drift")),
                float(row.pop("volatility")),
            )
            paper = {f"paper_{k}": float(v) for k, v in row.items()}
            yield table, case, {**paper, **rounding_check(row)}


def simulate(case: Case, path_count: int, seed: int):
    call, put = reference_errors(**asdict(case), path_count=path_count, seed=seed)
    gap = float(np.max(np.abs(call - put)))
    if not np.isfinite(gap) or gap > 1e-12:
        raise ArithmeticError(f"Pathwise call/put parity failed for {case}: {gap}")
    put_stats = rmse_summary(put)
    return {
        **asdict(case),
        "strike": STRIKE,
        "horizon": 1.0,
        "rate": 0.0,
        "path_count": path_count,
        "seed": seed,
        "rng": "PCG64",
        **rmse_summary(call),
        "put_rmse": put_stats["rmse"],
        "put_mc_standard_error": put_stats["mc_standard_error"],
        "max_abs_call_put_difference": gap,
    }, call


def comparison(stats, theory, paper):
    rmse = stats["rmse"]
    se = stats["mc_standard_error"]
    approx = theory["asymptotic_rmse"]
    delta = rmse - paper["paper_rmse"]
    return {
        **stats,
        "asymptotic_rmse": approx,
        "relative_error_pct": 100 * abs(approx - rmse) / rmse if rmse else None,
        "call_price": theory["initial_call_price"],
        "rmse_over_call": rmse / theory["initial_call_price"],
        "put_price": theory["initial_put_price"],
        "rmse_over_put": stats["put_rmse"] / theory["initial_put_price"],
        **paper,
        "rmse_minus_paper": delta,
        "delta_in_own_se": delta / se if se else None,
    }


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(
    output: Path,
    *,
    path_count=DEFAULT_PATH_COUNT,
    seed=DEFAULT_SEED,
    limit_paths=100_000,
    limit_steps=400,
):
    """Reuse identical cases across exhibits, retaining only four error vectors."""
    benchmarks = table1_analytical_benchmark()
    theory = {
        Case(row["intervals"], row["spot"], row["drift"], row["volatility"]): row
        for table in (1, 2, 3)
        for row in benchmarks[f"table{table}"]
    }
    cache = {}
    atm = {}
    tables = {1: [], 2: [], 3: []}
    for table, case, paper in paper_rows():
        if case not in cache:
            cache[case], errors = simulate(case, path_count, seed)
            if case == Case(case.intervals):
                atm[case.intervals] = errors
        tables[table].append(comparison(cache[case], theory[case], paper))

    # Zero spot is an absorbing boundary. A cash-only put hedge is exact there.
    spots = []
    for spot in FIGURE2_SPOTS:
        case = Case(FIGURE2_INTERVALS, spot)
        if spot > 0 and case not in cache:
            cache[case], _ = simulate(case, path_count, seed)
        stats = cache[case] if spot > 0 else None
        spots.append(
            {
                **asdict(case),
                "strike": STRIKE,
                "rate": 0.0,
                "horizon": 1.0,
                "put_rmse": stats["put_rmse"] if stats else 0.0,
                "mc_standard_error": stats["put_mc_standard_error"] if stats else None,
                "path_count": path_count if stats else 0,
                "seed": seed if stats else None,
                "rng": "PCG64" if stats else None,
            }
        )
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        dest = Path(temp)
        for table, rows in tables.items():
            write_rows(dest / f"table{table}.csv", rows)
        write_rows(dest / "figure2b.csv", spots)
        plot_densities(
            dest, atm, seed=seed, limit_paths=limit_paths, limit_steps=limit_steps
        )
        plot_rmse(dest, tables[2], spots)
        for file in dest.iterdir():
            file.replace(output / file.name)
    print(
        f"{len(cache)} GBM settings × {path_count:,} paths. Saved results in {output}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path-count", type=int, default=DEFAULT_PATH_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--limit-paths", type=int, default=100_000)
    parser.add_argument("--limit-steps", type=int, default=400)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if (
        args.path_count < 2
        or args.seed < 0
        or min(args.limit_paths, args.limit_steps) < 1
    ):
        parser.error(
            "Use at least two paths, nonnegative seed and positive limit settings"
        )
    output = args.output_dir or Path("outputs") / (
        f"baseline-paths{args.path_count}-seed{args.seed}-limit{args.limit_paths}x{args.limit_steps}"
    )
    run(
        output,
        path_count=args.path_count,
        seed=args.seed,
        limit_paths=args.limit_paths,
        limit_steps=args.limit_steps,
    )


if __name__ == "__main__":
    main()
