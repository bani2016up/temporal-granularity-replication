# When is time continuous?

An RSS replication of Dimitris Bertsimas, Leonid Kogan, and Andrew W. Lo's
[2000 study](https://doi.org/10.1016/S0304-405X%2899%2900049-5) in the *Journal of Financial Economics*.
How much hedging error remains when a trader can rebalance a European option only
a finite number of times?

The computational targets are Tables 1–3 and Figures 1–4 in Section 4.
The [replication protocol](docs/protocol.md) maps each exhibit to its experiment
and identifies the first numerical benchmark. Start with the seeded at-the-money
benchmark below, then run the [full baseline](docs/baseline.md).

## Set up the project

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these commands from the repository root.

```sh
uv python install 3.13
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
```

## Run the Table 1 benchmark

```sh
uv run --locked python -m temporal_granularity
```

This runs 250,000 reference GBM paths with 10 hedging intervals and seed 2000.
It prints RMSE and Monte Carlo standard errors and writes the signed errors
and settings to `outputs/table1-n10-paths250000-seed2000.npz`.
Pass `--intervals 20`, `--intervals 50`, or `--intervals 100` to change the
hedging frequency. Each setting has its own output filename.

The [benchmark results](docs/table1-benchmark.md) compare the first run with the
published row. Read the stored errors to check the aggregation in Python.

```python
import json
import numpy as np

with np.load("outputs/table1-n10-paths250000-seed2000.npz", allow_pickle=False) as run:
    settings_and_results = json.loads(run["metadata"].item())
    call_errors = run["call_errors"]
    put_errors = run["put_errors"]  # Same path order as call_errors.
    print(np.sqrt(np.mean(call_errors**2)), settings_and_results["call"]["rmse"])
```

## Reproduce Tables 1–3 and Figures 1–2

```sh
uv run --locked python -m temporal_granularity.baseline
```

The [baseline report](docs/baseline.md) describes the 250,000-path runs,
Monte Carlo uncertainty, printed discrepancies and Figure 2b assumptions.
The command writes three comparison CSVs, both figures and their plotting
data under `outputs/baseline-paths250000-seed2000-limit100000x400/`.

## Extension — transaction costs and historical S&P 500 paths

```sh
uv run --locked python -m temporal_granularity.extension --download
```

The [extension report](docs/transaction-costs.md) compares daily and less
frequent delta hedges with and without fees. It includes a time split, paired
uncertainty estimates and the cost at which two simulated schedules tie.
The first run downloads FRED series SP500 to ignored local storage.
Later runs reuse the verified file.

## Analytical benchmarks and figures

```sh
uv run --locked python -m temporal_granularity.analytical
```

This runs `--all` by default to write the Table 1 analytical benchmark
(`outputs/table1-analytical-benchmark.json`), the Figure 1b limiting-density
curve (`outputs/figure1b-limiting-density-paths100000-seed2000.npz`), Figure 3
(`outputs/figure3-gbm-granularity.png`), and Figure 4
(`outputs/figure4-ou-granularity.png`). Pass `--table1`, `--figure1b-curve`,
`--figure3`, or `--figure4` to generate a single target, or configure paths
with `--output-dir`, `--path-count`, `--time-steps`, and `--seed`.

Independent evaluation of Eq. (3.2) via `temporal_granularity.granularity`
gives `g = 0.105625` and `g / sqrt(10) = 0.033402` at the baseline Table 1
parameters (`0.0334` printed), compared with the seeded Monte Carlo RMSE of
`0.032190`. See [analytical benchmarks](docs/analytical-benchmarks.md) for the
full Table 1 grid, Figure 1b Python/NPZ handoff (`limiting_density_curve` and
`outputs/figure1b-limiting-density-paths100000-seed2000.npz`), and Figures 3–4
parameter grids.

## Hedge supplied paths

Lev's batches can go directly into the same engine. Pass an array of shape
`(path_count, intervals + 1)` with one row per path, including initial spot and expiry.
The [GBM simulation inputs](docs/simulation-inputs.md) document the paper's
parameter grids and show how to generate a checked 256-path batch.

```python
from temporal_granularity.hedging import terminal_errors

paths = [[1.0, 1.2, 0.9]]
errors = terminal_errors(paths, strike=1.0, volatility=0.3, kind="call")
```

Put reusable experiment code in `src/temporal_granularity/` and checks in
`tests/`. Store generated paths and results locally under `data/` and `outputs/`.
For each experiment PR, record the command, parameter grid, seed, and paper exhibit.
