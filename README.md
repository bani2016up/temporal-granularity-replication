# When is time continuous?

An RSS replication of Dimitris Bertsimas, Leonid Kogan, and Andrew W. Lo's
[2000 study](https://doi.org/10.1016/S0304-405X%2899%2900049-5) in the *Journal of Financial Economics*.
How much hedging error remains when a trader can rebalance a European option only
a finite number of times?

The computational targets are Tables 1–3 and Figures 1–4 in Section 4.
The [replication protocol](docs/protocol.md) maps each exhibit to its experiment
and identifies the first numerical benchmark. The discrete hedging engine and
the seeded at-the-money Table 1 benchmark are available.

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
