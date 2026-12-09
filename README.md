# When is time continuous?

An RSS replication of Dimitris Bertsimas, Leonid Kogan, and Andrew W. Lo's
[2000 study](https://doi.org/10.1016/S0304-405X%2899%2900049-5) in the *Journal of Financial Economics*.
How much hedging error remains when a trader can rebalance a European option only
a finite number of times?

The computational targets are Tables 1–3 and Figures 1–4 in Section 4.
The [replication protocol](docs/protocol.md) maps each exhibit to its experiment
and identifies the first numerical benchmark. This initial commit supplies the
development environment. The experiments are planned work.

## Set up the project

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these commands from the repository root.

```sh
uv python install 3.13
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
```

Put reusable experiment code in `src/temporal_granularity/` and checks in
`tests/`. Store generated paths and results locally under `data/` and `outputs/`.
For each experiment PR, record the command, parameter grid, seed, and paper exhibit.
