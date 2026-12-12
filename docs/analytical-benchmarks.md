# Analytical benchmarks and figures

This document covers the analytical temporal-granularity calculations, Table 1
asymptotic benchmarks, Figure 1b limiting-density curve handoff, and Figures 3–4
from Section 3 and Section 4 of Bertsimas, Kogan, and Lo (2000).

## Analytical deliverables

The reusable analytical functions live in `temporal_granularity.granularity`:

| Function | Paper target | Role |
| --- | --- | --- |
| `gbm_granularity(*, spot=1.0, strike=1.0, drift=0.1, volatility=0.3, quadrature_order=64)` | Eq. (3.2) | Temporal granularity `g` under geometric Brownian motion (Table 1, Figure 3). |
| `gbm_asymptotic_rmse(*, intervals, spot=1.0, strike=1.0, drift=0.1, volatility=0.3, quadrature_order=64)` | Eqs. (2.13) and (3.2) | Asymptotic RMSE `g / sqrt(N)` for `N` equally spaced hedging intervals (Table 1). |
| `ou_granularity(*, spot, strike, drift, volatility, alpha, mean_reversion, quadrature_order=64)` | Eq. (3.5) | Temporal granularity `g` under a log-price Ornstein–Uhlenbeck process (Figure 4). |
| `limiting_density_curve(x, *, spot=1.0, strike=1.0, drift=0.1, volatility=0.3, path_count=100_000, time_steps=400, seed=2000, batch_size=8192)` | Eq. (2.17) | Asymptotic probability density function of `sqrt(N) * epsilon_1^(N)` (Figure 1b). |

The CLI entry point `temporal_granularity.analytical` generates all analytical
outputs under `outputs/` (override with `--output-dir`):

```sh
uv run --locked python -m temporal_granularity.analytical
```

| Flag | Default | Output file |
| --- | --- | --- |
| `--all` | enabled by default | Writes all four deliverables below. |
| `--table1` | — | `outputs/table1-analytical-benchmark.json` |
| `--figure1b-curve` | — | `outputs/figure1b-limiting-density-paths100000-seed2000.npz` |
| `--figure3` | — | `outputs/figure3-gbm-granularity.png` |
| `--figure4` | — | `outputs/figure4-ou-granularity.png` |

Shared CLI options: `--output-dir` (default `outputs`), `--path-count` (default
`100000`), `--time-steps` (default `400`), and `--seed` (default `2000`).

## Independent Table 1 benchmark comparison

For the baseline at-the-money GBM case (`P0 = 1.0`, `K = 1.0`, `mu = 0.1`,
`sigma = 0.3`, `r = 0.0`, `T = 1.0`), independent evaluation of Eq. (3.2) gives:

- Temporal granularity: `g = 0.105625`
- Asymptotic RMSE at `N = 10`: `g / sqrt(10) = 0.033402` (matching the paper's
  printed `0.0334` to four decimal places)

Comparing `0.033402` against the repository's seeded Table 1 Monte Carlo
benchmark (`0.032190`, `SE = 0.000061` at `seed=2000`, `250,000` paths in
[table1-benchmark.md](table1-benchmark.md)):

- Absolute difference: `0.033402 - 0.032190 = 0.001212`
- Relative difference: `3.76%` (`|0.033402 - 0.032190| / 0.032190`)

At `P0 = 1.00`, `gbm_asymptotic_rmse` also reproduces the paper's printed Table 1
asymptotic column across all four hedging frequencies (`0.033402`, `0.023619`,
`0.014938`, and `0.010563` vs printed `0.0334`, `0.0236`, `0.0149`, and `0.0106`).

### Full Table 1 asymptotic values

Evaluated from Eq. (3.2) at `K = 1.0`, `mu = 0.1`, `sigma = 0.3`, `r = 0.0`,
`T = 1.0`:

| `P0` | `g` | `N = 10` | `N = 20` | `N = 50` | `N = 100` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 0.024780 | 0.007836 | 0.005541 | 0.003504 | 0.002478 |
| 0.75 | 0.081983 | 0.025925 | 0.018332 | 0.011594 | 0.008198 |
| 1.00 | 0.105625 | 0.033402 | 0.023619 | 0.014938 | 0.010563 |
| 1.25 | 0.086910 | 0.027483 | 0.019434 | 0.012291 | 0.008691 |
| 1.50 | 0.057112 | 0.018060 | 0.012771 | 0.008077 | 0.005711 |

Reproduce `outputs/table1-analytical-benchmark.json` with:

```sh
uv run --locked python -m temporal_granularity.analytical --table1
```

## Figure 1b limiting-density handoff

Fedor's Figure 1b plots scaled terminal hedging errors `sqrt(N) * epsilon_1^(N)`
and overlays the limiting density from Eq. (2.17). Either evaluate the curve
directly on your own plotting grid `x` or load the precomputed archive.

### Option 1: Call `limiting_density_curve` directly in Python

```python
import numpy as np
from temporal_granularity.granularity import limiting_density_curve

x = np.linspace(-0.4, 0.4, 401)
density = limiting_density_curve(
    x,
    spot=1.0,
    strike=1.0,
    drift=0.1,
    volatility=0.3,
    path_count=100_000,
    time_steps=400,
    seed=2000,
    batch_size=8192,
)
```

### Option 2: Load the precomputed `.npz` archive

Generate `outputs/figure1b-limiting-density-paths100000-seed2000.npz` (arrays
`x`, `density`, and JSON `metadata`):

```sh
uv run --locked python -m temporal_granularity.analytical --figure1b-curve
```

Read the arrays and settings in Python:

```python
import json
import numpy as np

with np.load(
    "outputs/figure1b-limiting-density-paths100000-seed2000.npz",
    allow_pickle=False,
) as archive:
    metadata = json.loads(archive["metadata"].item())
    x = archive["x"]
    density = archive["density"]
```

Override the Monte Carlo settings for the conditional variance integral with
`--path-count`, `--time-steps`, `--seed`, and `--output-dir`.

## Figures 3 and 4 reproduction

Both figures evaluate deterministic Gauss–Legendre quadrature (`quadrature_order=64`);
no RNG seed is involved in Figures 3 and 4 (the CLI `--seed 2000` default applies
only to `--figure1b-curve` and `--all`).

### Figure 3: GBM granularity (Eq. 3.2)

- **Command**:
  ```sh
  uv run --locked python -m temporal_granularity.analytical --figure3
  ```
- **Output**: `outputs/figure3-gbm-granularity.png`
- **Function**: `gbm_granularity(..., quadrature_order=64)`
- **Fixed parameters**: `P0 = 1.0`, `K = 1.0` (`r = 0.0`, `T = 1.0`)
- **Parameter grid**: `sigma in [0, 6]` and `mu in [0, 1]`

### Figure 4: Log-price Ornstein–Uhlenbeck granularity (Eq. 3.5)

- **Command**:
  ```sh
  uv run --locked python -m temporal_granularity.analytical --figure4
  ```
- **Output**: `outputs/figure4-ou-granularity.png`
- **Function**: `ou_granularity(..., quadrature_order=64)`
- **Fixed parameters**: `K = 1.0`, `sigma = 0.2`, `mu = 0.05` (`r = 0.0`, `T = 1.0`)
- **Parameter grid**: `P0 in [0.75, 1.25]` and `alpha in [-0.25, 0.25]`
- **Mean-reversion comparison**: `gamma = 0.1` and `gamma = 3.0`
