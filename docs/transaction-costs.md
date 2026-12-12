# How often should a delta hedge trade when trades cost money?

[Experiment #4](https://github.com/bani2016up/temporal-granularity-replication/issues/4)
extends the [frictionless replication](baseline.md). We keep the original
Black–Scholes delta rule and charge for trading the underlying. We also replace
simulated prices with historical S&P 500 closes for a synthetic 20-session call.

## Three findings for the presentation

1. **Replication.** The frictionless one-year GBM simulation gives a slope of
   **−0.498** for log RMSE against log frequency, close to the paper’s −0.5.
2. **Trading costs.** At 25 bp per side, switching from daily to alternate-day
   hedging reduces one-year RMSE by **11.3%**. Without fees it increases error.
3. **Historical paths.** The 12 contracts opened in 2020 account for **63.9%**
   of the daily hedge’s total squared error without fees. The frequency that
   performed best before 2023 loses to daily hedging at low costs in 2023–2025.

![One-year GBM scaling and cost crossover, followed by the historical share of squared error by entry year](figures/hedging-findings.png)

### How closely does RMSE follow the paper’s scaling law?

The [paper](https://web.mit.edu/dbertsim/www/papers/Finance/When%20is%20time%20continuous.pdf#page=11)
predicts RMSE of approximately g/√N at high frequency. We fit an intercept and
slope by ordinary least squares to log RMSE versus log N, giving each tested
frequency equal weight. The one-year result uses the extended eight-point grid
from 1 to 252 intervals. The original four-frequency replication is in the
[baseline report](baseline.md#figures-and-interpretation).

On the same six-point 20-session grid the simulated slope is −0.465 and
the historical slope is −0.113. These are descriptive fits over a finite
range. The historical experiment also changes the price process and uses
estimated volatility. Its slope alone cannot test the asymptotic GBM result.

### When does trading less often help?

For the one-year simulated call at 25 basis points (bp) per side, hedging
every second session lowers RMSE
from 1.794% to 1.591% of initial spot, an 11.3% relative reduction. Without
fees the same switch raises RMSE from 0.658% to 0.928%. Turnover falls from
6.34 to 4.86 times initial spot. One bp equals 0.01% of the stock value traded.

The table reports the number of intervals N with the lowest observed RMSE
on each grid. N = 1 means opening the hedge and holding it to expiry. The last
column counts how often daily hedging wins if we shift the first historical
entry by 0 to 19 sessions. These offsets share observations.

| Fee, bp | GBM, 252 sessions | GBM, 20 sessions | S&P 500, 20 sessions | Daily wins, 60-day lookback |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 252 | 20 | 10 | 14/20 |
| 1 | 252 | 20 | 10 | 14/20 |
| 5 | 252 | 20 | 10 | 14/20 |
| 10 | 252 | 20 | 10 | 13/20 |
| 25 | 126 | 20 | 10 | 10/20 |
| 50 | 42 | 10 | 5 | 1/20 |
| 100 | 21 | 5 | 1 | 0/20 |

These are descriptive minima on a finite grid. At 50 bp in the one-year
simulation, N = 42 and N = 63 are close (2.415% and 2.417%). The three seeds
give the same simulated choices. The two highest rates are stress tests.
We make no claim that any rate matches historical execution costs.

### At what fee do daily and alternate-day hedges tie?

This follow-up compares two fixed schedules. With b in bp, let e be the
frictionless payoff shortfall and k be gross traded notional divided by
10,000. The MSE at each frequency is exactly
`mean(e²) + 2 b mean(e k) + b² mean(k²)`. We solve the quadratic difference
between daily and alternate-day MSE for roots in [0, 100]. At a simple root,
the Monte Carlo SE is the SE of the paired squared-error difference divided
by the absolute slope of its sample mean. The threshold is specific to these
two policies, parameters and fee convention.

| GBM maturity | Seed 2000, bp | MC SE, bp | Seed 2001 | Seed 2002 |
| --- | ---: | ---: | ---: | ---: |
| 252 sessions | 15.58 | 0.07 | 15.63 | 15.57 |
| 20 sessions | 44.13 | 0.25 | 44.34 | 44.56 |

Daily hedging wins below the respective crossing. The estimated thresholds
measure model behavior. They exclude uncertainty about market parameters.

### How much does one year change the result?

This exploratory check uses the primary 60-session lookback and no fees.
For each entry year, omit its contracts from the RMSE calculation and retain
the original volatility estimates and dates for all others. This preserves
the historical paths. The primary estimates still include every contract.

| Intervals over 20 sessions | GBM | S&P 500, all 100 | S&P 500, excluding 12 entries in 2020 |
| ---: | ---: | ---: | ---: |
| 1 | 2.593% | 1.453% | 1.093% |
| 2 | 1.890% | 1.666% | 1.142% |
| 4 | 1.375% | 1.523% | 0.947% |
| 5 | 1.240% | 1.245% | 0.979% |
| 10 | 0.895% | **1.155%** | 0.844% |
| 20 | **0.644%** | 1.160% | **0.743%** |

Values are RMSE as a percentage of initial spot. The daily hedge on the
February 28 – March 27, 2020 contract alone contributes 24.0% of the sum
of squared errors across all 100 contracts. Omitting 2020 changes the
daily vs alternate-day gap more than omitting any other entry year.
The full-sample gap is small relative to uncertainty. Treat the reversal
as sensitivity to sample composition, without attributing it to a specific cause.

### Does the historical choice survive a time split?

On the 100 primary contracts, without fees, hedging every second session
edges out daily hedging by only 0.005 percentage points of spot. The paired
95% interval for the difference spans −0.157 to +0.160 points.
With a 252-session volatility lookback daily wins on 15/20 starts without fees
and 2/20 at 50 bp. The primary start alone gives a misleadingly precise ranking.

For each fee we select N on 62 contracts expiring before 2023, skip the one
crossing the cutoff, and apply that same N to the 37 contracts starting
in 2023–2025. All RMSEs below are percentages of initial spot. The difference
is selected minus daily, in percentage points. Negative values favor selection.

| Fee, bp | Selected N | Test RMSE | Daily RMSE | Difference | Paired 95% interval |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 10 | 0.915 | 0.726 | +0.189 | [+0.034, +0.377] |
| 1 | 10 | 0.915 | 0.724 | +0.191 | [+0.035, +0.378] |
| 5 | 10 | 0.921 | 0.725 | +0.196 | [+0.039, +0.382] |
| 10 | 10 | 0.940 | 0.746 | +0.194 | [+0.035, +0.381] |
| 25 | 10 | 1.065 | 0.915 | +0.150 | [−0.016, +0.344] |
| 50 | 5 | 1.420 | 1.393 | +0.028 | [−0.343, +0.443] |
| 100 | 1 | 1.316 | 2.554 | −1.239 | [−1.664, −0.886] |

The selected policy loses at low costs. At 25 and 50 bp the intervals
include zero. Only the extreme 100 bp case clearly favors trading less
in this split. This is a retrospective test with few contracts.

## Methods and limits

- **Contract.** A cash-settled European call written at the money starts
  at spot and strike 1. Its premium is the frictionless Black–Scholes value.
  Both rates and dividends are zero. Assume execution at the sampled close
  and no additional slippage. For price S and shares Δ the stock turnover is
  `S₀ |Δ₀| + Σ Sᵢ |Δᵢ − Δᵢ₋₁| + Sₙ |Δₙ₋₁|`. The sum covers interior dates.
  No fee is charged on the option. At zero rates each cost simply adds to
  terminal shortfall. Costs can offset a pre-existing hedge surplus on a path,
  so RMSE can fall slightly even while mean shortfall rises.
- **Simulation.** Use 250,000 exact geometric Brownian motion paths per
  horizon with annual drift 0.1 and volatility 0.3. Each restarts PCG64 at
  seed 2000. For D sessions scale drift by D/252 and volatility by √(D/252).
  Subsample the same daily price paths at N = 1, 4, 12, 21, 42, 63, 126, 252
  for D = 252 and N = 1, 2, 4, 5, 10, 20 for D = 20. Both historical and
  simulated 20-session experiments share the latter schedule. The GBM
  coefficients come from the paper and are not calibrated to the index.
- **History.** S&P Dow Jones Indices LLC, [S&P 500 (SP500) via FRED](https://fred.stlouisfed.org/series/SP500),
  downloaded December 12, 2026. These are price-index closes without
  dividends. The index is a proxy for underlying exposure. Option prices,
  deltas and fees are modeled. No historical options quotes or trade fills
  enter this test. Differences from GBM include volatility estimation,
  parameter differences and market dynamics.
- **Sampling.** The [fixed query](https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500&cosd=2017-01-01&coed=2025-12-31)
  yields 2,262 closes from January 3, 2017 through December 31, 2025.
  Drop 85 missing observations, with no interpolation. Reserve 252 prior
  log returns for both lookbacks. Entry starts January 4, 2018 and the last
  complete primary window expires December 18, 2025. Adjacent contracts
  share an endpoint and no returns. Divide prices by the entry close.
  Fix volatility at the sample SD of 60 daily log returns through the
  previous close times √20. Repeat with 252 returns and all 20 offsets.
  Ignore incomplete final windows. Trading time counts sessions equally.
- **Uncertainty.** For independent simulated paths use delta-method
  intervals, subtracting the daily RMSE influence term on each path for
  paired contrasts. For history draw 5,000 circular moving-block samples
  with blocks of four consecutive contracts, shared across schedules
  and fees. Use percentile intervals, conditional on the selected schedule
  for the test period. Four contracts span the main volatility lookback.
  Intervals are pointwise, with no correction for searching a grid. They
  do not capture all regime changes or the uncertainty of policy selection.

## Reproduce

From the repository root with the locked environment installed, run

```sh
uv run --locked python -m temporal_granularity.extension --download
uv run --locked python -m temporal_granularity.extension --seed 2001
uv run --locked python -m temporal_granularity.extension --seed 2002
uv run --locked pytest -q
```

The first command caches the CSV under ignored `data/`. FRED provides a rolling
history. Retain your permitted local copy to reproduce the experiment after
the earliest dates roll off. Use `--data PATH` for that file. The loader
checks a SHA-256 digest of dated closes with two decimals and fails on
changes. Raw S&P 500 data are excluded from Git. For a smoke test add
`--path-count 1024`. This changes only the simulated sample size.

Each run writes to `outputs/costs-paths250000-seed2000/` or the corresponding
count and seed. The historical paths stay fixed on repeat runs. The seed
affects their bootstrap intervals only. In CSV files amounts are fractions
of the initial spot and the fee column is in bp.

| File | Contents |
| --- | --- |
| `findings.png` | Three-panel summary for the presentation (seed 2000 shown above) |
| `zero-fee-slopes.json` | Log-log slopes for the two GBM horizons and the historical sample |
| `year-influence.csv` | Daily hedge squared-error shares, largest contract per entry year and zero-fee RMSE after each omission |
| `settings.json` | Input digest, dates, grids and simulation settings |
| `estimates.csv` | All 140 cases, turnover, costs, signed shortfall, RMSE, uncertainty and paired differences vs daily |
| `crossovers.json` | Pairwise GBM thresholds in the tested range and Monte Carlo SEs |
| `holdout.csv` | Training choices and test comparisons by fee |
| `sensitivity.csv` | All historical offsets and lookbacks, 1,680 rows |
| `frequency.png`, `stability.png` | Frequency curves and historical stability checks |
