# Discrete hedging under geometric Brownian motion

[Section 4, pp. 187–191 of Bertsimas, Kogan & Lo (2000)](https://web.mit.edu/dbertsim/www/papers/Finance/When%20is%20time%20continuous.pdf#page=15)
predicts a roughly inverse-square-root relationship between RMSE and hedging
frequency. The seeded replication recovers this pattern. At unit spot and
strike with drift 0.1 and volatility 0.3, RMSE falls from 0.032190 at 10
intervals to 0.010378 at 100. The printed numerical comparisons require care.

## Reproduce

Run the [single-row check](table1-benchmark.md) first, then the baseline.

```sh
uv run --locked python -m temporal_granularity
uv run --locked python -m temporal_granularity.baseline
```

The second command writes `outputs/baseline-paths250000-seed2000-limit100000x400/`.
Repeat it with `--seed 2001` and `--seed 2002` for the two diagnostics below.
For a quick pipeline check use `--path-count 2048 --limit-paths 500 --limit-steps 50`.
The default folder name encodes all four settings. An explicit `--output-dir`
replaces that convention and rerunning there replaces files of the same name.

- `table1.csv`, `table2.csv`, `table3.csv` include all published columns,
  calculations, signed differences from the printed RMSE, simulation settings
  and standard errors. Columns prefixed with `paper_` refer to the
  [transcription](../src/temporal_granularity/paper_tables.csv) or its rounding check.
- `figure1.png` and `figure1.npz` contain the plot and density ordinates.
  Read the archive with `np.load(path, allow_pickle=False)`. Use `raw_x`
  with `raw_10` etc., and `scaled_x` with `scaled_10` etc. and `limiting_density`.
- `figure2.png` uses `table2.csv` for panel a and `figure2b.csv` for panel b.

## Experimental design

The horizon and strike are 1 and interest is zero. Default spot, physical drift
and volatility are 1, 0.1 and 0.3. The [GBM inputs](simulation-inputs.md) use
exact lognormal transitions. The [shared runner](protocol.md) hedges both
European options on identical paths. Across all table rows in the primary run,
the maximum pathwise call/put discrepancy was below 2.2 × 10⁻¹⁵.

| Exhibit | Varying parameter | Intervals | Rows | Mean absolute RMSE gap vs print |
| --- | --- | --- | ---: | ---: |
| Table 1 | Spot 0.50, 0.75, 1, 1.25, 1.50 | 10, 20, 50, 100 | 20 | 0.000128 |
| Table 2 | Volatility 0.3, 0.2, 0.1 | 10, 20, 50, 100 | 12 | 0.000098 |
| Table 3 | Drift 0, 0.1, 0.2, 0.3 | 20 | 4 | 0.000081 |

Each distinct case restarts PCG64 at seed 2000 to reproduce the standalone
benchmark. Paths within a case are independent. Rows share random draws, so
their differences require paired uncertainty analysis. The 36 rows use 31
distinct simulations. Figure 2b adds three more, for 8.5 million path
evaluations per sweep. Repeated settings reuse one result.

For signed error e (payoff less terminal portfolio), RMSE = √mean(e²).
The delta-method Monte Carlo SE is sample_sd(e²) / (2 RMSE √M) for M paths.
`delta_in_own_se` divides our RMSE minus the printed simulation by this SE.
The authors' sampling error and seed are unknown. Treat this as a scale
diagnostic only. It also ignores rounding of the published estimate.

The [independent analytical calculation](analytical-benchmarks.md) provides
a = g/√N and initial Black–Scholes prices. The paper's relative error is
100 |a − RMSE| / RMSE, using unrounded estimates here. Both price ratios use
the simulated RMSE of the corresponding option. All 36 analytical estimates
agree with the printed approximation at four decimals. Of 36 simulated RMSE
values, 15 round to the printed number. The median absolute gap is 0.000070.

## Checks on the printed comparisons

The control case gives RMSE 0.032190 (SE 0.000061), a = 0.033402 and
relative error 3.77%. The printed 0.0327 and 0.0334 imply 2.14%.
Even allowing each four-decimal number to vary by 0.00005, the implied
relative error ranges from 1.83% to 2.45%, excluding the printed 4.1%.

For every row we allow half a unit in the last displayed digit of each
input. For positive approximation and RMSE intervals, the smallest ratio
is the lower approximation divided by the upper RMSE and vice versa for
the largest. Map this interval through 100 |ratio − 1|, including zero
when the interval spans 1. The output bounds are `paper_re_min_pct` and
`paper_re_max_pct`. A zero in `paper_re_consistent` means the range misses
the printed relative error interval under ordinary nearest rounding.
This occurs in 8 Table 1 rows, 2 repeated Table 2 rows and no Table 3 rows.
The check cannot determine which input or reporting convention caused the gap.

Selected Table 1 rows with persistent discrepancies are shown below.
Both repeats use the same path count. No estimate was selected by proximity
to the paper.

| Spot | N | Printed RMSE | Seed 2000 | MC SE (2000) | Seed 2001 | Seed 2002 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.75 | 100 | 0.0082 | 0.008033 | 0.000020 | 0.008056 | 0.008038 |
| 1.00 | 10 | 0.0327 | 0.032190 | 0.000061 | 0.032109 | 0.032104 |
| 1.00 | 20 | 0.0227 | 0.022966 | 0.000044 | 0.022890 | 0.022865 |
| 1.25 | 10 | 0.0263 | 0.026032 | 0.000061 | 0.025988 | 0.026032 |
| 1.25 | 100 | 0.0087 | 0.008515 | 0.000019 | 0.008546 | 0.008525 |
| 1.50 | 50 | 0.0076 | 0.007825 | 0.000027 | 0.007852 | 0.007842 |

At unit spot, drift 0.1, volatility 0.3 and N = 20, Tables 1 and 2 give
0.0227 while Table 3 gives 0.0229. The shared estimate of 0.022966 is
6.06 and 1.51 of our SEs above these references, respectively. All original
values are retained.

## Figures and interpretation

Figure 1a overlays the four signed densities in two dimensions for readability.
Panel b scales the same errors by √N. Both use histograms with 401 bin centers
over [−0.1, 0.1] and [−0.5, 0.5], respectively, and Gaussian smoothing with
standard deviation 1.5 bins. Counts are divided by all M paths and bin width,
preserving probability outside the windows. The paper does not specify a
bandwidth. The solid line uses Eq. (2.17) via the conditional Gaussian mixture
with 100,000 paths and 400 midpoint steps in √(1 − t), replacing the paper's
Euler discretization. The integrated absolute gap on the displayed grid
(trapezoid rule) falls from 0.0431 to 0.0150 between N = 10 and 100.

Figure 2a plots base-10 logs. The fitted slopes across four frequencies
are −0.492, −0.495 and −0.512 for volatilities 0.3, 0.2 and 0.1. At N = 20,
changing volatility across this grid moves RMSE from 0.007070 to 0.022966.
Changing drift in Table 3 moves it only within 0.022042–0.022966.

Figure 2b follows the caption's RMSE definition despite the printed MSE
axis labels. We infer N = 50 from the five overlapping Table 1 points
(the peak is about 0.0145), and read the spot grid as 0 to 2 by 0.25.
The zero-spot point is the exact absorbing boundary with a cash-only hedge.
At 0.25 rare paths dominate the estimate (RMSE 0.000056, SE 0.000026),
so the normal approximation there is fragile. Absolute RMSE peaks at the
strike, whereas relative to option price it can be much larger away from
the strike. At spot 0.50 and N = 10, call RMSE exceeds nine times its premium.
