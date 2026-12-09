# First Table 1 benchmark

The seeded reference run gives **0.032190** for the root-mean-squared terminal
hedging error. Table 1 on page 188 reports **0.0327**. The other columns of
that paper row imply a value near 0.0321.

## Settings and results

The paths use exact geometric Brownian motion transitions on a uniform grid.
Spot and strike are 1, the horizon is 1, physical drift is 0.1, volatility is
0.3, the interest rate is zero, and there are 10 hedging intervals. The
reference generator draws independent standard normals in path order using
NumPy's PCG64. This is a locally generated reference sample.

| Seed | Paths | Call RMSE | Monte Carlo standard error |
| ---: | ---: | ---: | ---: |
| 2000 (primary) | 250,000 | 0.032190 | 0.000061 |
| 2001 (repeat) | 250,000 | 0.032109 | 0.000061 |
| 2002 (repeat) | 250,000 | 0.032104 | 0.000060 |

On the primary run, call and put RMSE agree to the displayed precision.
Dividing either RMSE by the initial option price gives 0.26997. Using the
paper's rounded approximation of 0.0334 gives a relative error of 3.76%.
The maximum absolute difference in their errors on identical paths was
below `8e-16`. For terminal errors `e`, the reported standard error is
`sample_sd(e²) / (2 × RMSE × sqrt(path_count))` under independent paths.

Run `uv run --locked python -m temporal_granularity` to recreate both arrays
and their metadata. Use `--seed 2001` or `--seed 2002` for the diagnostic repeats.
The [handoff instructions](../README.md#run-the-table-1-benchmark) show how to read an archive.

## Comparison with the published row

The primary estimate is 0.000510 below the published simulation, about
8.4 standard errors of our own run. The authors' seed and sampling
uncertainty are unknown. That ratio uses only our sampling uncertainty.

Two checks on the printed row give useful context.

- The paper reports RMSE divided by the option price as 0.269. Multiplying
  by the Black–Scholes price of 0.119235 gives an implied RMSE of 0.03207.
- The paper reports an asymptotic approximation of 0.0334 and a relative
  error of 4.1%. Using the printed RMSE of 0.0327 in the paper's relative
  error formula gives 2.14%.

The published columns disagree even allowing for their printed precision.
The source of the discrepancy is unresolved. The 0.0334 benchmark here is
the paper's analytical value. An independent evaluation of Eq. (3.2)
belongs to the analytical replication.

[Bertsimas, Kogan, and Lo (2000), Table 1 and Eqs. (2.5)–(2.9)](https://web.mit.edu/dbertsim/www/papers/Finance/When%20is%20time%20continuous.pdf#page=16)
