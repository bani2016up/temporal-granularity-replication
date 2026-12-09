# Replication protocol

## Research question

The paper predicts that the root-mean-squared terminal hedging error is
approximately `g / sqrt(N)`. Here `N` counts equally spaced hedging intervals,
and `g` is the temporal granularity of the option and price process.
Section 4 compares this analytical prediction with discrete delta hedging on
simulated price paths. It requires no historical market data.

## First benchmark

Use the paper's unit time horizon, zero interest rate, European call and put,
and geometric Brownian motion. Start with spot and strike both 1, physical
drift 0.1, volatility 0.3, and 10 hedging intervals. Initialize the
self-financing portfolio at the option price and rebalance using the delta
at the start of each interval. Terminal error is payoff minus final portfolio value.

Table 1 reports a simulated RMSE of **0.0327** over 250,000 paths and an
asymptotic approximation of **0.0334**. Record the seed and Monte Carlo
standard error when comparing the simulated estimate with this rounded
reference. On identical paths, call and put terminal errors should agree
to numerical precision.

## Hedging engine contract

The engine consumes one batch of observed stock-price paths on the paper's
equally spaced grid from 0 to 1. Its Python entry point is
`temporal_granularity.hedging.terminal_errors(paths, *, strike, volatility, kind)`.

| Input or output | Meaning |
| --- | --- |
| `paths` | Real, finite, positive stock prices. Each row is one path. For `N >= 1` intervals, each row has `N + 1` observations including initial spot and expiry. Supply at least one path. |
| `strike`, `volatility` | Finite, positive scalars shared by the batch. Volatility is the diffusion coefficient used in the Black–Scholes hedge. Physical drift belongs to the path generator. |
| `kind` | European `"call"` or `"put"`. The cash account earns zero interest. |
| Return value | One float64 terminal error per input row, in the same order and price units. A positive value means the portfolio fell short of the payoff. |

For example, `[[1.0, 1.2, 0.9]]` is one path with two intervals. The
engine sets delta at times 0 and 0.5. At time 1 it settles the payoff.
Splitting a batch or changing another row must preserve the error on this path.

## Paper exhibits

| Exhibit | Reproduction target |
| --- | --- |
| Table 1 | Vary initial spot and hedging frequency. Compare simulated RMSE, the analytical approximation, and RMSE relative to each option price. |
| Table 2 | Vary volatility and hedging frequency at unit spot and strike. |
| Table 3 | Vary physical drift at 20 hedging intervals and volatility 0.3. |
| Figure 1 | Plot raw and scaled terminal-error densities for 10, 20, 50, and 100 intervals. Overlay the limiting density from Eq. (2.17) in panel b. |
| Figure 2 | Plot RMSE against frequency on log-log axes and against initial spot for the put. |
| Figure 3 | Evaluate geometric Brownian motion granularity over volatility and drift using Eq. (3.2). |
| Figure 4 | Evaluate log-price Ornstein–Uhlenbeck granularity over initial spot and trend intercept using Eq. (3.5). Compare mean-reversion speeds 0.1 and 3.0. |

Use 250,000 simulated paths per parameter setting for the published Monte Carlo
comparisons. Smaller runs can verify the implementation before the full sweep.
Save the exact settings alongside each result and report any departures from
the paper when comparing exhibits.
