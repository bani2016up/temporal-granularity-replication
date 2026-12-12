"""Plots for the transaction-cost extension. Rates are per side."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import ScalarFormatter

from .costs import FEES_BP, rms
from .granularity import gbm_granularity
from .sp500 import YEAR

INK = "#142e43"
TEAL = "#00776f"
RUST = "#ba4b1f"


def style(ax, title):
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=13, weight="bold")
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#acc0c8")
    ax.tick_params(colors=INK, labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e8eb")


def plot_costs(dest, summary):
    fig = Figure(figsize=(14, 4.9), layout="constrained")
    fig.suptitle(
        "Hedging error by frequency and one-way trading cost",
        fontsize=16,
        color=INK,
        weight="bold",
    )
    axes = fig.subplots(1, 3)
    samples = [
        ("gbm_252", "GBM   /   252 sessions"),
        ("gbm_20", "GBM   /   20 sessions"),
        ("sp500_20", "S&P 500 paths   /   20 sessions"),
    ]
    for ax, (sample, title) in zip(axes, samples, strict=True):
        style(ax, title)
        for bp, color, marker in [
            (0, TEAL, "o"),
            (10, "#3065a8", "s"),
            (25, "#905199", "^"),
            (50, RUST, "D"),
        ]:
            rows = [r for r in summary if r["sample"] == sample and r["fee_bp"] == bp]
            ns = [r["intervals"] for r in rows]
            values = [100 * r["rmse"] for r in rows]
            ax.plot(
                ns,
                values,
                marker=marker,
                ms=5,
                color=color,
                lw=1.6,
                label=f"{bp} bp",
                mfc="white",
                mew=1.5,
            )
        ax.set_xscale("log")
        ax.set_xticks(ns)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.minorticks_off()
        ax.set_xlabel("Hedging intervals (log scale)")
        ax.set_ylabel("RMSE (% of initial spot)")
    axes[0].legend(frameon=False, fontsize=9, ncol=2)
    fig.savefig(dest / "frequency.png", dpi=180)


def plot_holdout(dest, test, robustness):
    fig = Figure(figsize=(12, 5), layout="constrained")
    fig.suptitle(
        "S&P 500 paths   /   Does the frequency choice hold up?",
        fontsize=15,
        color=INK,
        weight="bold",
    )
    a, b = fig.subplots(1, 2)
    style(a, "2023–2025 test   /   selected schedule vs daily")
    a.axvline(0, color=INK, lw=1)
    for i, row in enumerate(test):
        a.plot(
            [100 * row["diff_low"], 100 * row["diff_high"]], [i, i], color=INK, lw=1.6
        )
        a.plot(
            100 * row["vs_daily"], i, "o", color=TEAL if row["vs_daily"] < 0 else RUST
        )
    a.set_yticks(
        range(len(test)), [f"{r['fee_bp']} bp    N = {r['selected_n']}" for r in test]
    )
    a.invert_yaxis()
    a.set_xlabel(
        "RMSE difference (% of spot), paired 95% interval\nNegative values favor the selected schedule"
    )
    style(b, "Full period   /   start-date sensitivity")
    for offset, lookback, color in [(-0.17, 60, TEAL), (0.17, 252, "#5363a1")]:
        counts = [
            sum(
                r["lookback"] == lookback
                and r["fee_bp"] == bp
                and r["intervals"] == 20
                and r["minimum"]
                for r in robustness
            )
            for bp in FEES_BP
        ]
        b.bar(
            np.arange(len(counts)) + offset,
            counts,
            width=0.32,
            label=f"{lookback}-day volatility",
            color=color,
        )
    b.set_xticks(range(len(FEES_BP)), FEES_BP)
    b.set_yticks(range(0, 21, 5))
    b.set_ylim(0, 25)
    b.set_xlabel("One-way cost (bp)")
    b.set_ylabel("Starts with daily at minimum RMSE (out of 20)")
    b.legend(frameon=False, fontsize=9, ncol=2, loc="upper center")
    fig.savefig(dest / "stability.png", dpi=180)


def plot_findings(dest, annual, slope, years, crossovers):
    """Show the zero-fee rate, fee trade-off and historical error concentration."""
    fig = Figure(figsize=(13, 4.1), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.16, h_pad=0.15)
    a, b, c = fig.subplots(1, 3)
    style(a, "1   Frictionless GBM")
    grid = np.array(annual.grid)
    a.loglog(
        grid,
        100 * gbm_granularity() / np.sqrt(grid),
        color=INK,
        ls="--",
        lw=1.8,
        label="Theory   −0.500",
    )
    a.scatter(
        grid,
        100 * rms(annual.errors),
        s=48,
        facecolors="white",
        edgecolors=TEAL,
        linewidths=2,
        zorder=3,
        label=f"Fitted   {slope:.3f}".replace("-", "−"),
    )
    a.set_xticks([1, 4, 12, 42, 126, 252])
    a.set_yticks([0.5, 1, 2, 5, 10])
    a.set_ylim(bottom=0.45)
    a.xaxis.set_major_formatter(ScalarFormatter())
    a.yaxis.set_major_formatter(ScalarFormatter())
    a.minorticks_off()
    a.set(xlabel="Intervals per year (log scale)", ylabel="RMSE, % of spot (log scale)")
    a.legend(frameon=False, loc="upper right", fontsize=10)

    style(b, "2   Trading costs in GBM")
    fees = np.arange(26)
    for n, color, ls, label in [
        (YEAR, TEAL, "-", "Daily"),
        (YEAR // 2, RUST, "--", "Every other day"),
    ]:
        j = annual.grid.index(n)
        e = annual.errors[:, j]
        k = annual.turnover[:, j] / 10_000
        curve = [np.sqrt(np.mean((e + fee * k) ** 2)) for fee in fees]
        b.plot(fees, 100 * np.array(curve), color=color, ls=ls, lw=2.5, label=label)
    b.set(
        xlabel="One-way cost (basis points)",
        ylabel="One-year RMSE, % of spot",
        xlim=(0, 25),
    )
    b.legend(frameon=False, loc="upper left", fontsize=10)
    for row in crossovers:
        fee = row["fee_bp"]
        if row["daily_n"] == YEAR and 0 <= fee <= fees[-1]:
            value = 100 * np.sqrt(np.mean(annual.net(fee)[:, -1] ** 2))
            b.vlines(fee, b.get_ylim()[0], value, color=INK, ls=":", lw=1.2)
            b.scatter(fee, value, color=INK, s=35, zorder=3)
            b.annotate(
                f"{fee:.2f} bp",
                (fee, value),
                xytext=(-19, 17),
                textcoords="offset points",
                ha="center",
                color=INK,
                weight="bold",
            )

    style(c, "3   S&P 500 paths without fees")
    shares = [100 * r["daily_sse_share"] for r in years]
    peak = int(np.argmax(shares))
    colors = [RUST if i == peak else "#538398" for i in range(len(years))]
    bars = c.bar([r["entry_year"] for r in years], shares, color=colors, width=0.72)
    c.bar_label(bars, fmt="%.1f", padding=3, fontsize=9, color=INK)
    c.set_ylim(0, 1.15 * max(shares))
    c.set(
        xlabel="Entry year of 20-session call",
        ylabel="Daily hedge · share of squared error (%)",
    )
    c.tick_params(axis="x", labelrotation=45)
    fig.savefig(dest / "findings.png", dpi=180)
