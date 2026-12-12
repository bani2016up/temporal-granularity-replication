"""Plots for the transaction-cost extension. Rates are per side."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import ScalarFormatter

from .costs import FEES_BP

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
