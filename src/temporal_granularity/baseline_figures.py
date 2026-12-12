"""Empirical error distributions and RMSE sensitivity in Section 4."""

from math import sqrt

import numpy as np
from matplotlib.figure import Figure
from scipy.ndimage import gaussian_filter1d

from .granularity import limiting_density_curve
from .simulation import HEDGING_INTERVALS, TABLE2_VOLATILITIES

COLORS = ("#006e77", "#c64f21", "#6053a7", "#2775b8")
INK = "#162d42"


def panels(title, left, right):
    fig = Figure(figsize=(11.6, 4.7), layout="constrained")
    fig.suptitle(title, fontsize=15, color=INK, fontweight="bold")
    axes = fig.subplots(1, 2)
    for ax, label in zip(axes, (left, right), strict=True):
        ax.set_title(label, loc="left", fontsize=12, color=INK, pad=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#acc0c8")
        ax.tick_params(colors=INK, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e9ed")
    return fig, axes


def density(errors, grid):
    """Gaussian-smoothed histogram on an equally spaced grid of bin centers."""
    width = grid[1] - grid[0]
    # Pad the window before smoothing. Keep off-plot observations in the divisor.
    edges = grid[0] + (np.arange(-6, grid.size + 7) - 0.5) * width
    counts, _ = np.histogram(errors, bins=edges)
    return gaussian_filter1d(counts / (errors.size * width), 1.5)[6:-6]


def plot_densities(dest, atm, *, seed, limit_paths, limit_steps):
    x = np.linspace(-0.5, 0.5, 401)
    limit = limiting_density_curve(
        x, seed=seed, path_count=limit_paths, time_steps=limit_steps
    )
    raw = np.linspace(-0.1, 0.1, 401)
    fig, (a, b) = panels(
        "Figure 1   •   Terminal hedging errors",
        "(a)   Raw errors",
        "(b)   Scaled errors and limiting density",
    )
    curves = {"raw_x": raw, "scaled_x": x}
    for n, color in zip(HEDGING_INTERVALS, COLORS, strict=True):
        curves[f"raw_{n}"] = density(atm[n], raw)
        curves[f"scaled_{n}"] = density(sqrt(n) * atm[n], x)
        a.plot(raw, curves[f"raw_{n}"], label=f"N = {n}", color=color, lw=1.8)
        b.plot(x, curves[f"scaled_{n}"], label=f"N = {n}", color=color, lw=1.6, ls="--")
    b.plot(x, limit, color=INK, lw=1.7, label="Eq. (2.17)")
    a.set(
        xlim=(raw[0], raw[-1]),
        xticks=np.linspace(-0.1, 0.1, 5),
        xlabel="Payoff minus portfolio value",
    )
    b.set(xlim=(x[0], x[-1]), xlabel=r"$\sqrt{N}$ × terminal error")
    for ax in (a, b):
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Probability density")
        ax.legend(frameon=False, loc="upper right", fontsize=9)
    np.savez_compressed(
        dest / "figure1.npz",
        limiting_density=limit,
        limit_paths=limit_paths,
        limit_steps=limit_steps,
        **curves,
        seed=seed,
        path_count=len(atm[HEDGING_INTERVALS[0]]),
    )
    fig.savefig(dest / "figure1.png", dpi=180)


def plot_rmse(dest, table2, spots):
    fig, (a, b) = panels(
        "Figure 2   •   Sensitivity of hedging RMSE",
        "(a)   Hedging frequency and volatility",
        f"(b)   Initial spot for a put, N = {spots[0]['intervals']}",
    )
    for sigma, marker, color in zip(
        TABLE2_VOLATILITIES, ("x", "o", "+"), COLORS[:3], strict=True
    ):
        rows = [r for r in table2 if r["volatility"] == sigma]
        a.scatter(
            np.log10([r["intervals"] for r in rows]),
            np.log10([r["rmse"] for r in rows]),
            marker=marker,
            facecolors="none" if marker == "o" else color,
            s=64,
            color=color,
            label=f"σ = {sigma:.1f}",
            linewidths=1.8,
        )
    a.set(
        xlabel=r"$\log_{10}(N)$",
        ylabel=r"$\log_{10}(\mathrm{RMSE})$",
        xlim=(0.9, 2.1),
    )
    a.legend(frameon=False, loc="lower left", fontsize=9)
    b.scatter(
        [r["spot"] for r in spots],
        [r["put_rmse"] for r in spots],
        color=COLORS[0],
        marker="x",
        s=64,
        linewidths=1.8,
    )
    b.set(
        xlabel="Initial stock price", ylabel="Put RMSE", xticks=np.arange(0, 2.1, 0.25)
    )
    fig.savefig(dest / "figure2.png", dpi=180)
