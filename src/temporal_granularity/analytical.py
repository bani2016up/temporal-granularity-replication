"""Analytical temporal granularity benchmarks, limiting curve, and Figures 3-4."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray
from scipy.special import ndtr

from .granularity import (
    gbm_asymptotic_rmse,
    gbm_granularity,
    limiting_density_curve,
    ou_granularity,
)

# Reference ATM benchmark values at P0 = K = 1, mu = 0.1, sigma = 0.3, N = 10.
PAPER_ATM_N10_ASYMPTOTIC_RMSE = 0.0334
PAPER_ATM_N10_MC_RMSE = 0.0327
REPO_ATM_N10_REFERENCE_MC_RMSE = 0.032190

TABLE1_SPOTS = (0.50, 0.75, 1.00, 1.25, 1.50)
TABLE1_INTERVALS = (10, 20, 50, 100)
TABLE2_VOLATILITIES = (0.3, 0.2, 0.1)
TABLE2_INTERVALS = (10, 20, 50, 100)
TABLE3_DRIFTS = (0.0, 0.1, 0.2, 0.3)
TABLE3_INTERVALS = 20

PAPER_TABLE1_ATM = {
    10: (0.0327, 0.0334),
    20: (0.0227, 0.0236),
    50: (0.0145, 0.0149),
    100: (0.0104, 0.0106),
}


def _bs_zero_rate_prices(
    *, spot: float, strike: float, volatility: float
) -> tuple[float, float]:
    """Return Black-Scholes European call and put prices at zero interest rate."""
    d1 = log(spot / strike) / volatility + 0.5 * volatility
    d2 = d1 - volatility
    call_price = float(spot * ndtr(d1) - strike * ndtr(d2))
    put_price = float(call_price - spot + strike)
    return call_price, put_price


def _benchmark_row(
    *,
    spot: float,
    strike: float,
    drift: float,
    volatility: float,
    intervals: int,
) -> dict[str, Any]:
    """Compute Eq. (3.2) granularity, asymptotic RMSE, and price-scaled ratios."""
    granularity = float(
        gbm_granularity(spot=spot, strike=strike, drift=drift, volatility=volatility)
    )
    asymptotic_rmse = float(
        gbm_asymptotic_rmse(
            intervals=intervals,
            spot=spot,
            strike=strike,
            drift=drift,
            volatility=volatility,
        )
    )
    call_price, put_price = _bs_zero_rate_prices(
        spot=spot, strike=strike, volatility=volatility
    )
    return {
        "spot": spot,
        "strike": strike,
        "drift": drift,
        "volatility": volatility,
        "intervals": intervals,
        "granularity": granularity,
        "asymptotic_rmse": asymptotic_rmse,
        "initial_call_price": call_price,
        "initial_put_price": put_price,
        "asymptotic_rmse_over_call_price": asymptotic_rmse / call_price,
        "asymptotic_rmse_over_put_price": asymptotic_rmse / put_price,
    }


def _save_json_atomically(payload: dict[str, Any], output_path: Path) -> None:
    """Write formatted JSON atomically via a same-directory temporary file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with TemporaryDirectory(dir=output_path.parent) as temp_dir:
        temp_file = Path(temp_dir) / "data.json"
        temp_file.write_text(serialized, encoding="utf-8")
        temp_file.replace(output_path)


def _save_figure_atomically(fig: Figure, output_path: Path, *, dpi: int = 200) -> None:
    """Render a Matplotlib Figure to PNG atomically via a temporary file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as temp_dir:
        temp_file = Path(temp_dir) / "figure.png"
        fig.savefig(temp_file, format="png", dpi=dpi, bbox_inches="tight")
        temp_file.replace(output_path)


def table1_analytical_benchmark() -> dict[str, Any]:
    """Compute independent Eq. (3.2) predictions for Tables 1-3 and ATM benchmark."""
    table1_rows = [
        _benchmark_row(
            spot=spot, strike=1.0, drift=0.1, volatility=0.3, intervals=intervals
        )
        for spot in TABLE1_SPOTS
        for intervals in TABLE1_INTERVALS
    ]
    for row in table1_rows:
        if row["spot"] == 1.0 and row["intervals"] in PAPER_TABLE1_ATM:
            paper_mc, paper_asym = PAPER_TABLE1_ATM[row["intervals"]]
            row["paper_table1_mc_rmse"] = paper_mc
            row["paper_table1_asymptotic_rmse"] = paper_asym

    table2_rows = [
        _benchmark_row(
            spot=1.0,
            strike=1.0,
            drift=0.1,
            volatility=volatility,
            intervals=intervals,
        )
        for volatility in TABLE2_VOLATILITIES
        for intervals in TABLE2_INTERVALS
    ]

    table3_rows = [
        _benchmark_row(
            spot=1.0,
            strike=1.0,
            drift=drift,
            volatility=0.3,
            intervals=TABLE3_INTERVALS,
        )
        for drift in TABLE3_DRIFTS
    ]

    atm_n10 = next(
        row for row in table1_rows if row["spot"] == 1.0 and row["intervals"] == 10
    )
    rmse_atm = atm_n10["asymptotic_rmse"]
    primary_atm_benchmark = {
        **atm_n10,
        "paper_printed_asymptotic_rmse": PAPER_ATM_N10_ASYMPTOTIC_RMSE,
        "paper_printed_mc_rmse": PAPER_ATM_N10_MC_RMSE,
        "repo_reference_mc_rmse": REPO_ATM_N10_REFERENCE_MC_RMSE,
        "diff_vs_paper_asymptotic": rmse_atm - PAPER_ATM_N10_ASYMPTOTIC_RMSE,
        "abs_diff_vs_paper_asymptotic": abs(rmse_atm - PAPER_ATM_N10_ASYMPTOTIC_RMSE),
        "relative_diff_pct_vs_paper_asymptotic": (
            100.0
            * abs(rmse_atm - PAPER_ATM_N10_ASYMPTOTIC_RMSE)
            / PAPER_ATM_N10_ASYMPTOTIC_RMSE
        ),
        "diff_vs_repo_mc_rmse": rmse_atm - REPO_ATM_N10_REFERENCE_MC_RMSE,
        "relative_error_pct_vs_repo_mc": (
            100.0
            * abs(rmse_atm - REPO_ATM_N10_REFERENCE_MC_RMSE)
            / REPO_ATM_N10_REFERENCE_MC_RMSE
        ),
        "relative_error_pct_vs_paper_mc": (
            100.0 * abs(rmse_atm - PAPER_ATM_N10_MC_RMSE) / PAPER_ATM_N10_MC_RMSE
        ),
    }

    return {
        "primary_atm_benchmark": primary_atm_benchmark,
        "table1": table1_rows,
        "table2": table2_rows,
        "table3": table3_rows,
    }


def generate_figure1b_limiting_curve(
    *,
    output_path: Path,
    path_count: int = 100_000,
    time_steps: int = 400,
    seed: int = 2000,
    x_min: float = -0.5,
    x_max: float = 0.5,
    num_points: int = 401,
) -> dict[str, Any]:
    """Compute Figure 1b limiting density curve and save arrays + metadata atomically."""
    if num_points < 2:
        raise ValueError("num_points must be at least 2")
    if x_min >= x_max:
        raise ValueError("x_min must be strictly less than x_max")

    destination = Path(output_path)
    x = np.linspace(x_min, x_max, num_points, dtype=np.float64)
    density = np.asarray(
        limiting_density_curve(
            x,
            spot=1.0,
            strike=1.0,
            drift=0.1,
            volatility=0.3,
            path_count=path_count,
            time_steps=time_steps,
            seed=seed,
        ),
        dtype=np.float64,
    )

    integral = float(np.trapezoid(density, x))
    mean = float(np.trapezoid(x * density, x))
    second_moment = float(np.trapezoid((x**2) * density, x))
    implied_std = float(np.sqrt(max(second_moment - mean**2, 0.0)))
    granularity = float(
        gbm_granularity(spot=1.0, strike=1.0, drift=0.1, volatility=0.3)
    )
    std_diff = implied_std - granularity
    max_asymmetry = float(np.max(np.abs(density - density[::-1])))

    report: dict[str, Any] = {
        "exhibit": "Figure 1b",
        "spot": 1.0,
        "strike": 1.0,
        "drift": 0.1,
        "volatility": 0.3,
        "path_count": path_count,
        "time_steps": time_steps,
        "seed": seed,
        "x_min": float(x_min),
        "x_max": float(x_max),
        "num_points": num_points,
        "integral": integral,
        "mean": mean,
        "second_moment": second_moment,
        "implied_std": implied_std,
        "gbm_granularity": granularity,
        "std_diff": std_diff,
        "relative_std_diff_pct": 100.0 * abs(std_diff) / granularity,
        "max_asymmetry": max_asymmetry,
        "peak_density": float(np.max(density)),
        "output_path": str(destination),
    }

    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata = json.dumps(report, indent=2, allow_nan=False)
    with TemporaryDirectory(dir=destination.parent) as temp_dir:
        archive = Path(temp_dir) / "curve.npz"
        np.savez_compressed(archive, x=x, density=density, metadata=metadata)
        archive.replace(destination)
    return report


def _plot_3d_surface(
    ax: Any,
    x_grid: NDArray[np.float64],
    y_grid: NDArray[np.float64],
    z_grid: NDArray[np.float64],
    *,
    xlabel: str,
    ylabel: str,
    zlabel: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    zlim: tuple[float, float],
    title: str | None = None,
    xticks: Sequence[float] | None = None,
    yticks: Sequence[float] | None = None,
) -> None:
    """Render a consistent wireframe-accented 3D surface on a 3D subplot."""
    ax.plot_surface(
        x_grid,
        y_grid,
        z_grid,
        cmap="viridis",
        edgecolor="#222222",
        linewidth=0.35,
        alpha=0.92,
        antialiased=True,
    )
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_zlim(*zlim)
    if xticks is not None:
        ax.set_xticks(list(xticks))
    if yticks is not None:
        ax.set_yticks(list(yticks))
    ax.set_xlabel(xlabel, labelpad=8)
    ax.set_ylabel(ylabel, labelpad=8)
    ax.set_zlabel(zlabel, labelpad=8)
    if title is not None:
        ax.set_title(title, fontsize=10, pad=10)
    ax.view_init(elev=25, azim=-125)


def plot_figure3(
    *,
    output_path: Path,
    sigma_points: int = 31,
    mu_points: int = 21,
) -> dict[str, Any]:
    """Evaluate and plot Paper Figure 3 (GBM temporal granularity surface)."""
    if sigma_points < 2 or mu_points < 2:
        raise ValueError("sigma_points and mu_points must be at least 2")

    destination = Path(output_path)
    sigmas = np.linspace(0.0, 6.0, sigma_points, dtype=np.float64)
    mus = np.linspace(0.0, 1.0, mu_points, dtype=np.float64)
    sigma_grid, mu_grid = np.meshgrid(sigmas, mus, indexing="xy")
    g_grid = np.zeros_like(sigma_grid)

    for row_idx in range(mu_points):
        mu_val = float(mus[row_idx])
        for col_idx in range(sigma_points):
            sigma_val = float(sigmas[col_idx])
            if sigma_val > 0.0:
                g_grid[row_idx, col_idx] = gbm_granularity(
                    spot=1.0,
                    strike=1.0,
                    drift=mu_val,
                    volatility=sigma_val,
                )

    max_row, max_col = np.unravel_index(int(np.argmax(g_grid)), g_grid.shape)
    max_g = float(g_grid[max_row, max_col])
    max_sigma = float(sigma_grid[max_row, max_col])
    max_mu = float(mu_grid[max_row, max_col])

    fig = Figure(figsize=(8.5, 6.2))
    FigureCanvasAgg(fig)
    try:
        ax = fig.add_subplot(111, projection="3d")
        _plot_3d_surface(
            ax,
            sigma_grid,
            mu_grid,
            g_grid,
            xlabel="σ",
            ylabel="μ",
            zlabel="g",
            xlim=(0.0, 6.0),
            ylim=(0.0, 1.0),
            zlim=(0.0, 1.0),
            title="Eq. (3.2) at P₀ = 1.0, K = 1.0, T = 1, r = 0",
        )
        fig.suptitle(
            "Figure 3: Geometric Brownian Motion Temporal Granularity g(σ, μ)",
            fontsize=12,
        )
        _save_figure_atomically(fig, destination)
    finally:
        fig.clear()

    return {
        "exhibit": "Figure 3",
        "spot": 1.0,
        "strike": 1.0,
        "sigma_points": sigma_points,
        "mu_points": mu_points,
        "max_g": max_g,
        "max_sigma": max_sigma,
        "max_mu": max_mu,
        "output_path": str(destination),
    }


def _evaluate_ou_grid(
    *,
    spots: NDArray[np.float64],
    alphas: NDArray[np.float64],
    mean_reversion: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate OU granularity across a (spot, alpha) meshgrid for Figure 4."""
    spot_grid, alpha_grid = np.meshgrid(spots, alphas, indexing="xy")
    g_grid = np.zeros_like(spot_grid)
    for row_idx in range(alphas.size):
        alpha_val = float(alphas[row_idx])
        for col_idx in range(spots.size):
            g_grid[row_idx, col_idx] = ou_granularity(
                spot=float(spots[col_idx]),
                strike=1.0,
                drift=0.05,
                volatility=0.2,
                alpha=alpha_val,
                mean_reversion=mean_reversion,
            )
    return spot_grid, alpha_grid, g_grid


def plot_figure4(
    *,
    output_path: Path,
    spot_points: int = 11,
    alpha_points: int = 11,
) -> dict[str, Any]:
    """Evaluate and plot Paper Figure 4 (OU temporal granularity for γ = 0.1, 3.0)."""
    if spot_points < 2 or alpha_points < 2:
        raise ValueError("spot_points and alpha_points must be at least 2")

    destination = Path(output_path)
    spots = np.linspace(0.75, 1.25, spot_points, dtype=np.float64)
    alphas = np.linspace(-0.25, 0.25, alpha_points, dtype=np.float64)

    spot_grid, alpha_grid, g_grid_01 = _evaluate_ou_grid(
        spots=spots, alphas=alphas, mean_reversion=0.1
    )
    _, _, g_grid_30 = _evaluate_ou_grid(spots=spots, alphas=alphas, mean_reversion=3.0)

    fig = Figure(figsize=(13.5, 5.8))
    FigureCanvasAgg(fig)
    try:
        panels = [
            (1, "(a) γ = 0.1", g_grid_01),
            (2, "(b) γ = 3.0", g_grid_30),
        ]
        for idx, title, z_grid in panels:
            ax = fig.add_subplot(1, 2, idx, projection="3d")
            _plot_3d_surface(
                ax,
                spot_grid,
                alpha_grid,
                z_grid,
                xlabel="P₀",
                ylabel="α",
                zlabel="g",
                xlim=(0.75, 1.25),
                ylim=(-0.25, 0.25),
                zlim=(0.0, 0.1),
                xticks=(0.8, 1.0, 1.2),
                yticks=(-0.2, 0.0, 0.2),
                title=title,
            )
        fig.suptitle(
            "Figure 4: Log-Price OU Temporal Granularity (K = 1.0, μ = 0.05, σ = 0.2)",
            fontsize=12,
        )
        fig.subplots_adjust(left=0.04, right=0.96, bottom=0.08, top=0.86, wspace=0.15)
        _save_figure_atomically(fig, destination)
    finally:
        fig.clear()

    return {
        "exhibit": "Figure 4",
        "strike": 1.0,
        "drift": 0.05,
        "volatility": 0.2,
        "spot_points": spot_points,
        "alpha_points": alpha_points,
        "gamma_0_1_max_g": float(np.max(g_grid_01)),
        "gamma_3_0_max_g": float(np.max(g_grid_30)),
        "output_path": str(destination),
    }


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for analytical benchmarks, limiting curve, and Figures 3-4."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--table1", action="store_true")
    parser.add_argument("--figure1b-curve", action="store_true")
    parser.add_argument("--figure3", action="store_true")
    parser.add_argument("--figure4", action="store_true")
    parser.add_argument("--path-count", type=int, default=100_000)
    parser.add_argument("--time-steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=2000)
    args = parser.parse_args(argv)

    run_all = args.all or not (
        args.table1 or args.figure1b_curve or args.figure3 or args.figure4
    )
    run_table1 = run_all or args.table1
    run_figure1b = run_all or args.figure1b_curve
    run_figure3 = run_all or args.figure3
    run_figure4 = run_all or args.figure4

    summary: dict[str, Any] = {}
    try:
        if run_table1:
            table1_report = table1_analytical_benchmark()
            table1_path = args.output_dir / "table1-analytical-benchmark.json"
            _save_json_atomically(table1_report, table1_path)
            summary["table1"] = {
                "output_path": str(table1_path),
                "primary_atm_benchmark": table1_report["primary_atm_benchmark"],
                "row_counts": {
                    "table1": len(table1_report["table1"]),
                    "table2": len(table1_report["table2"]),
                    "table3": len(table1_report["table3"]),
                },
            }
        if run_figure1b:
            fig1b_path = (
                args.output_dir
                / f"figure1b-limiting-density-paths{args.path_count}-seed{args.seed}.npz"
            )
            summary["figure1b_curve"] = generate_figure1b_limiting_curve(
                output_path=fig1b_path,
                path_count=args.path_count,
                time_steps=args.time_steps,
                seed=args.seed,
            )
        if run_figure3:
            summary["figure3"] = plot_figure3(
                output_path=args.output_dir / "figure3-gbm-granularity.png"
            )
        if run_figure4:
            summary["figure4"] = plot_figure4(
                output_path=args.output_dir / "figure4-ou-granularity.png"
            )
    except ValueError as exc:
        parser.error(str(exc))

    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
