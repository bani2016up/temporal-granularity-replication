import json
import math
import subprocess
import sys

import numpy as np
import pytest

from temporal_granularity.analytical import (
    generate_figure1b_limiting_curve,
    plot_figure3,
    plot_figure4,
    table1_analytical_benchmark,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_table1_analytical_benchmark_structure_and_atm_value():
    result = table1_analytical_benchmark()
    assert set(result.keys()) == {
        "primary_atm_benchmark",
        "table1",
        "table2",
        "table3",
    }

    assert len(result["table1"]) == 20
    assert len(result["table2"]) == 12
    assert len(result["table3"]) == 4

    primary = result["primary_atm_benchmark"]
    assert (
        primary["spot"],
        primary["strike"],
        primary["drift"],
        primary["volatility"],
        primary["intervals"],
    ) == (1.0, 1.0, 0.1, 0.3, 10)
    assert primary["asymptotic_rmse"] == pytest.approx(0.0334016, abs=1e-5)
    assert primary["asymptotic_rmse"] == pytest.approx(
        primary["granularity"] / math.sqrt(10)
    )
    assert primary["paper_printed_asymptotic_rmse"] == 0.0334
    assert primary["paper_printed_mc_rmse"] == 0.0327
    assert primary["repo_reference_mc_rmse"] == 0.032190
    assert primary["diff_vs_paper_asymptotic"] == pytest.approx(
        primary["asymptotic_rmse"] - 0.0334
    )
    assert primary["diff_vs_repo_mc_rmse"] == pytest.approx(
        primary["asymptotic_rmse"] - 0.032190
    )

    assert {row["spot"] for row in result["table1"]} == {0.50, 0.75, 1.00, 1.25, 1.50}
    assert {row["intervals"] for row in result["table1"]} == {10, 20, 50, 100}
    assert {row["volatility"] for row in result["table2"]} == {0.3, 0.2, 0.1}
    assert {row["intervals"] for row in result["table2"]} == {10, 20, 50, 100}
    assert {row["drift"] for row in result["table3"]} == {0.0, 0.1, 0.2, 0.3}
    assert {row["intervals"] for row in result["table3"]} == {20}

    for row in (*result["table1"], *result["table2"], *result["table3"]):
        assert row["granularity"] > 0.0
        assert row["asymptotic_rmse"] == pytest.approx(
            row["granularity"] / math.sqrt(row["intervals"])
        )


def test_generate_figure1b_limiting_curve(tmp_path):
    output_path = tmp_path / "fig1b.npz"
    summary = generate_figure1b_limiting_curve(
        output_path=output_path, path_count=500, time_steps=50, seed=2000
    )

    assert output_path.exists()
    with np.load(output_path, allow_pickle=False) as archive:
        assert set(archive.files) == {"x", "density", "metadata"}
        x = archive["x"]
        density = archive["density"]
        metadata = json.loads(archive["metadata"].item())

    assert x.shape == (401,)
    assert density.shape == (401,)
    assert np.all(np.isfinite(density))
    assert np.all(density >= 0.0)
    np.testing.assert_allclose(density, density[::-1], rtol=0, atol=1e-12)

    integral = float(np.trapezoid(density, x))
    assert integral == pytest.approx(1.0, abs=0.05)
    assert metadata == summary
    assert metadata["integral"] == pytest.approx(integral)
    assert metadata["implied_std"] > 0.0
    assert metadata["gbm_granularity"] > 0.0


def test_plot_figure3(tmp_path):
    output_path = tmp_path / "nested" / "figure3.png"
    summary = plot_figure3(output_path=output_path, sigma_points=11, mu_points=7)

    assert output_path.exists()
    raw = output_path.read_bytes()
    assert len(raw) > 1000
    assert raw[:8] == PNG_MAGIC
    assert summary["output_path"] == str(output_path)
    assert 0.0 < summary["max_g"] <= 1.0
    assert 0.0 <= summary["max_sigma"] <= 6.0
    assert 0.0 <= summary["max_mu"] <= 1.0


def test_plot_figure4(tmp_path):
    output_path = tmp_path / "nested" / "figure4.png"
    summary = plot_figure4(output_path=output_path, spot_points=7, alpha_points=7)

    assert output_path.exists()
    raw = output_path.read_bytes()
    assert len(raw) > 1000
    assert raw[:8] == PNG_MAGIC
    assert summary["output_path"] == str(output_path)
    assert summary["gamma_0_1_max_g"] > 0.0
    assert summary["gamma_3_0_max_g"] > 0.0


def test_analytical_cli_generates_all_outputs(tmp_path):
    output_dir = tmp_path / "outputs"
    command = [
        sys.executable,
        "-m",
        "temporal_granularity.analytical",
        "--output-dir",
        str(output_dir),
        "--path-count",
        "200",
        "--time-steps",
        "40",
        "--seed",
        "73",
    ]
    result = subprocess.run(command, check=True, text=True, capture_output=True)
    summary = json.loads(result.stdout)
    assert set(summary.keys()) == {"table1", "figure1b_curve", "figure3", "figure4"}

    table1_path = output_dir / "table1-analytical-benchmark.json"
    fig1b_path = output_dir / "figure1b-limiting-density-paths200-seed73.npz"
    fig3_path = output_dir / "figure3-gbm-granularity.png"
    fig4_path = output_dir / "figure4-ou-granularity.png"

    for path in (table1_path, fig1b_path, fig3_path, fig4_path):
        assert path.exists()
        assert path.stat().st_size > 0

    table1_data = json.loads(table1_path.read_text(encoding="utf-8"))
    assert set(table1_data.keys()) == {
        "primary_atm_benchmark",
        "table1",
        "table2",
        "table3",
    }
    with np.load(fig1b_path, allow_pickle=False) as archive:
        assert set(archive.files) == {"x", "density", "metadata"}
    assert fig3_path.read_bytes()[:8] == PNG_MAGIC
    assert fig4_path.read_bytes()[:8] == PNG_MAGIC
