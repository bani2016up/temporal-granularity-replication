import json
import subprocess
import sys

import numpy as np
import pytest


@pytest.mark.parametrize("intervals", [10, 20, 50, 100])
def test_handoff_command_writes_aligned_errors_and_recomputable_summary(
    tmp_path, intervals
):
    command = [
        sys.executable,
        "-m",
        "temporal_granularity",
        "--intervals",
        str(intervals),
        "--path-count",
        "40",
        "--seed",
        "73",
    ]
    result = subprocess.run(
        command, cwd=tmp_path, check=True, text=True, capture_output=True
    )
    output = tmp_path / "outputs" / f"table1-n{intervals}-paths40-seed73.npz"
    with np.load(output, allow_pickle=False) as run:
        report = json.loads(run["metadata"].item())
        assert report == json.loads(result.stdout.split("\nSaved ")[0])
        assert (report["intervals"], report["path_count"], report["seed"]) == (
            intervals,
            40,
            73,
        )
        assert report["path_source"] == "seeded_reference_gbm"
        assert report["rng"] == "PCG64"
        assert report["paper_table1"]["rmse"] > 0
        rmse = report["call"]["rmse"]
        approximation = report["paper_table1"]["asymptotic_rmse"]
        assert report[
            "relative_error_pct_using_printed_approximation"
        ] == pytest.approx(100 * abs(approximation - rmse) / rmse)
        assert report["initial_option_price"] == pytest.approx(0.119235384740485)
        for kind in ("call", "put"):
            errors = run[f"{kind}_errors"]
            assert errors.shape == (40,)
            squared = errors**2
            rmse = np.sqrt(np.mean(squared))
            se = np.std(squared, ddof=1) / (2 * rmse * np.sqrt(len(errors)))
            assert report[kind]["rmse"] == pytest.approx(rmse)
            assert report[kind]["mc_standard_error"] == pytest.approx(se)
            assert report[kind]["rmse_over_price"] == pytest.approx(
                rmse / report["initial_option_price"]
            )
        np.testing.assert_allclose(
            run["call_errors"], run["put_errors"], rtol=0, atol=1e-14
        )


def test_invalid_run_preserves_existing_destination(tmp_path):
    output = tmp_path / "keep.npz"
    output.write_bytes(b"previous run")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "temporal_granularity",
            "--path-count",
            "1",
            "--output",
            str(output),
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 2
    assert "path_count must be at least two" in result.stderr
    assert output.read_bytes() == b"previous run"
