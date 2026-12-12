import csv
from math import erf, sqrt

import numpy as np
import pytest

from temporal_granularity import baseline, simulation
from temporal_granularity.baseline import Case
from temporal_granularity.baseline_figures import density
from temporal_granularity.hedging import terminal_errors
from temporal_granularity.table1 import reference_errors


def test_published_rows_cover_the_protocol_without_duplicates():
    rows = list(baseline.paper_rows())
    keys = {(table, case) for table, case, _ in rows}
    assert len(keys) == len(rows) == 36
    assert keys == (
        {
            (1, Case(n, spot=s))
            for n in simulation.HEDGING_INTERVALS
            for s in simulation.TABLE1_SPOTS
        }
        | {
            (2, Case(n, volatility=v))
            for n in simulation.HEDGING_INTERVALS
            for v in simulation.TABLE2_VOLATILITIES
        }
        | {
            (3, Case(simulation.TABLE3_INTERVALS, drift=d))
            for d in simulation.TABLE3_DRIFTS
        }
    )


def test_parameterized_runner_passes_physical_drift_and_hedge_volatility():
    params = dict(intervals=7, spot=1.25, drift=0.25, volatility=0.2, path_count=39)
    paths = simulation.gbm_paths(**params, rng=np.random.default_rng(42))
    call, put = reference_errors(**params, seed=42, batch_size=8)
    expected = terminal_errors(paths, strike=1, volatility=0.2, kind="put")
    np.testing.assert_allclose(put, expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(call, put, rtol=0, atol=1e-14)


def test_density_retains_missing_tail_mass():
    grid = np.linspace(-1, 1, 401)
    pdf = density(np.array([0.0, 0.0, 2.0]), grid)
    assert np.trapezoid(pdf, grid) == pytest.approx(2 / 3)
    assert grid[pdf.argmax()] == 0


def test_baseline_exhibits(tmp_path, monkeypatch):
    visits = []
    original = baseline.simulate

    def track(case, path_count, seed):
        visits.append(case)
        return original(case, path_count, seed)

    monkeypatch.setattr(baseline, "simulate", track)
    baseline.run(tmp_path, path_count=512, seed=7, limit_paths=300, limit_steps=20)
    assert len(set(visits)) == len(visits) == 34

    def read(name):
        with (tmp_path / name).open() as f:
            return list(csv.DictReader(f))

    tables = [read(f"table{i}.csv") for i in [1, 2, 3]]
    assert list(map(len, tables)) == [20, 12, 4]
    for rows in tables:
        for row in rows:
            assert float(row["asymptotic_rmse"]) == pytest.approx(
                float(row["paper_asymptotic_rmse"]), abs=5e-5
            )
            assert float(row["call_price"]) - float(row["put_price"]) == pytest.approx(
                float(row["spot"]) - 1
            )
            assert float(row["mc_standard_error"]) > 0
            assert float(row["rmse"]) == pytest.approx(
                float(row["put_rmse"]), abs=1e-14
            )
    same_case = [tables[0][9], tables[1][1], tables[2][1]]
    assert len({r["rmse"] for r in same_case}) == 1
    assert [float(r["paper_rmse"]) for r in same_case] == [0.0227, 0.0227, 0.0229]

    row = tables[0][8]
    errors, _ = reference_errors(path_count=512, seed=7)
    rmse = sqrt(np.mean(errors**2))
    se = np.std(errors**2, ddof=1) / (2 * rmse * sqrt(512))
    assert float(row["rmse"]) == pytest.approx(rmse)
    assert float(row["mc_standard_error"]) == pytest.approx(se)
    assert float(row["delta_in_own_se"]) == pytest.approx((rmse - 0.0327) / se)
    assert float(row["relative_error_pct"]) == pytest.approx(
        100 * abs(float(row["asymptotic_rmse"]) - rmse) / rmse
    )
    assert float(row["rmse_over_call"]) == pytest.approx(rmse / erf(0.15 / sqrt(2)))

    spots = read("figure2b.csv")
    assert [float(r["spot"]) for r in spots] == list(np.arange(0, 2.1, 0.25))
    assert spots[0]["path_count"] == "0" and float(spots[0]["put_rmse"]) == 0
    assert spots[4]["put_rmse"] == tables[0][10]["put_rmse"]
    with np.load(tmp_path / "figure1.npz", allow_pickle=False) as data:
        np.testing.assert_allclose(data["raw_10"], density(errors, data["raw_x"]))
        np.testing.assert_allclose(
            data["scaled_10"], density(errors * sqrt(10), data["scaled_x"])
        )
        assert np.trapezoid(
            data["limiting_density"], data["scaled_x"]
        ) == pytest.approx(1, abs=0.01)
    for i in (1, 2):
        assert (tmp_path / f"figure{i}.png").read_bytes().startswith(b"\x89PNG")


def test_rounding_check_uses_printed_precision_and_both_signs():
    rows = list(baseline.paper_rows())
    flagged = [case for _, case, row in rows if not row["paper_re_consistent"]]
    assert len(flagged) == 10 and len(set(flagged)) == 8
    control = rows[8][2]
    assert control["paper_re_min_pct"] == pytest.approx(100 * (0.03335 / 0.03275 - 1))
    assert control["paper_re_max_pct"] == pytest.approx(100 * (0.03345 / 0.03265 - 1))
    assert control["paper_re_consistent"] == 0
    # The approximation is below the simulation at low volatility.
    assert rows[28][2]["paper_re_consistent"] == 1
    assert rows[29][2]["paper_re_min_pct"] == 0.0
