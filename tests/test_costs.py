import csv
import hashlib
import json
from io import BytesIO
from math import erf, exp, log, sqrt

import numpy as np
import pytest

from temporal_granularity import costs, extension, sp500
from temporal_granularity.hedging import hedge_with_turnover, terminal_errors


def test_two_step_call_debits_entry_adjustment_and_sale():
    first = 0.5596176923702425
    last = 0.8328623134094526
    trades = first + (last - first) * 1.2 + last * 0.9
    paths = np.array([[1.0, 1.2, 0.9]])
    sample = costs.schedules(paths, 0.3, (1, 2))
    assert sample.turnover[0, 1] == pytest.approx(trades)
    cash = 0.119235384740485 - first * 1.001
    cash -= (last - first) * 1.2 * 1.001
    cash += last * 0.9 * 0.999
    assert sample.net(10)[0, 1] == pytest.approx(-cash, abs=1e-14)
    np.testing.assert_array_equal(
        sample.net(0)[:, 1],
        terminal_errors(paths, strike=1, volatility=0.3, kind="call"),
    )


def test_put_covers_short_at_expiry_and_uses_absolute_trade_values():
    paths = [[1.0, 0.8]]
    call = hedge_with_turnover(paths, strike=1, volatility=0.3, kind="call")
    put = hedge_with_turnover(paths, strike=1, volatility=0.3, kind="put")
    np.testing.assert_allclose(call[0], put[0])
    assert put[1][0] == pytest.approx(0.4403823076297575 * 1.8)
    assert call[1][0] != pytest.approx(put[1][0])


def test_simulation_uses_daily_draws_and_time_scaled_hedge():
    sample = costs.simulated(20, 11, 17, batch_size=3)
    whole = costs.simulated(20, 11, 17, batch_size=11)
    np.testing.assert_array_equal(sample.net(25), whole.net(25))
    z = np.random.default_rng(17).standard_normal(20)
    end = exp((0.1 - 0.3**2 / 2) * 20 / 252 + 0.3 * z.sum() / sqrt(252))
    premium = erf(0.3 * sqrt(20 / 252) / (2 * sqrt(2)))
    delta = (1 + premium) / 2
    assert sample.errors[0, 0] == pytest.approx(
        max(end - 1, 0) - premium - delta * (end - 1)
    )
    assert sample.turnover[0, 0] == pytest.approx((1 + end) * delta)
    with pytest.raises(ValueError):
        costs.schedules(np.ones((1, 21)), 0.3, (3, 20))


def test_history_has_no_entry_or_future_returns_in_sigma():
    dates = np.datetime64("2018-01-01") + np.arange(300)
    prices = np.exp(np.random.default_rng(5).normal(0, 0.01, 300).cumsum())
    w = list(sp500.windows(dates, prices))
    assert len(w) == 2 and w[0][1] == w[1][0]
    assert w[0][0] == dates[253] and w[0][1] == dates[273]
    assert w[0][2][0, 0] == 1
    assert w[0][2][0, -1] == pytest.approx(prices[273] / prices[253])
    past = [log(prices[i] / prices[i - 1]) for i in range(193, 253)]
    assert w[0][3] == pytest.approx(np.std(past, ddof=1) * sqrt(20))
    prices[253:] *= 2
    assert next(sp500.windows(dates, prices))[3] == w[0][3]
    assert next(sp500.windows(dates, prices, 252, 1))[0] == dates[254]


def test_fred_cache_and_missing_days(tmp_path, monkeypatch):
    file = tmp_path / "test.csv"
    raw = b"observation_date,SP500\n2019-01-01,\n2019-01-02,1.00\n2019-01-03,.\n2019-01-04,1.10\n"
    monkeypatch.setattr(sp500, "urlopen", lambda *a, **kw: BytesIO(raw))
    with pytest.raises(ValueError, match="frozen"):
        sp500.download(file)
    assert not file.exists()
    digest = hashlib.sha256(b"2019-01-02,1.00\n2019-01-04,1.10\n").hexdigest()
    monkeypatch.setattr(sp500, "DIGEST", digest)
    dates, prices = sp500.download(file)
    assert dates.astype(str).tolist() == ["2019-01-02", "2019-01-04"]
    assert prices.tolist() == [1, 1.1]
    monkeypatch.setattr(sp500, "urlopen", None)
    np.testing.assert_array_equal(sp500.download(file)[1], prices)
    file.write_bytes(raw.replace(b"1.10", b"1.11"))
    with pytest.raises(ValueError, match="frozen"):
        sp500.download(file)


@pytest.mark.parametrize(
    "line",
    ["2019-01-01,0", "2019-01-01,nan", "2019-01-01,-1", "2019-01-01,2\n2019-01-01,3"],
)
def test_bad_fred_data(tmp_path, line):
    file = tmp_path / "prices.csv"
    file.write_text("observation_date,SP500\n" + line + "\n")
    with pytest.raises(ValueError):
        sp500.read_prices(file)


def test_paired_contrasts_and_blocks():
    ids = costs.block_indices(19, 11, block=4, repeats=200)
    assert ids.shape == (200, 19)
    assert np.all(np.diff(ids[:, :16].reshape(-1, 4), axis=1) % 19 == 1)
    x = np.arange(1.0, 20.0)
    for boot in [None, ids]:
        ci, diff = costs.intervals(np.column_stack([2 * x, x, x]), boot)
        np.testing.assert_allclose(diff[:, 0], ci[:, 1])
        np.testing.assert_allclose(diff[:, 1:], 0, atol=1e-14)


def test_frequency_selection_excludes_crossing_and_later_windows():
    starts = np.array(
        ["2022-10-01", "2022-11-01", "2022-12-28", "2023-02-01", "2023-03-01"],
        dtype="datetime64[D]",
    )
    errors = np.array([[1.0, 2.0], [1.0, 2.0], [100.0, 1.0], [4.0, 1.0], [4.0, 1.0]])
    sample = costs.Hedges((1, 20), errors, np.zeros_like(errors))
    row = next(costs.holdout(starts, starts + np.timedelta64(20, "D"), sample, 17))
    assert row["selected_n"] == 1
    assert row["train_count"] == row["test_count"] == 2
    assert row["vs_daily"] == pytest.approx(3)


def test_offline_extension_outputs(tmp_path):
    dates = np.datetime64("2021-01-01") + np.arange(1200)
    prices = np.exp(np.random.default_rng(12).normal(0, 0.01, len(dates)).cumsum())
    extension.run(dates, prices, tmp_path, count=16, seed=5)
    for name, size in [("estimates", 140), ("holdout", 7), ("sensitivity", 1680)]:
        with (tmp_path / f"{name}.csv").open() as f:
            assert len(list(csv.DictReader(f))) == size
    with (tmp_path / "year-influence.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert sum(float(r["daily_sse_share"]) for r in rows) == pytest.approx(1)
    slopes = json.loads((tmp_path / "zero-fee-slopes.json").read_text())
    assert slopes.keys() == {"gbm_252", "gbm_20", "sp500_20"}
    for name in ["frequency", "stability", "findings"]:
        assert (tmp_path / f"{name}.png").read_bytes().startswith(b"\x89PNG")


def test_crossover_solves_paired_squared_error_difference():
    hedge = costs.Hedges(
        (10, 20), np.array([[0.01, 0], [0.01, 0]]), np.array([[1.0, 3.0], [1.0, 3.0]])
    )
    (result,) = costs.gbm_crossovers("test", hedge)
    assert result["fee_bp"] == pytest.approx(50)
    assert result["mc_se_bp"] == 0
    assert costs.rms(hedge.net(49))[0] > costs.rms(hedge.net(49))[1]
    assert costs.rms(hedge.net(51))[0] < costs.rms(hedge.net(51))[1]


def test_slope_recovers_inverse_square_root_scaling():
    grid = (1, 4, 12, 252)
    errors = np.array([[1.0], [-3.0]]) / np.sqrt(grid)
    hedge = costs.Hedges(grid, errors, np.ones_like(errors))
    assert costs.log_slope(hedge) == pytest.approx(-0.5)


def test_influence_groups_by_entry_and_retains_all_other_errors():
    starts = np.array(
        ["2019-12-24", "2020-01-21", "2020-02-19", "2021-01-11"], dtype="datetime64[D]"
    )
    ends = starts + np.timedelta64(28, "D")
    errors = np.array([[1.0, 2.0], [20.0, -4.0], [2.0, 1.0], [3.0, -3.0]])
    hedge = costs.Hedges((10, 20), errors, np.ones_like(errors))
    first, middle, last = costs.year_influence(starts, ends, hedge)
    assert [r["contracts"] for r in [first, middle, last]] == [1, 2, 1]
    assert first["largest_expiry"] == "2020-01-21"
    assert middle["entry_year"] == "2020"
    assert middle["daily_sse_share"] == pytest.approx(17 / 30)
    assert middle["largest_daily_sse_share"] == pytest.approx(16 / 30)
    assert middle["largest_start"] == "2020-01-21"
    assert middle["rmse_excluding_n10"] == pytest.approx(sqrt(5))
    assert middle["rmse_excluding_n20"] == pytest.approx(sqrt(6.5))
