import numpy as np
import pytest

from temporal_granularity.hedging import terminal_errors


def test_two_interval_call_matches_hand_calculated_holdings():
    # At spot 1.0, delta is 0.5596176923702425 and cash is -0.4403823076297575.
    # At spot 1.2, buying 0.2732446210392101 shares leaves this cash balance.
    final_cash = -0.7682758528768097
    final_shares = 0.8328623134094526
    error = terminal_errors([[1.0, 1.2, 0.9]], strike=1, volatility=0.3, kind="call")
    assert error.shape == (1,)
    assert error.dtype == np.float64
    assert error[0] == pytest.approx(0.0 - (final_cash + 0.9 * final_shares), abs=1e-14)


@pytest.mark.parametrize(
    ("kind", "final_spot", "payoff", "shares", "cash"),
    [
        ("call", 1.1, 0.1, 0.5596176923702425, -0.4403823076297575),
        ("put", 0.8, 0.2, -0.4403823076297575, 0.5596176923702425),
    ],
)
def test_single_interval_settles_without_rebalancing(
    kind, final_spot, payoff, shares, cash
):
    error = terminal_errors([[1, final_spot]], strike=1, volatility=0.3, kind=kind)
    assert error[0] == pytest.approx(payoff - (cash + final_spot * shares), abs=1e-14)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_flat_at_the_money_path_loses_the_initial_premium(kind):
    error = terminal_errors([[1, 1, 1, 1]], strike=1, volatility=0.3, kind=kind)
    assert error[0] == pytest.approx(-0.119235384740485, abs=1e-14)


@pytest.mark.parametrize("scale", [0.5, 1.0, 1.5])
def test_call_put_tracking_errors_agree_on_each_path(scale):
    paths = scale * np.array([[1.0, 1.3, 0.8, 1.2], [1.0, 0.9, 1.3, 0.7]])
    call = terminal_errors(paths, strike=1.0, volatility=0.3, kind="call")
    put = terminal_errors(paths, strike=1.0, volatility=0.3, kind="put")
    np.testing.assert_allclose(call, put, rtol=0, atol=1e-14)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_batching_preserves_row_order_and_input_prices(kind):
    paths = np.array([[1.2, 1.0, 0.8], [0.7, 0.9, 1.1], [1.0, 1.2, 1.4]])
    original = paths.copy()
    options = dict(strike=1.1, volatility=0.2, kind=kind)
    individual = np.concatenate([terminal_errors([row], **options) for row in paths])
    order = [2, 0, 1]
    np.testing.assert_array_equal(
        terminal_errors(paths[order], **options), individual[order]
    )
    terminal_errors(paths, **options)
    np.testing.assert_array_equal(paths, original)


@pytest.mark.parametrize(
    "paths",
    [
        [],
        [1, 2],
        np.empty((0, 2)),
        [[1]],
        [[1, np.nan]],
        [[np.inf, 1]],
        [[0, 1]],
        [[1, -1]],
        [[1j, 1]],
        [["1", "2"]],
    ],
)
def test_invalid_paths_fail_at_the_engine_boundary(paths):
    with pytest.raises(ValueError, match="paths|prices"):
        terminal_errors(paths, strike=1, volatility=0.3, kind="call")


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("strike", 0),
        ("strike", np.inf),
        ("volatility", -0.1),
        ("volatility", np.nan),
        ("volatility", True),
        ("kind", "forward"),
    ],
)
def test_invalid_option_inputs_are_rejected(name, value):
    options = dict(strike=1.0, volatility=0.3, kind="call")
    options[name] = value
    with pytest.raises(ValueError, match=name):
        terminal_errors([[1, 2]], **options)
