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
