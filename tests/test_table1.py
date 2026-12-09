from math import exp, sqrt

import numpy as np
import pytest

from temporal_granularity.hedging import terminal_errors
from temporal_granularity.table1 import reference_errors, rmse_summary


def test_reference_run_matches_exact_gbm_transitions():
    # Independent row-by-row construction uses a product of gross returns.
    rng = np.random.Generator(np.random.PCG64(37))
    paths = []
    for _ in range(5):
        path = [1.0]
        for _ in range(3):
            step = (0.1 - 0.3**2 / 2) / 3 + 0.3 / sqrt(3) * rng.standard_normal()
            path.append(path[-1] * exp(step))
        paths.append(path)
    call, put = reference_errors(path_count=5, intervals=3, seed=37, batch_size=2)
    for kind, observed in [("call", call), ("put", put)]:
        expected = terminal_errors(paths, strike=1, volatility=0.3, kind=kind)
        np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-14)


def test_seeded_run_is_invariant_to_batch_size():
    options = dict(path_count=13, intervals=7, seed=42)
    first = reference_errors(**options, batch_size=4)
    second = reference_errors(**options, batch_size=13)
    for left, right in zip(first, second, strict=True):
        np.testing.assert_array_equal(left, right)


def test_rmse_and_standard_error_from_known_second_and_fourth_moments():
    # Squared errors [0, 4, 8] have sample mean 4 and sample variance 16.
    summary = rmse_summary(np.array([0.0, -2.0, sqrt(8)]))
    assert summary["rmse"] == pytest.approx(2)
    assert summary["mc_standard_error"] == pytest.approx(1 / sqrt(3))


def test_zero_rmse_has_no_delta_method_standard_error():
    assert rmse_summary(np.zeros(3)) == {"rmse": 0.0, "mc_standard_error": None}


@pytest.mark.parametrize(
    "options", [{"path_count": 1}, {"intervals": 0}, {"batch_size": 0}, {"seed": -1}]
)
def test_invalid_reference_run_settings(options):
    with pytest.raises(ValueError):
        reference_errors(**options)
