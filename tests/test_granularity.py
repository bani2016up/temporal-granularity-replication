import math

import numpy as np
import pytest
from scipy.stats import kstest

from temporal_granularity.granularity import (
    gbm_asymptotic_rmse,
    gbm_granularity,
    limiting_density_curve,
    ou_granularity,
)

# Published asymptotic g * N^{-1/2} entries from Tables 1, 2, and 3 of
# Bertsimas, Kogan, and Lo (2000), pp. 188-190.
PAPER_TABLE1_ASYMPTOTIC = [
    (10, 0.50, 0.0078),
    (20, 0.50, 0.0055),
    (50, 0.50, 0.0035),
    (100, 0.50, 0.0025),
    (10, 0.75, 0.0259),
    (20, 0.75, 0.0183),
    (50, 0.75, 0.0116),
    (100, 0.75, 0.0082),
    (10, 1.00, 0.0334),
    (20, 1.00, 0.0236),
    (50, 1.00, 0.0149),
    (100, 1.00, 0.0106),
    (10, 1.25, 0.0275),
    (20, 1.25, 0.0194),
    (50, 1.25, 0.0123),
    (100, 1.25, 0.0087),
    (10, 1.50, 0.0181),
    (20, 1.50, 0.0128),
    (50, 1.50, 0.0081),
    (100, 1.50, 0.0057),
]

PAPER_TABLE2_ASYMPTOTIC = [
    (10, 0.3, 0.0334),
    (20, 0.3, 0.0236),
    (50, 0.3, 0.0149),
    (100, 0.3, 0.0106),
    (10, 0.2, 0.0219),
    (20, 0.2, 0.0155),
    (50, 0.2, 0.0098),
    (100, 0.2, 0.0069),
    (10, 0.1, 0.0100),
    (20, 0.1, 0.0071),
    (50, 0.1, 0.0045),
    (100, 0.1, 0.0032),
]

PAPER_TABLE3_ASYMPTOTIC = [
    (0.0, 0.0235),
    (0.1, 0.0236),
    (0.2, 0.0230),
    (0.3, 0.0218),
]


@pytest.mark.parametrize(("intervals", "spot", "expected"), PAPER_TABLE1_ASYMPTOTIC)
def test_gbm_asymptotic_rmse_matches_table1(intervals, spot, expected):
    observed = gbm_asymptotic_rmse(
        intervals=intervals, spot=spot, strike=1.0, drift=0.1, volatility=0.3
    )
    assert observed == pytest.approx(expected, abs=5.5e-5)


@pytest.mark.parametrize(
    ("intervals", "volatility", "expected"), PAPER_TABLE2_ASYMPTOTIC
)
def test_gbm_asymptotic_rmse_matches_table2(intervals, volatility, expected):
    observed = gbm_asymptotic_rmse(
        intervals=intervals, spot=1.0, strike=1.0, drift=0.1, volatility=volatility
    )
    assert observed == pytest.approx(expected, abs=5.5e-5)


@pytest.mark.parametrize(("drift", "expected"), PAPER_TABLE3_ASYMPTOTIC)
def test_gbm_asymptotic_rmse_matches_table3(drift, expected):
    observed = gbm_asymptotic_rmse(
        intervals=20, spot=1.0, strike=1.0, drift=drift, volatility=0.3
    )
    assert observed == pytest.approx(expected, abs=5.5e-5)


@pytest.mark.parametrize("scale", [0.25, 1.5, 42.0])
def test_gbm_granularity_is_homogeneous_of_degree_one_in_spot_and_strike(scale):
    base = gbm_granularity(spot=1.1, strike=1.0, drift=0.08, volatility=0.25)
    scaled = gbm_granularity(
        spot=scale * 1.1, strike=scale * 1.0, drift=0.08, volatility=0.25
    )
    assert scaled == pytest.approx(scale * base, rel=1e-14, abs=0.0)


def test_gbm_granularity_zero_volatility_returns_zero():
    assert gbm_granularity(spot=1.2, strike=1.0, drift=0.1, volatility=0.0) == 0.0
    assert gbm_asymptotic_rmse(intervals=10, volatility=0.0) == 0.0


@pytest.mark.parametrize("volatility", [0.2, 0.4, 0.7])
def test_gbm_granularity_zero_drift_peaks_at_exp_half_variance(volatility):
    peak_ratio = math.exp(0.5 * volatility**2)
    ratios = np.linspace(0.3, 2.5, 45)
    ratios = np.sort(np.append(ratios, peak_ratio))
    values = np.array(
        [
            gbm_granularity(spot=ratio, strike=1.0, drift=0.0, volatility=volatility)
            for ratio in ratios
        ]
    )
    peak_idx = int(np.argmax(values))
    assert ratios[peak_idx] == pytest.approx(peak_ratio, rel=0, abs=1e-15)
    # Unimodal: strictly increasing before peak, strictly decreasing after peak.
    assert np.all(np.diff(values[: peak_idx + 1]) > 0)
    assert np.all(np.diff(values[peak_idx:]) < 0)


def test_gbm_granularity_is_non_monotonic_in_volatility():
    sigmas = np.linspace(0.2, 6.0, 117)
    values = np.array(
        [gbm_granularity(spot=1.0, strike=1.0, drift=0.0, volatility=s) for s in sigmas]
    )
    peak_sigma = sigmas[int(np.argmax(values))]
    assert peak_sigma == pytest.approx(2.55, abs=0.15)
    assert values[-1] < values[int(np.argmax(values))]
    assert gbm_granularity(
        spot=1.0, strike=1.0, drift=0.0, volatility=6.0
    ) < gbm_granularity(spot=1.0, strike=1.0, drift=0.0, volatility=2.55)


def test_ou_granularity_zero_volatility_returns_zero():
    assert (
        ou_granularity(
            spot=1.0,
            strike=1.0,
            drift=0.05,
            volatility=0.0,
            alpha=0.1,
            mean_reversion=1.5,
        )
        == 0.0
    )


def test_ou_granularity_reduces_smoothly_to_gbm_at_small_mean_reversion():
    kwargs = dict(spot=1.1, strike=1.0, drift=0.08, volatility=0.25)
    g_gbm = gbm_granularity(**kwargs)
    g_zero = ou_granularity(**kwargs, alpha=0.2, mean_reversion=0.0)
    g_tiny = ou_granularity(**kwargs, alpha=0.2, mean_reversion=1e-9)
    g_small = ou_granularity(**kwargs, alpha=0.2, mean_reversion=1e-5)

    assert g_zero == pytest.approx(g_gbm, rel=0, abs=1e-15)
    assert abs(g_tiny - g_gbm) < 1e-9
    assert abs(g_small - g_gbm) < 1e-5
    assert abs(g_tiny - g_gbm) < abs(g_small - g_gbm)


def test_ou_granularity_reproduces_figure4_regimes():
    spots = np.linspace(0.8, 1.2, 21)
    alphas = np.linspace(-0.2, 0.2, 21)
    common = dict(strike=1.0, drift=0.05, volatility=0.2)

    low_gamma = np.array(
        [
            [
                ou_granularity(spot=p, alpha=a, mean_reversion=0.1, **common)
                for a in alphas
            ]
            for p in spots
        ]
    )
    high_gamma = np.array(
        [
            [
                ou_granularity(spot=p, alpha=a, mean_reversion=3.0, **common)
                for a in alphas
            ]
            for p in spots
        ]
    )

    mid = len(spots) // 2
    # At gamma = 0.1, peak wrt P0 is near K = 1 and insensitive to alpha.
    assert spots[int(np.argmax(low_gamma[:, mid]))] == pytest.approx(1.0, abs=0.04)
    alpha_spread_low = float(np.ptp(low_gamma[mid, :]))
    spot_spread_low = float(np.ptp(low_gamma[:, mid]))
    assert alpha_spread_low < 0.05 * spot_spread_low

    # At gamma = 3.0, peak wrt alpha is near 0 and insensitive to P0.
    assert alphas[int(np.argmax(high_gamma[mid, :]))] == pytest.approx(0.0, abs=0.04)
    spot_spread_high = float(np.ptp(high_gamma[:, mid]))
    alpha_spread_high = float(np.ptp(high_gamma[mid, :]))
    assert spot_spread_high < 0.25 * alpha_spread_high


def test_limiting_density_curve_symmetry_moments_and_batch_invariance():
    half = np.linspace(0.0, 1.0, 201)
    grid = np.concatenate([-half[:0:-1], half])
    pdf = limiting_density_curve(
        grid,
        spot=1.0,
        strike=1.0,
        drift=0.1,
        volatility=0.3,
        path_count=50_000,
        time_steps=400,
        seed=2000,
        batch_size=8192,
    )
    assert pdf.shape == grid.shape
    assert pdf.dtype == np.float64
    np.testing.assert_array_equal(pdf, pdf[::-1])

    integral = float(np.trapezoid(pdf, grid))
    second_moment = float(np.trapezoid((grid**2) * pdf, grid))
    expected_variance = (
        gbm_granularity(spot=1.0, strike=1.0, drift=0.1, volatility=0.3) ** 2
    )
    assert integral == pytest.approx(1.0, abs=5e-4)
    assert second_moment == pytest.approx(expected_variance, rel=0.015)

    # Batch-size invariance on identical seed and grid.
    probe = np.array([-0.2, 0.0, 0.15])
    first = limiting_density_curve(
        probe, path_count=17, time_steps=11, seed=42, batch_size=4
    )
    second = limiting_density_curve(
        probe, path_count=17, time_steps=11, seed=42, batch_size=17
    )
    np.testing.assert_allclose(first, second, rtol=0, atol=1e-14)


def test_limiting_density_curve_matches_direct_euler_simulation_of_eq_2_17():
    spot, strike, drift, volatility = 1.0, 1.0, 0.1, 0.3
    steps = 800
    paths = 25_000
    dt = 1.0 / steps
    t_grid = np.arange(steps, dtype=np.float64) * dt
    tau = 1.0 - t_grid
    sqrt_tau = np.sqrt(tau)

    rng = np.random.Generator(np.random.PCG64(999))
    g_samples = np.empty(paths, dtype=np.float64)
    batch = 4096
    for start in range(0, paths, batch):
        size = min(batch, paths - start)
        z_p = rng.standard_normal((size, steps))
        z_w_prime = rng.standard_normal((size, steps))
        log_p = np.zeros((size, steps), dtype=np.float64)
        log_p[:, 1:] = np.cumsum(
            (drift - 0.5 * volatility**2) * dt
            + volatility * math.sqrt(dt) * z_p[:, :-1],
            axis=1,
        )
        d2 = (log_p + math.log(spot / strike) - 0.5 * volatility**2 * tau) / (
            volatility * sqrt_tau
        )
        phi_d2 = np.exp(-0.5 * np.square(d2)) / math.sqrt(2.0 * math.pi)
        integrand = (volatility * strike / sqrt_tau) * phi_d2
        g_samples[start : start + size] = (integrand * math.sqrt(dt) * z_w_prime).sum(
            axis=1
        ) / math.sqrt(2.0)

    grid = np.linspace(-1.0, 1.0, 1001)
    pdf = limiting_density_curve(
        grid,
        spot=spot,
        strike=strike,
        drift=drift,
        volatility=volatility,
        path_count=30_000,
        time_steps=300,
        seed=2000,
    )
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(grid))])
    cdf /= cdf[-1]

    result = kstest(g_samples, lambda values: np.interp(values, grid, cdf))
    assert result.statistic < 0.015


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("spot", 0.0),
        ("spot", -1.0),
        ("spot", np.inf),
        ("spot", True),
        ("strike", 0.0),
        ("strike", np.nan),
        ("strike", False),
        ("drift", np.inf),
        ("drift", np.nan),
        ("drift", True),
        ("volatility", -0.1),
        ("volatility", np.inf),
        ("volatility", True),
        ("quadrature_order", 0),
        ("quadrature_order", 1.5),
        ("quadrature_order", True),
    ],
)
def test_gbm_granularity_rejects_invalid_inputs(name, value):
    kwargs = dict(spot=1.0, strike=1.0, drift=0.1, volatility=0.3, quadrature_order=16)
    kwargs[name] = value
    with pytest.raises(ValueError, match=name):
        gbm_granularity(**kwargs)


@pytest.mark.parametrize("intervals", [0, -5, 2.5, True, False])
def test_gbm_asymptotic_rmse_rejects_invalid_intervals(intervals):
    with pytest.raises(ValueError, match="intervals"):
        gbm_asymptotic_rmse(intervals=intervals)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("spot", 0.0),
        ("strike", -1.0),
        ("drift", np.nan),
        ("volatility", -0.1),
        ("alpha", np.inf),
        ("alpha", True),
        ("mean_reversion", -0.1),
        ("mean_reversion", np.nan),
        ("mean_reversion", False),
        ("quadrature_order", 0),
    ],
)
def test_ou_granularity_rejects_invalid_inputs(name, value):
    kwargs = dict(
        spot=1.0,
        strike=1.0,
        drift=0.05,
        volatility=0.2,
        alpha=0.0,
        mean_reversion=0.1,
        quadrature_order=16,
    )
    kwargs[name] = value
    with pytest.raises(ValueError, match=name):
        ou_granularity(**kwargs)


@pytest.mark.parametrize(
    "bad_x",
    [
        [],
        0.0,
        [[0.0, 0.1]],
        [np.nan],
        [np.inf],
        [True, False],
        [1j],
        ["0.0"],
    ],
)
def test_limiting_density_curve_rejects_invalid_x(bad_x):
    with pytest.raises(ValueError, match="x"):
        limiting_density_curve(bad_x, path_count=10, time_steps=10)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("spot", 0.0),
        ("strike", -1.0),
        ("drift", np.inf),
        ("volatility", 0.0),
        ("volatility", -0.1),
        ("path_count", 0),
        ("path_count", 1.5),
        ("path_count", True),
        ("time_steps", 0),
        ("time_steps", True),
        ("seed", -1),
        ("seed", False),
        ("batch_size", 0),
        ("batch_size", 2.0),
    ],
)
def test_limiting_density_curve_rejects_invalid_options(name, value):
    kwargs = dict(
        spot=1.0,
        strike=1.0,
        drift=0.1,
        volatility=0.3,
        path_count=10,
        time_steps=10,
        seed=0,
        batch_size=5,
    )
    kwargs[name] = value
    with pytest.raises(ValueError, match=name):
        limiting_density_curve([0.0], **kwargs)
