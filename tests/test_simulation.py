from math import exp, sqrt

import numpy as np

from temporal_granularity.simulation import gbm_paths


def test_gbm_paths_match_exact_transitions_with_custom_inputs():
    seed = 73
    rng = np.random.Generator(np.random.PCG64(seed))
    paths = gbm_paths(
        path_count=3, intervals=2, rng=rng, spot=1.25, drift=-0.1, volatility=0.2
    )

    rng = np.random.Generator(np.random.PCG64(seed))
    expected = []
    for _ in range(3):
        path = [1.25]
        for _ in range(2):
            log_return = (-0.1 - 0.2**2 / 2) / 2 + 0.2 / sqrt(2) * rng.standard_normal()
            path.append(path[-1] * exp(log_return))
        expected.append(path)

    assert paths.shape == (3, 3)
    assert paths.dtype == np.float64
    np.testing.assert_array_equal(paths[:, 0], np.full(3, 1.25))
    np.testing.assert_allclose(paths, expected, rtol=1e-14)


def test_seeded_handoff_matches_gbm_return_moments():
    def draw_paths():
        return gbm_paths(
            path_count=256, intervals=10, rng=np.random.Generator(np.random.PCG64(2000))
        )

    paths = draw_paths()
    np.testing.assert_array_equal(paths, draw_paths())
    assert paths.shape == (256, 11)
    assert np.isfinite(paths).all()
    assert (paths > 0).all()
    np.testing.assert_array_equal(paths[:, 0], np.ones(256))

    returns = np.diff(np.log(paths), axis=1)
    mean = (0.1 - 0.3**2 / 2) / 10
    variance = 0.3**2 / 10
    assert abs(returns.mean() - mean) < 4 * sqrt(variance / returns.size)
    assert abs(returns.var(ddof=1) - variance) < 4 * variance * sqrt(
        2 / (returns.size - 1)
    )
