# GBM simulation inputs

The price generator uses the exact transition from Section 4.1 of
[Bertsimas, Kogan, and Lo (2000)](https://web.mit.edu/Alo/www/Papers/contin.pdf#page=15).
On the unit time grid, with `dt = 1 / intervals`, the log price increment is
`(drift - volatility**2 / 2) * dt + volatility * sqrt(dt) * Z`, where the
standard normal draws `Z` are independent across paths and steps.

The settings below are named constants in `temporal_granularity.simulation`.
All three tables use strike 1, zero interest and a unit time horizon.

| Exhibit | Spot | Physical drift | Volatility | Hedging intervals |
| --- | --- | --- | --- | --- |
| Table 1 | 0.50, 0.75, 1.00, 1.25, 1.50 | 0.1 | 0.3 | 10, 20, 50, 100 |
| Table 2 | 1.00 | 0.1 | 0.3, 0.2, 0.1 | 10, 20, 50, 100 |
| Table 3 | 1.00 | 0.0, 0.1, 0.2, 0.3 | 0.3 | 20 |

## Seeded batch for the hedging engine

The batch uses the Table 1 setup at spot 1 and 10 intervals. It has
256 rows of `float64` prices and 11 columns for times 0 through 1.
Every row starts at 1.0. Seed 2000 and PCG64 reproduce the first 256
paths of the repository's Table 1 reference run.

Run this from the repository root with `uv run --locked python`. The output
archive contains `paths` and JSON `metadata` with the settings and the
measured and theoretical moments of the one-step log returns.

```python
import json
from pathlib import Path

import numpy as np

from temporal_granularity.simulation import DRIFT, SPOT, VOLATILITY, gbm_paths

seed, path_count, intervals = 2000, 256, 10
paths = gbm_paths(
    path_count=path_count,
    intervals=intervals,
    rng=np.random.Generator(np.random.PCG64(seed)),
)
assert paths.shape == (path_count, intervals + 1)
assert np.isfinite(paths).all() and (paths > 0).all()
assert (paths[:, 0] == SPOT).all()

returns = np.diff(np.log(paths), axis=1)
mean = (DRIFT - VOLATILITY**2 / 2) / intervals
variance = VOLATILITY**2 / intervals
sample_mean = float(returns.mean())
sample_variance = float(returns.var(ddof=1))
mean_se = float(np.sqrt(variance / returns.size))
variance_se = float(variance * np.sqrt(2 / (returns.size - 1)))
assert abs(sample_mean - mean) < 4 * mean_se
assert abs(sample_variance - variance) < 4 * variance_se

metadata = {
    "seed": seed,
    "rng": "PCG64",
    "numpy_version": np.__version__,
    "path_count": path_count,
    "intervals": intervals,
    "spot": SPOT,
    "physical_drift": DRIFT,
    "volatility": VOLATILITY,
    "strike": 1.0,
    "interest_rate": 0.0,
    "horizon": 1.0,
    "log_returns": {
        "count": returns.size,
        "sample_mean": sample_mean,
        "sample_variance": sample_variance,
        "theoretical_mean": mean,
        "theoretical_variance": variance,
        "mean_standard_error": mean_se,
        "variance_standard_error": variance_se,
    },
}
destination = Path("data/gbm-n10-paths256-seed2000.npz")
destination.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(destination, paths=paths, metadata=json.dumps(metadata))
```

The `paths` array can be passed directly to the existing engine.

```python
import numpy as np

from temporal_granularity.hedging import terminal_errors

with np.load("data/gbm-n10-paths256-seed2000.npz", allow_pickle=False) as batch:
    errors = terminal_errors(batch["paths"], strike=1.0, volatility=0.3, kind="call")
```
