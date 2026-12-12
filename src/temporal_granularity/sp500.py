"""Frozen historical sample for the synthetic S&P 500 call experiment."""

import csv
import hashlib
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

SOURCE = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500&cosd=2017-01-01&coed=2025-12-31"
DATA = Path("data/SP500-2017-2025.csv")
# Hash the observed dates and closes, ignoring missing rows and CSV line endings.
DIGEST = "614b35407e70201ddea317a5a6882a9dff6038721625f094999d0d03974e95af"
MONTH = 20
YEAR = 252


def read_prices(path: Path):
    dates, closes = [], []
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        if next(reader, None) != ["observation_date", "SP500"]:
            raise ValueError("Expected the FRED observation_date,SP500 header")
        previous = None
        for day, value in reader:
            current = date.fromisoformat(day)
            if previous is not None and current <= previous:
                raise ValueError("Dates must be strictly increasing")
            previous = current
            if value in ("", "."):
                continue
            price = float(value)
            if not np.isfinite(price) or price <= 0:
                raise ValueError(f"Bad close on {day}")
            dates.append(current)
            closes.append(price)
    return np.array(dates, dtype="datetime64[D]"), np.array(closes)


def verified_prices(path: Path):
    dates, closes = read_prices(path)
    sample = "".join(f"{d},{p:.2f}\n" for d, p in zip(dates, closes, strict=True))
    if hashlib.sha256(sample.encode()).hexdigest() != DIGEST or not np.array_equal(
        closes, np.round(closes, 2)
    ):
        raise ValueError("SP500 sample differs from the frozen 2017–2025 closes")
    return dates, closes


def download(path: Path):
    """Validate before installation. Never replace an existing local input."""
    if path.exists():
        return verified_prices(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / "download.csv"
        with urlopen(SOURCE, timeout=45) as response:
            target.write_bytes(response.read())
        prices = verified_prices(target)
        path.hardlink_to(target)
    return prices


def windows(dates, closes, lookback=60, offset=0):
    """Pair lookbacks on identical windows. End estimation one close before entry."""
    if lookback not in (60, YEAR) or not 0 <= offset < MONTH:
        raise ValueError("Expected lookback 60 or 252 and offset 0..19")
    first = max(YEAR + 1, int(np.searchsorted(dates, np.datetime64("2018-01-01"))))
    starts = np.arange(first + offset, len(closes) - MONTH, MONTH)
    returns = np.diff(np.log(closes))
    for t in starts:
        past = returns[t - lookback - 1 : t - 1]
        sigma = float(past.std(ddof=1) * np.sqrt(MONTH))
        path = closes[t : t + MONTH + 1] / closes[t]
        yield dates[t], dates[t + MONTH], path[None, :], sigma
