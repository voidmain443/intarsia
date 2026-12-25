"""Logs shared by the tests of ``intarsia.predict``."""

from __future__ import annotations

import numpy as np
import pytest

import intarsia as ia


def make_log(n_cases: int, seed: int = 0, *, noise: bool = False) -> ia.EventLog:
    """Orders whose ``tier`` decides how they end (or, with ``noise``, decides nothing)."""
    rng = np.random.default_rng(seed)
    gold = rng.random(n_cases) < 0.5
    pays = rng.random(n_cases) < (0.5 if noise else np.where(gold, 0.95, 0.05))
    checks = rng.integers(1, 5, n_cases)
    lengths = checks + 3
    index = np.repeat(np.arange(n_cases), lengths)
    position = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    left = lengths[index] - position
    activity = np.where(position == 0, "create", "check")
    activity = np.where(left == 2, "decide", activity)
    activity = np.where(left == 1, np.where(pays[index], "pay", "cancel"), activity)
    gaps = rng.integers(60, 7200, index.shape[0]) * (position > 0)
    seconds = np.cumsum(gaps)
    seconds -= np.repeat(seconds[np.cumsum(lengths) - lengths], lengths)
    start = np.datetime64("2024-01-01", "s") + index * 3600
    return ia.EventLog.from_columns(
        {
            "case_id": index,
            "activity": activity,
            "timestamp": start + seconds,
            "cost": rng.integers(0, 100, index.shape[0]),
            "tier": np.where(gold, "gold", "free")[index],
        },
        case_attributes=["tier"],
    )


@pytest.fixture(scope="session")
def orders() -> ia.EventLog:
    return make_log(600)


@pytest.fixture(scope="session")
def noise() -> ia.EventLog:
    return make_log(1500, noise=True)
