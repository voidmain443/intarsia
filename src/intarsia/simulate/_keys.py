"""Keyed random numbers: the mechanism behind common random numbers (internal).

A simulation run draws every random number as a pure function of

* the run's 64-bit **root key** (derived once from ``seed`` through ``ia.as_rng``),
* the **case index**,
* the place inside the case (which loop iteration, which step of a chain), and
* a **stream** naming what the number is for ("the service time of activity X", "the
  choice at decision 3", "the attribute device").

So a random number does not depend on how many numbers were drawn before it. Two runs
with the same seed give case 17 the same uniform number for "service time of review",
whatever else differs between the two processes. Combined with inverse-transform
sampling (``Distribution.quantile``) this is the classic *common random numbers*
technique: scenario differences are caused by the changed parameter, not by noise.

The mixing function is the SplitMix64 finalizer, applied to whole arrays.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core.rng import Seed, as_rng

__all__ = ["case_keys", "derive", "mix64", "root_key", "stream", "uniform"]

_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_GOLD = np.uint64(0x9E3779B97F4A7C15)
_ODD = np.uint64(0xC2B2AE3D27D4EB4F)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)
_UNIT = 2.0**-53

Keys = NDArray[np.uint64]


def mix64(x: Keys, /) -> Keys:
    """Scramble 64-bit integers (SplitMix64 finalizer); a bijection on ``uint64``."""
    with np.errstate(over="ignore"):  # wrap-around is the point
        x = (x ^ (x >> _S30)) * _M1
        x = (x ^ (x >> _S27)) * _M2
    return x ^ (x >> _S31)


def root_key(seed: Seed, /) -> int:
    """Turn a ``seed`` argument into the 64-bit root key of a run."""
    return int(as_rng(seed).integers(0, 2**63 - 1, dtype=np.int64))


def stream(*parts: Any) -> np.uint64:
    """Return the id of a named random stream (stable across processes and platforms)."""
    digest = hashlib.blake2b(repr(parts).encode("utf-8", "surrogatepass"), digest_size=8)
    return np.uint64(int.from_bytes(digest.digest(), "little"))


def case_keys(root: int, case_index: NDArray[np.int64], /) -> Keys:
    """Return one key per case, a function of the root key and the case index only."""
    base = np.asarray(case_index).astype(np.uint64)
    with np.errstate(over="ignore"):
        spread = base * _GOLD + np.uint64(1)
    return mix64(mix64(spread) ^ np.uint64(root))


def derive(keys: Keys, index: int | NDArray[Any], /) -> Keys:
    """Return the keys of sub-positions (loop round, chain step) ``index`` of ``keys``."""
    with np.errstate(over="ignore"):
        salt = (np.asarray(index).astype(np.uint64) + np.uint64(1)) * _ODD
    return mix64(keys ^ mix64(salt))


def uniform(keys: Keys, name: np.uint64, /) -> NDArray[np.float64]:
    """Return one uniform number in ``[0, 1)`` per key for the stream ``name``."""
    bits = mix64(keys ^ name) >> _S11
    out: NDArray[np.float64] = bits.astype(np.float64) * _UNIT
    return out
