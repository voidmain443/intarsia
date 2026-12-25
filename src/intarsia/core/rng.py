"""Seeded randomness. The library never touches global random state."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np

from intarsia.core.errors import PieceError

__all__ = ["Seed", "as_rng"]

Seed: TypeAlias = int | np.integer | np.random.Generator | None
"""Anything accepted by a ``seed=`` parameter."""


def as_rng(seed: Seed = None, /) -> np.random.Generator:
    """Turn a ``seed`` argument into a :class:`numpy.random.Generator`.

    Every function in intarsia that involves randomness takes a keyword ``seed`` and passes
    it through this helper.

    Parameters
    ----------
    seed
        ``None`` for fresh OS entropy, an ``int`` for a reproducible stream, or an
        existing ``Generator``, which is returned unchanged (so a caller can thread one
        generator through several steps).

    Examples
    --------
    >>> from intarsia.core import as_rng
    >>> int(as_rng(7).integers(100)) == int(as_rng(7).integers(100))
    True
    >>> rng = as_rng(7)
    >>> as_rng(rng) is rng
    True
    """
    if isinstance(seed, np.random.Generator):
        return seed
    if seed is None:
        return np.random.default_rng()
    if isinstance(seed, bool) or not isinstance(seed, int | np.integer):
        raise PieceError(
            f"seed must be None, an int or a numpy.random.Generator, got {type(seed).__name__}"
        )
    return np.random.default_rng(int(seed))
