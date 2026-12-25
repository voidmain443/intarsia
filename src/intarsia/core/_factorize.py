"""Vectorized factorization of case ids and activity labels.

The functions are public through :mod:`intarsia.core` (``from intarsia.core import factorize``);
this module is their implementation and importing from it keeps working.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core._arrays import plain_scalars, unmasked
from intarsia.core.errors import SchemaError

__all__ = ["factorize", "integer_ids", "is_missing", "normalize_activities", "normalize_case_ids"]


def is_missing(value: Any, /) -> bool:
    """Whether a scalar counts as a missing value.

    Missing are ``None``, ``nan``, ``NaT``, ``pandas.NA`` and ``numpy.ma.masked``.

    Examples
    --------
    >>> from intarsia.core import is_missing
    >>> [is_missing(v) for v in (None, float("nan"), np.datetime64("NaT", "ns"), "", 0)]
    [True, True, True, False, False]
    >>> is_missing(np.ma.masked), is_missing(np.ma.array([1, 2], mask=[False, True])[1])
    (True, True)
    """
    if value is None or value is np.ma.masked:
        return True
    if isinstance(value, float | np.floating):
        return bool(value != value)
    if isinstance(value, np.datetime64 | np.timedelta64):
        return bool(np.isnat(value))
    return type(value).__name__ in ("NaTType", "NAType")


def factorize(values: NDArray[Any] | Sequence[Any], /) -> tuple[list[Any], NDArray[np.int64]]:
    """Encode a column as integer codes: the building block of every group-by.

    Parameters
    ----------
    values
        A one-dimensional array or any sequence of hashable scalars.

    Returns
    -------
    uniques
        The distinct non-missing values. Strings and objects come in order of first
        appearance, as the Python objects they were; numeric, boolean and datetime
        arrays come sorted. Do not rely on the order: sort or use
        :func:`normalize_activities` / :func:`normalize_case_ids` when it matters.
    codes
        ``int64`` array with ``uniques[codes[i]] == values[i]``; ``-1`` marks missing
        values (see :func:`is_missing`).

    Raises
    ------
    SchemaError
        If the input is not one-dimensional or holds unhashable values.

    Notes
    -----
    Strings and objects go through a ``dict`` (C-level loop), which is several times faster
    than sorting a million strings. Numbers use ``numpy.unique``.

    Examples
    --------
    >>> from intarsia.core import factorize
    >>> uniques, codes = factorize(["pay", "ship", None, "pay"])
    >>> uniques, codes
    (['pay', 'ship'], array([ 0,  1, -1,  0]))
    >>> uniques, codes = factorize(np.array([30, 10, 30]))
    >>> uniques, codes
    ([10, 30], array([1, 0, 1]))

    Counting rows per value, the typical use:

    >>> np.bincount(codes, minlength=len(uniques))
    array([1, 2])
    """
    values = unmasked(values)
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise SchemaError(f"a column must be one-dimensional, got shape {values.shape}")
        kind = values.dtype.kind
        if kind in "iub":
            uniq, inverse = np.unique(values, return_inverse=True)
            return uniq.tolist(), np.asarray(inverse, dtype=np.int64).ravel()
        if kind in "fMm":
            missing = np.isnan(values) if kind == "f" else np.isnat(values)
            uniq, inverse = np.unique(values[~missing], return_inverse=True)
            codes = np.full(values.shape[0], -1, dtype=np.int64)
            codes[~missing] = np.asarray(inverse, dtype=np.int64).ravel()
            return (list(uniq) if kind in "Mm" else uniq.tolist()), codes
        if kind == "S":
            values = np.char.decode(values, "utf-8")
        items: list[Any] = values.tolist()
    else:
        items = values if isinstance(values, list) else list(values)
    try:
        table: dict[Any, int] = dict.fromkeys(items, 0)
    except TypeError:
        # numpy.ma.masked is not hashable: it is a missing value, like None
        if any(v is np.ma.masked for v in items):
            return factorize([None if v is np.ma.masked else v for v in items])
        bad = next(v for v in items if getattr(type(v), "__hash__", None) is None)
        raise SchemaError(
            f"case and activity values must be hashable scalars, got {type(bad).__name__}: {bad!r}"
        ) from None
    uniques: list[Any] = []
    for value in table:
        if is_missing(value):
            table[value] = -1
        else:
            table[value] = len(uniques)
            uniques.append(value)
    codes = np.fromiter(map(table.__getitem__, items), dtype=np.int64, count=len(items))
    return uniques, codes


def _remap(inverse: NDArray[Any]) -> NDArray[np.int64]:
    """Old code -> new code lookup with a trailing ``-1`` so that ``remap[-1] == -1``."""
    return np.append(np.asarray(inverse, dtype=np.int64).ravel(), np.int64(-1))


_INT64_MIN, _INT64_MAX, _UINT64_MAX = -(2**63), 2**63 - 1, 2**64 - 1


def integer_ids(exact: Sequence[int], /) -> NDArray[Any]:
    """Store exact Python integers as case ids without changing one of them.

    ``int64`` if they all fit, else ``uint64`` if none is negative and all are below
    ``2**64``, else their decimal strings. Use it wherever integer ids of different logs
    meet: NumPy would silently promote ``int64`` with ``uint64`` to ``float64``.

    Examples
    --------
    >>> from intarsia.core import integer_ids
    >>> integer_ids([3, 2**63 - 1]).dtype, integer_ids([3, 2**63]).dtype
    (dtype('int64'), dtype('uint64'))
    >>> integer_ids([-3, 2**63]).tolist(), integer_ids([2**64]).tolist()
    (['-3', '9223372036854775808'], ['18446744073709551616'])
    """
    if not len(exact):
        return np.empty(0, dtype=np.int64)
    low, high = min(exact), max(exact)
    if low >= _INT64_MIN and high <= _INT64_MAX:
        return np.array(exact, dtype=np.int64)
    if low >= 0 and high <= _UINT64_MAX:
        return np.array(exact, dtype=np.uint64)
    return np.asarray([str(i) for i in exact])


def normalize_case_ids(uniques: list[Any], /) -> tuple[NDArray[Any], NDArray[np.int64]]:
    """Give case ids one dtype and their canonical (sorted) order.

    This is the rule :class:`~intarsia.core.EventLog` applies to its case column. **No id
    ever changes its value or merges with another**:

    * all ids are whole numbers within ``int64``: ``int64``;
    * none is negative and at least one is in ``[2**63, 2**64)`` (unsigned 64-bit hashes):
      ``uint64``, exactly;
    * no 64-bit integer type holds them all (a negative id together with one of ``2**63``
      or more, or an id outside ``[-2**63, 2**64)``): their exact decimal strings;
    * anything else: ``str``.

    Floats that are whole numbers count as those numbers (``3.0`` is ``3``, ``2.0**63`` is
    ``9223372036854775808``); a float that is not whole is never made an integer.

    Parameters
    ----------
    uniques
        The first result of :func:`factorize`.

    Returns
    -------
    case_ids
        Sorted unique ids (two inputs may collapse into one, e.g. ``1`` and ``"1"``).
    remap
        Lookup from a code of :func:`factorize` to the position in ``case_ids``, with
        one extra trailing ``-1`` so that ``remap[codes]`` keeps ``-1`` for missing values.

    Examples
    --------
    >>> from intarsia.core import factorize, normalize_case_ids
    >>> uniques, codes = factorize(["c2", "c10", "c2"])
    >>> case_ids, remap = normalize_case_ids(uniques)
    >>> case_ids.tolist(), remap[codes].tolist()
    (['c10', 'c2'], [1, 0, 1])
    >>> normalize_case_ids([3.0, 1.0])[0]
    array([1, 3])
    >>> normalize_case_ids([2**63 + 1, 7])[0]
    array([                  7, 9223372036854775809], dtype=uint64)
    >>> normalize_case_ids([2**63 + 1, -7])[0].tolist()
    ['-7', '9223372036854775809']
    """
    uniques, types = plain_scalars(uniques)  # type: ignore[assignment]
    if not uniques:
        return np.empty(0, dtype=np.int64), _remap(np.empty(0, dtype=np.int64))
    is_int = all(issubclass(t, int | np.integer) and not issubclass(t, bool) for t in types)
    if not is_int and all(issubclass(t, float | np.floating) for t in types):
        as_float = np.asarray(uniques, dtype=np.float64)
        is_int = bool(np.all(np.isfinite(as_float)) and np.all(as_float == np.rint(as_float)))
    if is_int:
        # Exact Python integers: int() of a whole float or of a NumPy integer loses
        # nothing, and comparing them cannot wrap around the way `astype(int64)` does.
        raw = integer_ids([int(u) for u in uniques])
    elif types == {str}:
        raw = np.asarray(uniques)
    else:
        raw = np.asarray([u if type(u) is str else str(u) for u in uniques])
    ids, inverse = np.unique(raw, return_inverse=True)
    return ids, _remap(inverse)


def normalize_activities(uniques: list[Any], /) -> tuple[tuple[str, ...], NDArray[np.int64]]:
    """Normalize labels to ``str`` and sort the vocabulary.

    This is the rule :class:`~intarsia.core.EventLog` applies to its activity column; it
    suits any column of labels (resources, roles, segments).

    Parameters
    ----------
    uniques
        The first result of :func:`factorize`.

    Returns
    -------
    activities
        Sorted tuple of distinct labels (two inputs may collapse into one, e.g. ``1``
        and ``"1"``).
    remap
        Lookup from a code of :func:`factorize` to the position in ``activities``, with
        one extra trailing ``-1`` so that ``remap[codes]`` keeps ``-1`` for missing values.

    Examples
    --------
    >>> from intarsia.core import factorize, normalize_activities
    >>> uniques, codes = factorize(["ship", "pay", None, "ship"])
    >>> labels, remap = normalize_activities(uniques)
    >>> labels, remap[codes].tolist()
    (('pay', 'ship'), [1, 0, -1, 1])
    """
    uniques = plain_scalars(uniques)[0]  # type: ignore[assignment]
    labels = [u if type(u) is str else str(u) for u in uniques]
    vocabulary = tuple(sorted(set(labels)))
    index = {label: i for i, label in enumerate(vocabulary)}
    return vocabulary, _remap(np.fromiter((index[x] for x in labels), np.int64, len(labels)))
