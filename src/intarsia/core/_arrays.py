"""Small array helpers that every module needs: one home instead of private copies."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["nested_lists", "object_array", "plain_scalars", "read_only", "unmasked"]

_PLAIN: tuple[tuple[type, Any], ...] = (
    (float, float.__float__),
    (int, int.__int__),
    (str, str.__str__),
)


def plain_scalars(values: Sequence[Any], /) -> tuple[Sequence[Any], set[type]]:
    """Replace instances of ``float``, ``int`` and ``str`` subclasses by plain values.

    A value that *is* a number is stored as that number: a ``float`` subclass that
    carries details, an ``IntEnum`` member or a ``StrEnum`` member must give the same
    column as the plain ``float``, ``int`` or ``str`` it equals. Code that classifies
    Python values by their exact type calls this first. ``bool`` cannot be subclassed
    and is left alone, so a column of booleans stays boolean.

    Returns
    -------
    tuple
        The values (the same object when nothing had to change, otherwise a new list)
        and the set of their exact types afterwards.

    Examples
    --------
    >>> import enum
    >>> from intarsia.core import plain_scalars
    >>> class Score(float):
    ...     note = "carries details"
    >>> class Level(enum.IntEnum):
    ...     LOW = 1
    >>> values, types = plain_scalars([Score(0.5), Level.LOW, True, None])
    >>> values, sorted(t.__name__ for t in types)
    ([0.5, 1, True, None], ['NoneType', 'bool', 'float', 'int'])
    """
    types = set(map(type, values))
    convert: dict[type, Any] = {}
    for kind in types:
        if kind in (int, float, bool, str) or issubclass(kind, np.generic):
            continue
        for base, plain in _PLAIN:
            if issubclass(kind, base):
                convert[kind] = plain
                break
    if not convert:
        return values, types
    out = [convert[type(v)](v) if type(v) in convert else v for v in values]
    return out, set(map(type, out))


def unmasked(values: Any, /) -> Any:
    """Turn the masked entries of a ``numpy.ma.MaskedArray`` into ordinary missing values.

    A masked entry is a missing value. intarsia stores plain arrays, so a masked array is
    converted once, where it enters: masked datetimes and timedeltas become ``NaT``,
    masked floats ``nan``, and masked entries of every other kind (strings, booleans,
    integers, objects) ``None`` in an ``object`` array. Integers are *not* converted to
    float, which would change values above 2**53: they stay exact Python integers next
    to ``None``. An array without masked entries comes back as a plain array of the same
    dtype, without a copy. Anything that is not a masked array is returned as it is.

    Examples
    --------
    >>> import numpy as np
    >>> from intarsia.core import unmasked
    >>> unmasked(np.ma.array([1.5, 2.5], mask=[False, True])).tolist()
    [1.5, nan]
    >>> unmasked(np.ma.array([1, 2**63], mask=[True, False], dtype=np.uint64)).tolist()
    [None, 9223372036854775808]
    >>> unmasked(np.ma.array(["a", "b"], mask=[False, True])).tolist()
    ['a', None]
    >>> unmasked(np.ma.array([1, 2])).dtype.name
    'int64'
    """
    if not isinstance(values, np.ma.MaskedArray):
        return values
    data = np.asarray(values.data)
    mask = np.ma.getmaskarray(values)
    if data.ndim == 0:  # numpy.ma.masked itself, or a masked scalar
        return None if bool(mask) else data[()]
    if not mask.any():
        return data
    out: NDArray[Any]
    if data.dtype.kind in "Mm":
        out = data.copy()
        out[mask] = np.array("NaT", dtype=data.dtype)
    elif data.dtype.kind in "fc":
        out = data.copy()
        out[mask] = np.nan
    else:
        out = data.astype(object)
        out[mask] = None
    return out


def read_only(arr: NDArray[Any], /) -> NDArray[Any]:
    """Return ``arr`` so that it cannot be written to: itself if it already is read-only,
    otherwise a read-only view (no copy; the caller's array stays writable).

    The rule of the library: **an array that an intarsia object hands out is read-only**.
    Pass every array through this function before you store it in, or return it from, a
    log, a table, a model or a result; users who want to change it make a ``.copy()``.

    Examples
    --------
    >>> from intarsia.core import read_only
    >>> mine = np.arange(3)
    >>> shown = read_only(mine)
    >>> shown.flags.writeable, mine.flags.writeable, np.shares_memory(shown, mine)
    (False, True, True)
    >>> read_only(shown) is shown
    True
    """
    if arr.flags.writeable:
        arr = arr.view()
        arr.flags.writeable = False
    return arr


def object_array(values: Sequence[Any], /) -> NDArray[Any]:
    """Build a one-dimensional ``object`` array with one cell per element.

    Unlike ``np.array(values, dtype=object)`` this never makes a 2-D array out of
    equal-length tuples or lists, which is what a column of variants needs.

    Examples
    --------
    >>> from intarsia.core import object_array
    >>> object_array([("a", "b"), ("a", "c")]).shape
    (2,)
    >>> np.array([("a", "b"), ("a", "c")], dtype=object).shape
    (2, 2)
    """
    return np.fromiter(values, dtype=object, count=len(values))


def nested_lists(arr: NDArray[Any], /) -> list[Any]:
    """Return a column as a Python list in which tuple cells are lists.

    Arrow and polars read a list cell as a list value and refuse or misread tuples; use
    this when handing an ``object`` column to them.

    Examples
    --------
    >>> from intarsia.core import nested_lists, object_array
    >>> nested_lists(object_array([("a", "b"), None, "x"]))
    [['a', 'b'], None, 'x']
    """
    return [list(v) if isinstance(v, tuple) else v for v in arr.tolist()]
