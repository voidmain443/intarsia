"""Process executions: the connected components of the object graph."""

from __future__ import annotations

from collections.abc import Collection
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from intarsia.core import COUNT, SECONDS, OptionError, Seed, Table, as_rng, piece, to_seconds
from intarsia.ocel._filters import object_mask
from intarsia.ocel._ocel import OCEL

__all__ = ["executions", "sample_executions", "select_executions"]

Ints = NDArray[np.int64]


class _Index(NamedTuple):
    size: int
    events: Ints  # execution of every event
    objects: Ints  # execution of every object, -1 for ignored types


def _components(n: int, a: Ints, b: Ints) -> Ints:
    """Smallest node of the component of every node (hook to the minimum, then shortcut)."""
    root = np.arange(n, dtype=np.int64)
    while a.shape[0]:
        ra, rb = root[a], root[b]
        differ = ra != rb
        if not differ.any():
            break
        a, b, ra, rb = a[differ], b[differ], ra[differ], rb[differ]
        np.minimum.at(root, np.maximum(ra, rb), np.minimum(ra, rb))
        while True:
            up = root[root]
            if np.array_equal(up, root):
                break
            root = up
    return root


def _index(ocel: OCEL, ignore: str | Collection[str]) -> _Index:
    names = [ignore] if isinstance(ignore, str) else list(ignore)
    key = f"executions:{sorted(set(names))!r}"
    return ocel._cached(key, lambda: _find(ocel, names))


def _find(ocel: OCEL, ignore: Collection[str]) -> _Index:
    skipped = np.zeros(len(ocel.object_types), dtype=bool)
    for name in ignore:
        skipped[ocel._type_code(name)] = True
    counts = ~skipped[ocel.object_type_codes]
    events, objects = ocel._pairs()
    active = counts[objects]
    events, objects = events[active], objects[active]
    # A chain through the objects of an event connects them as well as all pairs would.
    inside = events[1:] == events[:-1]
    link = counts[ocel._source] & counts[ocel._target]
    root = _components(
        ocel.n_objects,
        np.concatenate([objects[:-1][inside], ocel._source[link]]),
        np.concatenate([objects[1:][inside], ocel._target[link]]),
    )
    n_events, n_objects = ocel.n_events, ocel.n_objects
    # Label events by component; an event without (counted) objects is one of its own.
    label = n_objects + np.arange(n_events, dtype=np.int64)
    label[events] = root[objects]
    # Number executions by their first event, those without events last.
    first = np.full(n_objects + n_events, -1, dtype=np.int64)
    first[label[::-1]] = np.arange(n_events, dtype=np.int64)[::-1]
    owned = np.zeros(n_objects + n_events, dtype=bool)
    owned[root[counts]] = True
    owned[label] = True
    present = np.flatnonzero(owned)
    late = np.where(first[present] < 0, n_events, first[present])
    present = present[np.lexsort((present, late))]
    number = np.full(n_objects + n_events, -1, dtype=np.int64)
    number[present] = np.arange(present.shape[0])
    of_object = np.where(counts, number[root], -1)
    return _Index(present.shape[0], number[label], of_object)


@piece
def executions(ocel: OCEL, /, *, ignore: str | Collection[str] = ()) -> Table:
    """The process executions of a log: groups of objects connected by events or relations.

    Two objects belong to the same execution if they share an event or an object-to-object
    relation, directly or through other objects. This generalizes the case of an ordinary log.

    Parameters
    ----------
    ignore
        Object types that do not connect. A customer or a product takes part in everything and
        would otherwise tie the whole log into one execution.

    Returns
    -------
    Table
        ``execution`` (a number, in order of the first event), ``events``, ``objects`` (ignored
        types not counted), ``start``, ``end`` and ``duration`` in seconds.

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=20)
    >>> ia.ocel.executions(ocel).select("execution", "events", "objects").head(2)
    execution  events  objects
            0     ...      ...
            1     ...      ...
    [2 rows × 3 columns]
    """
    index = _index(ocel, ignore)
    sizes = np.bincount(index.events, minlength=index.size)
    members = index.objects[index.objects >= 0]
    start = np.full(index.size, np.datetime64("NaT", "ns"))
    end = start.copy()
    times = ocel.timestamps  # ascending, so the last write per execution is the latest event
    end[index.events] = times
    start[index.events[::-1]] = times[::-1]
    return Table(
        {
            "execution": np.arange(index.size),
            "events": sizes,
            "objects": np.bincount(members, minlength=index.size),
            "start": start,
            "end": end,
            "duration": to_seconds(end - start),
        },
        units={"events": COUNT, "objects": COUNT, "duration": SECONDS},
    )


def _take(ocel: OCEL, index: _Index, chosen: NDArray[np.bool_]) -> OCEL:
    events = chosen[index.events]
    objects = np.zeros(ocel.n_objects, dtype=bool)
    counted = index.objects >= 0
    objects[counted] = chosen[index.objects[counted]]
    objects[ocel.relation_objects[events[ocel.relation_events]]] = True  # ignored types
    return ocel._select(events, objects)


@piece
def select_executions(
    ocel: OCEL,
    /,
    *,
    containing: str | Collection[str] | None = None,
    numbers: int | Collection[int] | None = None,
    ignore: str | Collection[str] = (),
) -> OCEL:
    """Keep whole process executions.

    Parameters
    ----------
    containing
        Object ids; every execution with one of these objects is kept.
    numbers
        Execution numbers as shown by `executions` (called with the same ``ignore``).
    ignore
        Object types that do not connect, see `executions`.

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=20)
    >>> part = ocel | ia.ocel.select_executions(containing="o-1")
    >>> ia.ocel.executions(part).n_rows, "o-1" in part.object_ids
    (1, True)
    """
    if (containing is None) == (numbers is None):
        raise OptionError("select_executions(): pass either containing= or numbers=")
    index = _index(ocel, ignore)
    chosen = np.zeros(index.size, dtype=bool)
    if numbers is not None:
        wanted = np.atleast_1d(np.asarray(numbers if isinstance(numbers, int) else list(numbers)))
        if wanted.shape[0]:
            if wanted.dtype.kind not in "iu" or wanted.min() < 0 or wanted.max() >= index.size:
                raise OptionError(
                    f"select_executions(): numbers must be integers from 0 to {index.size - 1}"
                )
            chosen[wanted] = True
        return _take(ocel, index, chosen)
    assert containing is not None
    members = index.objects[object_mask(ocel, containing, "select_executions()")]
    if (members < 0).any():
        raise OptionError(
            "select_executions(): containing= names an object of an ignored type; it belongs to "
            "no single execution"
        )
    chosen[members] = True
    return _take(ocel, index, chosen)


@piece
def sample_executions(
    ocel: OCEL,
    /,
    *,
    n: int | None = None,
    frac: float | None = None,
    seed: Seed = None,
    ignore: str | Collection[str] = (),
) -> OCEL:
    """Keep a random sample of process executions.

    Sampling whole executions keeps every object with its complete history, which sampling
    events or objects would not.

    Parameters
    ----------
    n, frac
        How many executions, or which share of them (exactly one of the two).
    seed
        Makes the sample reproducible.
    ignore
        Object types that do not connect, see `executions`.

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=50)
    >>> small = ocel | ia.ocel.sample_executions(n=3, seed=1)
    >>> ia.ocel.executions(small).n_rows
    3
    """
    if (n is None) == (frac is None):
        raise OptionError("sample_executions(): pass either n= or frac=")
    index = _index(ocel, ignore)
    if frac is not None:
        if not 0 <= frac <= 1:
            raise OptionError(f"sample_executions(): frac must be between 0 and 1, got {frac!r}")
        n = round(frac * index.size)
    assert n is not None
    if not 0 <= n <= index.size:
        raise OptionError(
            f"sample_executions(): n must be between 0 and the number of executions "
            f"({index.size}), got {n!r}"
        )
    chosen = np.zeros(index.size, dtype=bool)
    chosen[as_rng(seed).choice(index.size, size=n, replace=False)] = True
    return _take(ocel, index, chosen)
