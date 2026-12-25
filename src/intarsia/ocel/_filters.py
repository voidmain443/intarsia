"""Pieces that select a part of an object-centric log."""

from __future__ import annotations

from collections.abc import Collection, Iterable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    OptionError,
    SchemaError,
    TimestampLike,
    format_cell,
    parse_timestamp,
    piece,
    warn_missing_activities,
)
from intarsia.ocel._arrays import id_text
from intarsia.ocel._ocel import OCEL, Orphans

__all__ = [
    "filter_event_attribute",
    "filter_event_types",
    "filter_object_attribute",
    "filter_object_types",
    "filter_time",
    "select_objects",
]


def _names(values: str | Iterable[Any]) -> list[Any]:
    return [values] if isinstance(values, str) or not isinstance(values, Iterable) else list(values)


def _one_of(keep: Any, drop: Any, what: str) -> tuple[list[Any], bool]:
    if (keep is None) == (drop is None):
        raise OptionError(f"{what}: pass either keep= or drop=")
    return _names(drop if keep is None else keep), keep is not None


def _by_type(
    vocabulary: tuple[str, ...],
    codes: NDArray[np.int64],
    keep: Any,
    drop: Any,
    where: str,
    noun: str,
) -> NDArray[np.bool_]:
    wanted, positive = _one_of(keep, drop, where)
    warn_missing_activities(vocabulary, wanted, where=where, what=noun)
    hit = np.fromiter((v in wanted for v in vocabulary), dtype=bool, count=len(vocabulary))
    out: NDArray[np.bool_] = (hit == positive)[codes]
    return out


@piece
def filter_event_types(
    ocel: OCEL,
    /,
    *,
    keep: str | Collection[str] | None = None,
    drop: str | Collection[str] | None = None,
    orphans: Orphans = "drop",
) -> OCEL:
    """Keep (or drop) the events of some types.

    Objects left without any event are removed too, unless ``orphans="keep"``. A name that does
    not occur matches nothing and gives an `intarsia.MissingActivityWarning`.

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=20)
    >>> (ocel | ia.ocel.filter_event_types(keep=["place order", "pay order"])).event_types
    ('pay order', 'place order')
    """
    mask = _by_type(
        ocel.event_types, ocel.event_type_codes, keep, drop, "filter_event_types()", "activity"
    )
    return ocel.filter_events(mask, orphans=orphans)


@piece
def filter_object_types(
    ocel: OCEL,
    /,
    *,
    keep: str | Collection[str] | None = None,
    drop: str | Collection[str] | None = None,
    orphans: Orphans = "drop",
) -> OCEL:
    """Keep (or drop) the objects of some types.

    Events left without any object are removed too, unless ``orphans="keep"``. A name that does
    not occur matches nothing and gives an `intarsia.MissingActivityWarning`.

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=20)
    >>> ia.ocel.filter_object_types(ocel, drop="package").object_types
    ('item', 'order')
    """
    mask = _by_type(
        ocel.object_types,
        ocel.object_type_codes,
        keep,
        drop,
        "filter_object_types()",
        "object type",
    )
    return ocel.filter_objects(mask, orphans=orphans)


@piece
def filter_time(
    ocel: OCEL,
    /,
    *,
    start: TimestampLike | None = None,
    end: TimestampLike | None = None,
    orphans: Orphans = "drop",
) -> OCEL:
    """Keep the events with ``start <= timestamp < end``.

    Attribute values of the remaining objects are kept in full, also changes outside the range.

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=20)
    >>> march = ia.ocel.filter_time(ocel, start="2024-03-04", end="2024-03-05")
    >>> str(march.time_range[1])[:10]
    '2024-03-04'
    """
    mask = np.ones(ocel.n_events, dtype=bool)
    if start is not None:
        mask &= ocel.timestamps >= parse_timestamp(start)
    if end is not None:
        mask &= ocel.timestamps < parse_timestamp(end)
    return ocel.filter_events(mask, orphans=orphans)


def _matches(
    values: NDArray[Any], keep: Any, drop: Any, low: Any, high: Any, what: str
) -> NDArray[np.bool_]:
    """Which cells satisfy the predicate; missing cells never match ``keep`` or a bound."""
    if keep is None and drop is None and low is None and high is None:
        raise OptionError(f"{what}: pass keep=, drop=, min= or max=")
    if keep is not None and drop is not None:
        raise OptionError(f"{what}: pass either keep= or drop=")
    kind = values.dtype.kind
    mask = np.ones(values.shape[0], dtype=bool)
    if kind == "M":
        low, high = (None if v is None else parse_timestamp(v) for v in (low, high))
    try:
        if low is not None:
            mask &= _compare(values, low, lower=True)
        if high is not None:
            mask &= _compare(values, high, lower=False)
    except TypeError:
        bound = low if low is not None else high
        raise SchemaError(
            f"{what}: values such as {format_cell(next(v for v in values if v is not None))!r} "
            f"cannot be compared with {bound!r}"
        ) from None
    chosen = keep if keep is not None else drop
    if chosen is not None:
        wanted = _names(chosen)
        if kind == "M":
            hit = np.isin(values, np.asarray([parse_timestamp(v) for v in wanted]))
        else:
            options = set(wanted)
            cells = values.tolist()
            hit = np.fromiter((v in options for v in cells), dtype=bool, count=len(cells))
        mask &= hit if keep is not None else ~hit
    return mask


def _compare(values: NDArray[Any], bound: Any, *, lower: bool) -> NDArray[np.bool_]:
    out = np.zeros(values.shape[0], dtype=bool)
    if values.dtype.kind == "O":
        there = np.fromiter((v is not None for v in values), dtype=bool, count=values.shape[0])
    else:
        there = np.ones(values.shape[0], dtype=bool)
    cells = values[there]
    out[there] = np.asarray(cells >= bound if lower else cells <= bound, dtype=bool)
    return out


@piece
def filter_event_attribute(
    ocel: OCEL,
    /,
    *,
    name: str,
    keep: Any = None,
    drop: Any = None,
    min: Any = None,
    max: Any = None,
    orphans: Orphans = "drop",
) -> OCEL:
    """Keep the events whose attribute ``name`` satisfies a condition.

    Parameters
    ----------
    name
        The attribute.
    keep, drop
        One value or a collection of values to keep or to drop.
    min, max
        Bounds, both inclusive. An event without a value satisfies neither ``keep`` nor a bound.
    orphans
        Whether objects left without any event stay (``"keep"``) or go (``"drop"``).

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=20)
    >>> web = ocel | ia.ocel.filter_event_attribute(name="channel", keep="web")
    >>> web.event_types
    ('place order',)
    """
    mask = _matches(ocel.event_attr(name), keep, drop, min, max, "filter_event_attribute()")
    return ocel.filter_events(mask, orphans=orphans)


@piece
def filter_object_attribute(
    ocel: OCEL,
    /,
    *,
    name: str,
    keep: Any = None,
    drop: Any = None,
    min: Any = None,
    max: Any = None,
    object_type: str | None = None,
    at: TimestampLike | None = None,
    orphans: Orphans = "drop",
) -> OCEL:
    """Keep the objects whose attribute ``name`` satisfies a condition, with their events.

    Parameters
    ----------
    name, keep, drop, min, max
        The condition, as in `filter_event_attribute`.
    object_type
        Test only objects of this type and keep all objects of the other types.
    at
        Use the values as of this time instead of the final ones.
    orphans
        Whether events left without any object stay (``"keep"``) or go (``"drop"``).

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=20)
    >>> big = ocel | ia.ocel.filter_object_attribute(name="amount", min=200)
    >>> big.object_types, bool((big.object_attr("amount") >= 200).all())
    (('order',), True)
    """
    mask = _matches(
        ocel.object_attr(name, at=at), keep, drop, min, max, "filter_object_attribute()"
    )
    if object_type is not None:
        others = np.ones(ocel.n_objects, dtype=bool)
        others[ocel.objects_of_type(object_type)] = False
        mask |= others
    return ocel.filter_objects(mask, orphans=orphans)


@piece
def select_objects(ocel: OCEL, /, *, ids: str | Collection[str], related: bool = True) -> OCEL:
    """Keep the events of some objects.

    Parameters
    ----------
    ids
        Object ids. Unknown ids raise.
    related
        Also keep the other objects that take part in those events (default), or only the
        objects asked for.

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=20)
    >>> one = ia.ocel.select_objects(ocel, ids="o-1")
    >>> one.object_types, one.n_events < ocel.n_events
    (('item', 'order'), True)
    >>> ia.ocel.select_objects(ocel, ids="o-1", related=False).object_ids
    array(['o-1'], dtype='<U3')
    """
    mask = object_mask(ocel, ids, "select_objects()")
    if not related:
        return ocel.filter_objects(mask)
    events = np.zeros(ocel.n_events, dtype=bool)
    events[ocel.relation_events[mask[ocel.relation_objects]]] = True
    keep = mask.copy()
    keep[ocel.relation_objects[events[ocel.relation_events]]] = True
    return ocel._select(events, keep)


def object_mask(ocel: OCEL, ids: str | Collection[str], what: str) -> NDArray[np.bool_]:
    """Mask of the objects with these ids."""
    wanted = {id_text(v) for v in _names(ids)}
    mask = np.fromiter((v in wanted for v in ocel.object_ids.tolist()), bool, ocel.n_objects)
    if int(mask.sum()) != len(wanted):
        unknown = sorted(wanted - set(ocel.object_ids[mask].tolist()))
        raise SchemaError(f"{what}: no object with id {unknown[0]!r} ({len(unknown)} unknown)")
    return mask
