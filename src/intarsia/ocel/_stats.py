"""Statistics of object-centric logs."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from intarsia.core import COUNT, SECONDS, SHARE, OptionError, Table, piece
from intarsia.ocel._arrays import ranges
from intarsia.ocel._ocel import OCEL, _labels, free_name

__all__ = [
    "event_type_stats",
    "interaction_matrix",
    "lifecycle_durations",
    "object_graph",
    "object_lifecycles",
    "object_type_stats",
    "objects_per_event",
]

Ints = NDArray[np.int64]
_SPREAD = ("mean", "median", "p90", "min", "max")


def _per_event(ocel: OCEL) -> NDArray[np.int64]:
    """``(object type, event)`` counts of related objects."""
    events, objects = ocel._pairs()
    n_types, n = len(ocel.object_types), ocel.n_events
    keys = ocel.object_type_codes[objects] * n + events
    return np.bincount(keys, minlength=n_types * n).reshape(n_types, n)


@piece
def object_type_stats(ocel: OCEL, /) -> Table:
    """Objects per type.

    Returns
    -------
    Table
        ``object_type``, ``objects``, ``share`` of all objects, ``objects_without_events``,
        ``events`` (with at least one object of the type) and ``events_per_object`` (mean over
        all objects of the type).

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=20)
    >>> ia.ocel.object_type_stats(ocel)["object_type"].tolist()
    ['item', 'order', 'package']
    """
    n_types = len(ocel.object_types)
    codes = ocel.object_type_codes
    objects = np.bincount(codes, minlength=n_types)
    lengths = np.diff(ocel._by_object()[1])
    covered = (_per_event(ocel) > 0).sum(axis=1)
    return Table(
        {
            "object_type": np.asarray(ocel.object_types, dtype=str),
            "objects": objects,
            "share": objects / max(ocel.n_objects, 1),
            "objects_without_events": np.bincount(codes[lengths == 0], minlength=n_types),
            "events": covered.astype(np.int64),
            "events_per_object": np.bincount(codes, weights=lengths, minlength=n_types)
            / np.maximum(objects, 1),
        },
        units={"objects": COUNT, "share": SHARE, "objects_without_events": COUNT, "events": COUNT},
    )


@piece
def event_type_stats(ocel: OCEL, /) -> Table:
    """Events per type (activity).

    Returns
    -------
    Table
        ``activity``, ``events``, ``share`` and, for every object type, a column named after
        the type with the mean number of its objects per event of this activity.

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=20)
    >>> stats = ia.ocel.event_type_stats(ocel)
    >>> stats.filter(stats["activity"] == "pay order").to_records()[0]["order"]
    1.0
    """
    n = len(ocel.event_types)
    codes = ocel.event_type_codes
    counts = np.bincount(codes, minlength=n)
    data: dict[str, Any] = {
        "activity": np.asarray(ocel.event_types, dtype=str),
        "events": counts,
        "share": counts / max(ocel.n_events, 1),
    }
    for name, row in zip(ocel.object_types, _per_event(ocel), strict=True):
        mean = np.bincount(codes, weights=row, minlength=n) / np.maximum(counts, 1)
        data[free_name(name, data, "type")] = mean
    return Table(data, units={"events": COUNT, "share": SHARE})


@piece
def objects_per_event(ocel: OCEL, /, *, distribution: bool = False) -> Table:
    """How many objects of each type an event has.

    Parameters
    ----------
    distribution
        Return the full distribution instead of a summary.

    Returns
    -------
    Table
        The summary has ``object_type``, ``events`` (with at least one object of the type) and,
        over those events, ``mean``, ``median`` and ``max``. The distribution has
        ``object_type``, ``objects`` (0, 1, 2, ...), ``events`` and ``share`` of all events.

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=20)
    >>> summary = ia.ocel.objects_per_event(ocel)
    >>> dict(zip(summary["object_type"].tolist(), summary["max"].tolist()))["order"]
    1
    """
    counts = _per_event(ocel)
    records: list[dict[str, Any]] = []
    for name, row in zip(ocel.object_types, counts, strict=True):
        if distribution:
            sizes = np.bincount(row) if row.shape[0] else np.empty(0, dtype=np.int64)
            for size in np.flatnonzero(sizes).tolist():
                records.append(
                    {
                        "object_type": name,
                        "objects": size,
                        "events": int(sizes[size]),
                        "share": float(sizes[size] / row.shape[0]),
                    }
                )
        else:
            some = row[row > 0]
            records.append(
                {
                    "object_type": name,
                    "events": int(some.shape[0]),
                    "mean": float(some.mean()) if some.shape[0] else float("nan"),
                    "median": float(np.median(some)) if some.shape[0] else float("nan"),
                    "max": int(some.max()) if some.shape[0] else 0,
                }
            )
    names = (
        ("object_type", "objects", "events", "share")
        if distribution
        else ("object_type", "events", "mean", "median", "max")
    )
    units = (
        {"objects": COUNT, "events": COUNT, "share": SHARE}
        if distribution
        else {"events": COUNT, "max": COUNT}
    )
    return Table.from_records(records, columns=names, units=units)


@piece
def object_lifecycles(ocel: OCEL, /) -> Table:
    """The life of every object: when it is first and last seen.

    Returns
    -------
    Table
        ``object_id``, ``object_type``, ``events``, ``start``, ``end`` and ``duration`` in
        seconds. Objects without events have ``NaT`` and ``nan``.

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=20)
    >>> ia.ocel.object_lifecycles(ocel).n_rows == ocel.n_objects
    True
    """
    events, offsets = ocel._by_object()
    lengths = np.diff(offsets)
    alive = lengths > 0
    start = np.full(ocel.n_objects, np.datetime64("NaT", "ns"))
    end = start.copy()
    start[alive] = ocel.timestamps[events[offsets[:-1][alive]]]
    end[alive] = ocel.timestamps[events[offsets[1:][alive] - 1]]
    duration = np.full(ocel.n_objects, np.nan)
    duration[alive] = (end[alive] - start[alive]).astype(np.int64) / 1e9
    return Table(
        {
            "object_id": ocel.object_ids,
            "object_type": _labels(ocel.object_types, ocel.object_type_codes),
            "events": lengths,
            "start": start,
            "end": end,
            "duration": duration,
        },
        units={"events": COUNT, "duration": SECONDS},
    )


@piece
def lifecycle_durations(ocel: OCEL, /) -> Table:
    """Time from the first to the last event of an object, summarized per object type.

    Returns
    -------
    Table
        ``object_type``, ``objects`` (with at least one event), then ``mean``, ``median``,
        ``p90``, ``min`` and ``max`` in seconds.

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=20)
    >>> table = ia.ocel.lifecycle_durations(ocel)
    >>> bool((table["min"] <= table["median"]).all())
    True
    """
    lives = object_lifecycles(ocel)
    records = []
    for code, name in enumerate(ocel.object_types):
        values = lives["duration"][ocel.object_type_codes == code]
        values = values[~np.isnan(values)]
        row: dict[str, Any] = {"object_type": name, "objects": int(values.shape[0])}
        if values.shape[0]:
            row |= {
                "mean": float(values.mean()),
                "median": float(np.median(values)),
                "p90": float(np.quantile(values, 0.9)),
                "min": float(values.min()),
                "max": float(values.max()),
            }
        else:
            row |= dict.fromkeys(_SPREAD, float("nan"))
        records.append(row)
    return Table.from_records(
        records,
        columns=("object_type", "objects", *_SPREAD),
        units={"objects": COUNT, **dict.fromkeys(_SPREAD, SECONDS)},
    )


@piece
def interaction_matrix(ocel: OCEL, /) -> Table:
    """How often two object types meet in one event.

    Returns
    -------
    Table
        ``object_type`` and one column per type. A cell counts the events with objects of both
        types; on the diagonal, the events with at least two objects of the type.

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.OCEL.from_event_table(
    ...     {
    ...         "activity": ["order", "pack", "pay"],
    ...         "timestamp": ["2024-05-01", "2024-05-02", "2024-05-03"],
    ...         "order_id": ["o1", "o1", "o1"],
    ...         "item_ids": [["i1", "i2"], ["i1"], None],
    ...     },
    ...     objects={"order": "order_id", "item": "item_ids"},
    ... )
    >>> ia.ocel.interaction_matrix(ocel)
    object_type  item  order
    item            1      2
    order           2      0
    [2 rows × 3 columns]
    """
    counts = _per_event(ocel)
    there = (counts > 0).astype(np.int64)
    matrix = there @ there.T
    np.fill_diagonal(matrix, (counts > 1).sum(axis=1))
    data: dict[str, Any] = {"object_type": np.asarray(ocel.object_types, dtype=str)}
    for name, column in zip(ocel.object_types, matrix.T, strict=True):
        data[free_name(name, data, "type")] = column.copy()
    return Table(data, units={name: COUNT for name in data if name != "object_type"})


@piece
def object_graph(ocel: OCEL, /, *, relations: Literal["all", "objects", "events"] = "all") -> Table:
    """Which objects are connected, and how.

    Parameters
    ----------
    relations
        ``"objects"`` for the object-to-object relations stored in the log, ``"events"`` for
        pairs of objects that occur in the same event, ``"all"`` for both.

    Returns
    -------
    Table
        ``source_id``, ``target_id``, ``source_type``, ``target_type``, ``relation``
        (``"object"`` or ``"event"``), ``qualifier`` (object relations only) and ``events``: the
        number of events that contain both objects. Pairs from events have no direction and are
        listed once.

    Notes
    -----
    An event with ``k`` objects contributes ``k * (k - 1) / 2`` pairs, so events with thousands
    of objects make the result very large. Filter them out first, or ask for ``"objects"``.

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.OCEL.from_event_table(
    ...     {
    ...         "activity": ["order", "pack"],
    ...         "timestamp": ["2024-05-01", "2024-05-02"],
    ...         "order_id": ["o1", "o1"],
    ...         "item_ids": [["i1", "i2"], ["i1"]],
    ...     },
    ...     objects={"order": "order_id", "item": "item_ids"},
    ... )
    >>> ia.ocel.object_graph(ocel).select("source_id", "target_id", "events")
    source_id  target_id  events
    i1         i2              1
    i1         o1              2
    i2         o1              1
    [3 rows × 3 columns]
    """
    if relations not in ("all", "objects", "events"):
        raise OptionError(f"relations must be 'all', 'objects' or 'events', got {relations!r}")
    n = max(ocel.n_objects, 1)
    events, objects = ocel._pairs()
    sizes = np.bincount(events, minlength=ocel.n_events)
    # Pair every relation with the later relations of the same event.
    ends = np.cumsum(sizes)[events] if events.shape[0] else events
    here = np.arange(events.shape[0], dtype=np.int64)
    partners = ends - here - 1
    left = np.repeat(objects, partners)
    right = objects[ranges(here + 1, partners)]
    keys, counts = np.unique(left * n + right, return_counts=True)

    source, target = ocel._source, ocel._target
    o2o_events = np.zeros(source.shape[0], dtype=np.int64)
    if keys.shape[0] and source.shape[0]:
        wanted = np.minimum(source, target) * n + np.maximum(source, target)
        at = np.minimum(np.searchsorted(keys, wanted), keys.shape[0] - 1)
        o2o_events = np.where(keys[at] == wanted, counts[at], 0)
    if relations == "objects":
        keys, counts = keys[:0], counts[:0]
    qualifiers = _labels(ocel._qualifiers, ocel._o2o_qualifier)
    if relations == "events":
        source, target, qualifiers = source[:0], target[:0], qualifiers[:0]
        o2o_events = o2o_events[:0]
    a, b = np.concatenate([source, keys // n]), np.concatenate([target, keys % n])
    codes = ocel.object_type_codes
    return Table(
        {
            "source_id": ocel.object_ids[a],
            "target_id": ocel.object_ids[b],
            "source_type": _labels(ocel.object_types, codes[a]),
            "target_type": _labels(ocel.object_types, codes[b]),
            "relation": np.concatenate(
                [np.full(source.shape[0], "object"), np.full(keys.shape[0], "event")]
            ),
            "qualifier": np.concatenate([qualifiers, np.full(keys.shape[0], "")]),
            "events": np.concatenate([o2o_events, counts]).astype(np.int64),
        },
        units={"events": COUNT},
    )
