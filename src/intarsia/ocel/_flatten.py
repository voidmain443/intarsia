"""Flattening: from many objects per event to one case per event, and what it costs."""

from __future__ import annotations

from collections.abc import Collection
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    AUTO,
    COUNT,
    SHARE,
    EventLog,
    IntarsiaError,
    OptionError,
    SchemaError,
    Table,
    infer_roles,
    object_array,
    piece,
    to_datetime64,
)
from intarsia.ocel._arrays import dense
from intarsia.ocel._ocel import OCEL, free_name

__all__ = ["flatten", "flatten_all", "flattening_effects"]

Ints = NDArray[np.int64]


def _rows(ocel: OCEL, code: int) -> tuple[Ints, Ints]:
    """Flattened rows of one type: ``(event, object)`` indices sorted by object, then time."""
    block = ocel.objects_of_type(ocel.object_types[code])
    events, offsets = ocel._by_object()
    lengths = np.diff(offsets[block.start : block.stop + 1])
    objects = np.repeat(np.arange(block.start, block.stop, dtype=np.int64), lengths)
    return events[offsets[block.start] : offsets[block.stop]], objects


def _related(ocel: OCEL, code: int) -> NDArray[Any]:
    """Per event, its objects of one type: an id if there is never more than one, else a tuple."""
    events, objects = ocel._pairs()
    chosen = ocel.object_type_codes[objects] == code
    events, ids = events[chosen], ocel.object_ids[objects[chosen]]
    counts = np.bincount(events, minlength=ocel.n_events)
    if not counts.shape[0] or int(np.max(counts)) <= 1:
        return dense(events, ids, ocel.n_events)
    names = ids.tolist()
    ends = np.cumsum(counts).tolist()
    cells = []
    at = 0
    for end in ends:
        cells.append(tuple(names[at:end]))
        at = end
    return object_array(cells)


@piece
def flatten(
    ocel: OCEL,
    /,
    *,
    object_type: str,
    case: str = "case_id",
    activity: str = "activity",
    timestamp: str = "timestamp",
    event_id: str | None = "event_id",
    related: bool = True,
    attributes: Literal["final", "event"] = "final",
) -> EventLog:
    """Turn the log into an ordinary `EventLog` with one case per object of a type.

    The case of an object consists of all events related to it, in time order.

    Parameters
    ----------
    object_type
        The type that becomes the case.
    case, activity, timestamp
        Names of these columns in the result.
    event_id
        Name of the column with the original event id, or ``None`` to leave it out. An id that
        occurs in several cases marks an event that flattening has duplicated.
    related
        Keep the related objects of the other types, in one column per type named after the
        type. If no event of the log has more than one object of a type, the cells are ids (or
        ``None``); otherwise they are tuples of ids.
    attributes
        What to do with object attributes that change: ``"final"`` stores the last value as a
        case attribute; ``"event"`` stores the value at the time of each event in an event
        column, so that nothing from the future leaks into the past.

    Notes
    -----
    Flattening distorts, and different types distort differently:

    * *Deficiency*: events without an object of the type disappear, as do objects without
      events (an `EventLog` has no empty cases).
    * *Convergence*: an event with several objects of the type is copied into each of their
      cases, so counts and costs are inflated.
    * *Divergence*: a case contains several events with the same activity that belong to
      different objects of another type. In the flat log they look like a loop.

    `flattening_effects` measures all three.

    Columns whose names collide get a prefix: ``event.<name>`` for event attributes and
    ``<object type>.<name>`` for everything that comes from objects.

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.OCEL.from_event_table(
    ...     {
    ...         "activity": ["order", "pack", "pack", "pay"],
    ...         "timestamp": ["2024-05-01", "2024-05-02", "2024-05-03", "2024-05-04"],
    ...         "order_id": ["o1", "o1", "o1", "o1"],
    ...         "item_ids": [["i1", "i2"], ["i1"], ["i2"], None],
    ...     },
    ...     objects={"order": "order_id", "item": "item_ids"},
    ... )
    >>> ia.ocel.flatten(ocel, object_type="order").to_traces()  # "pack" seems to repeat
    [('order', 'pack', 'pack', 'pay')]
    >>> ia.ocel.flatten(ocel, object_type="item").to_traces()  # "order" twice, "pay" is gone
    [('order', 'pack'), ('order', 'pack')]
    """
    if attributes not in ("final", "event"):
        raise OptionError(f"attributes must be 'final' or 'event', got {attributes!r}")
    code = ocel._type_code(object_type)
    events, objects = _rows(ocel, code)
    columns: dict[str, Any] = {
        case: ocel.object_ids[objects],
        activity: ocel.activities[events],
        timestamp: ocel.timestamps[events],
    }
    if len(columns) != 3 or event_id in columns:
        raise SchemaError("case=, activity=, timestamp= and event_id= must be different names")
    if event_id is not None:
        columns[event_id] = ocel.event_ids[events]
    named: list[str] = []
    for name in ocel.event_attributes:
        named.append(free_name(name, columns, "event"))
        columns[named[-1]] = _narrow(ocel.event_attr(name)[events])
    if related:
        for other, name in enumerate(ocel.object_types):
            if other != code:
                columns[free_name(name, columns, name)] = _related(ocel, other)[events]

    block = ocel.objects_of_type(object_type)
    present = np.unique(objects)
    case_attrs: dict[str, NDArray[Any]] = {}
    for name, attr in ocel._object_attrs.items():
        assert attr.times is not None
        mine = (attr.rows >= block.start) & (attr.rows < block.stop)
        if not mine.any():
            continue
        if attributes == "event" and bool((attr.times[mine] != 0).any()):
            free = free_name(name, columns, object_type)
            columns[free] = _as_seen(ocel, name, events, objects)
            named.append(free)
        else:
            values = _narrow(ocel.object_attr(name)[present])
            case_attrs[free_name(name, [*columns, *case_attrs], object_type)] = values
    # A name may have been claimed by an event column after it was given to a case attribute.
    clash = [name for name in case_attrs if name in columns]
    for name in clash:
        case_attrs[free_name(name, [*columns, *case_attrs], object_type)] = case_attrs.pop(name)

    log = EventLog.from_columns(
        columns,
        case=case,
        activity=activity,
        timestamp=timestamp,
        start_timestamp=start_column(ocel, named),
        resource=_role("resource", named),
    )
    for name, values in case_attrs.items():
        log = log.with_case_attr(name, values)
    return log


def _narrow(values: NDArray[Any]) -> NDArray[Any]:
    """Give a column with gaps its proper type if the chosen rows have no gap."""
    if values.dtype.kind != "O":
        return values
    kinds = set(map(type, values.tolist()))
    if kinds in ({str}, {bool}):
        return np.asarray(values.tolist())
    return values


def _as_seen(ocel: OCEL, name: str, events: Ints, objects: Ints) -> NDArray[Any]:
    """Value of an object attribute at the time of each flattened event."""
    attr = ocel._object_attrs[name]
    assert attr.times is not None
    n = objects.shape[0]
    # Merge assignments and events by (object, time); an assignment at the time of an event
    # counts as already made. The last assignment before each event is a running maximum.
    since = np.where(attr.times == 0, np.iinfo(np.int64).min, attr.times)
    when = ocel.timestamps[events].astype(np.int64)
    owner = np.concatenate([attr.rows, objects])
    is_event = np.concatenate([np.zeros(attr.rows.shape[0], bool), np.ones(n, bool)])
    order = np.lexsort((is_event, np.concatenate([since, when]), owner))
    position = np.where(is_event[order], -1, order)
    last = np.maximum.accumulate(position)
    source = np.empty(n, dtype=np.int64)
    here = is_event[order]
    source[order[here] - attr.rows.shape[0]] = last[here]
    found = source >= 0
    found[found] = attr.rows[source[found]] == objects[found]
    return dense(np.flatnonzero(found), attr.values[source[found]], n)


def start_column(ocel: OCEL, names: Collection[str]) -> str | None:
    """The event attribute that holds the start time of the events, if there is one."""
    name = _role("start_timestamp", [n for n in names if n in ocel.event_attributes])
    if name is None or ocel._event_attrs[name].values.dtype.kind == "M":
        return name
    try:
        to_datetime64(ocel.event_attr(name))
    except (IntarsiaError, TypeError, ValueError):
        return None
    return name


def _role(role: Literal["start_timestamp", "resource"], names: list[str]) -> str | None:
    """The attribute that plays an optional role, by its name; ``None`` if none or unclear."""
    options: dict[str, Any] = {"start_timestamp": None, "resource": None, role: AUTO}
    free = [n for n in names if n not in ("\x00c", "\x00a", "\x00t")]
    try:
        roles = infer_roles(
            [*free, "\x00c", "\x00a", "\x00t"],
            case="\x00c",
            activity="\x00a",
            timestamp="\x00t",
            **options,
        )
    except SchemaError:
        return None
    return roles.resource if role == "resource" else roles.start_timestamp


@piece
def flatten_all(
    ocel: OCEL, /, *, related: bool = True, attributes: Literal["final", "event"] = "final"
) -> dict[str, EventLog]:
    """Flatten once per object type: ``{object type: EventLog}``.

    See `flatten` for the options.

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=20)
    >>> {name: log.n_cases for name, log in ia.ocel.flatten_all(ocel).items()}["order"]
    20
    """
    return {
        name: flatten(ocel, object_type=name, related=related, attributes=attributes)
        for name in ocel.object_types
    }


@piece
def flattening_effects(ocel: OCEL, /) -> Table:
    """How much flattening to each object type would distort the log.

    Returns
    -------
    Table
        One row per object type:

        ``events``
            events related to the type;
        ``lost_events``
            events that disappear (*deficiency*);
        ``flat_events``
            events in the flattened log;
        ``duplicated_events``
            events copied into more than one case (*convergence*);
        ``inflation``
            ``flat_events / events``: 1 means that nothing is counted twice;
        ``divergent_events``
            events in the flattened log whose case contains the same activity again with
            different objects of other types (*divergence*);
        ``divergence``
            their share of ``flat_events``.

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.OCEL.from_event_table(
    ...     {
    ...         "activity": ["order", "pack", "pack", "pay"],
    ...         "timestamp": ["2024-05-01", "2024-05-02", "2024-05-03", "2024-05-04"],
    ...         "order_id": ["o1", "o1", "o1", "o1"],
    ...         "item_ids": [["i1", "i2"], ["i1"], ["i2"], None],
    ...     },
    ...     objects={"order": "order_id", "item": "item_ids"},
    ... )
    >>> effects = ia.ocel.flattening_effects(ocel)
    >>> effects.select("object_type", "lost_events", "duplicated_events", "divergent_events")
    object_type  lost_events  duplicated_events  divergent_events
    item                   1                  1                 0
    order                  0                  0                 2
    [2 rows × 4 columns]
    """
    pair_events, pair_objects = ocel._pairs()
    # A random 64-bit number per object: the sum over an event identifies its set of objects.
    salt = np.random.default_rng(0x6A6F67616B).integers(
        1, 2**63, size=max(ocel.n_objects, 1), dtype=np.uint64
    )
    everything = np.zeros(ocel.n_events, dtype=np.uint64)
    np.add.at(everything, pair_events, salt[pair_objects])
    n_types = len(ocel.event_types)
    records = []
    for code, name in enumerate(ocel.object_types):
        events, objects = _rows(ocel, code)
        flat = events.shape[0]
        per_event = np.bincount(events, minlength=ocel.n_events)
        covered = int((per_event > 0).sum())
        own = np.zeros(ocel.n_events, dtype=np.uint64)
        np.add.at(own, events, salt[objects])
        others = (everything - own)[events]
        group = objects * n_types + ocel.event_type_codes[events]
        order = np.lexsort((others, group))
        group, others = group[order], others[order]
        divergent = 0
        if flat:
            starts: Ints = np.flatnonzero(np.concatenate([[True], group[1:] != group[:-1]]))
            sizes = np.append(starts[1:], flat) - starts
            mixed = others[starts] != others[starts + sizes - 1]
            divergent = int(sizes[mixed].sum())
        records.append(
            {
                "object_type": name,
                "events": covered,
                "lost_events": ocel.n_events - covered,
                "flat_events": flat,
                "duplicated_events": int((per_event > 1).sum()),
                "inflation": flat / covered if covered else float("nan"),
                "divergent_events": divergent,
                "divergence": divergent / flat if flat else float("nan"),
            }
        )
    names = (
        "object_type", "events", "lost_events", "flat_events", "duplicated_events", "inflation",
        "divergent_events", "divergence",
    )  # fmt: skip
    units = {name: COUNT for name in names if name.endswith("events")} | {"divergence": SHARE}
    return Table.from_records(records, columns=names, units=units)
