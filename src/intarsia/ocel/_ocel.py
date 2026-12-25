"""``OCEL``: the immutable object-centric event log."""

from __future__ import annotations

import hashlib
import html
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, NoReturn, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from intarsia.core import (
    AUTO,
    Auto,
    ColumnNotFoundError,
    EventLog,
    MissingValueError,
    OptionError,
    PieceError,
    Pipeable,
    SchemaError,
    Table,
    TimestampLike,
    count_noun,
    format_cell,
    object_array,
    parse_timestamp,
    read_only,
    to_datetime64,
)
from intarsia.ocel._arrays import (
    EPOCH,
    Attr,
    as_columns,
    dense,
    encode,
    group_ids,
    hash_array,
    locate,
    pick,
    same_values,
    shortlex_after,
    text_ids,
    time_key,
    typed,
)

if TYPE_CHECKING:
    from intarsia.ocel._ocdfg import OCDFG

__all__ = ["OCEL"]

R = TypeVar("R")
Ints = NDArray[np.int64]
Strs = NDArray[np.str_]
Relation = tuple[Ints, Ints, Strs]
RawAttr = tuple[Ints, Any]
RawTimedAttr = tuple[Ints, Any, Ints]
Orphans = Literal["drop", "keep"]
Dangling = Literal["error", "drop"]

_EVENT_ID = ("event_id", "ocel_event_id", "ocel_id", "ocel:eid", "eid", "id")
_EVENT_TYPE = ("activity", "event_type", "ocel_type", "ocel:activity", "concept:name", "type")
_TIME = ("timestamp", "time", "ocel_time", "ocel:timestamp", "time:timestamp")
_OBJECT_ID = ("object_id", "ocel_object_id", "ocel_id", "ocel:oid", "oid", "id")
_OBJECT_TYPE = ("object_type", "ocel_type", "ocel:type", "type")
_QUALIFIER = ("qualifier", "ocel_qualifier", "ocel:qualifier")
_SOURCE = ("source_id", "ocel_source_id", "ocel:oid", "source")
_TARGET = ("target_id", "ocel_target_id", "ocel:oid_2", "target")
_ATTRIBUTE = ("attribute", "name", "field")


class OCEL(Pipeable):
    """An immutable object-centric event log with value semantics.

    In an ordinary event log every event belongs to one case. Here an event may concern any
    number of *objects* of different *types*: a "pack" event concerns one package and the
    items in it. Nothing is flattened in advance; `intarsia.ocel.flatten` turns the log into an
    ordinary `EventLog` for whichever object type you want to look at.

    Do not call ``OCEL(...)``. Use a constructor:

    * :meth:`from_event_table` for one event table with several id columns (the usual case),
    * :meth:`from_tables` for separate event, object and relation tables,
    * :meth:`from_log` for an ordinary event log,
    * `intarsia.ocel.read` for OCEL 2.0 files.

    **Contents.** Events have an id, a type (the activity), a timestamp and attributes.
    Objects have an id, a type and attributes whose values may change over time. Relations
    connect events to objects, and objects to objects, each with a *qualifier* (a text that
    names the role, possibly empty). Ids are text and unique: no two events, and no two
    objects of any type, share one.

    **Canonical layout.** Whatever the input order, events are sorted by timestamp, ties by id
    (shorter ids first, so ``e9`` comes before ``e10``); objects by type, then id; relations
    by event, object, qualifier, without duplicates. Every exposed array is read-only.

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.OCEL.from_event_table(
    ...     {
    ...         "activity": ["order", "pack", "pack", "ship"],
    ...         "timestamp": ["2024-05-01", "2024-05-02", "2024-05-03", "2024-05-04"],
    ...         "order_id": ["o1", "o1", "o1", None],
    ...         "item_ids": [["i1", "i2"], ["i1"], ["i2"], ["i1", "i2"]],
    ...     },
    ...     objects={"order": "order_id", "item": "item_ids"},
    ... )
    >>> ocel
    OCEL(4 events · 3 objects · 2 object types · 3 activities · 2024-05-01 → 2024-05-04)
    >>> ocel | ia.ocel.flatten(object_type="item")
    EventLog(2 cases · 6 events · 3 activities · 2024-05-01 → 2024-05-04)
    """

    __slots__ = (
        "__weakref__",
        "_cache",
        "_event_attrs",
        "_event_codes",
        "_event_ids",
        "_event_types",
        "_o2o_qualifier",
        "_object_attrs",
        "_object_codes",
        "_object_ids",
        "_object_types",
        "_qualifiers",
        "_rel_event",
        "_rel_object",
        "_rel_qualifier",
        "_source",
        "_target",
        "_timestamps",
    )
    __array_ufunc__ = None

    _event_ids: Strs
    _event_types: tuple[str, ...]
    _event_codes: Ints
    _timestamps: NDArray[np.datetime64]
    _object_ids: Strs
    _object_types: tuple[str, ...]
    _object_codes: Ints
    _rel_event: Ints
    _rel_object: Ints
    _rel_qualifier: Ints
    _source: Ints
    _target: Ints
    _o2o_qualifier: Ints
    _qualifiers: tuple[str, ...]
    _event_attrs: dict[str, Attr]
    _object_attrs: dict[str, Attr]
    _cache: dict[str, Any]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise PieceError(
            "OCEL cannot be built with OCEL(...). Use OCEL.from_event_table, OCEL.from_tables, "
            "OCEL.from_log or intarsia.ocel.read."
        )

    # ================================================================== construction

    @classmethod
    def _assemble(
        cls,
        *,
        event_ids: Strs,
        event_labels: Strs,
        timestamps: NDArray[np.datetime64],
        object_ids: Strs,
        object_labels: Strs,
        relations: Relation,
        object_relations: Relation,
        event_attrs: Mapping[str, RawAttr],
        object_attrs: Mapping[str, RawTimedAttr],
    ) -> OCEL:
        """Validate and bring into canonical form (internal; every constructor ends here).

        Relations and attributes refer to events and objects by their input position.
        """
        _check_unique(event_ids, "event")
        _check_unique(object_ids, "object")
        event_types, event_codes = encode(event_labels)
        object_types, object_codes = encode(object_labels)
        nat = np.isnat(timestamps)
        if nat.any():
            raise MissingValueError(
                f"{int(nat.sum())} of {nat.shape[0]} events have no timestamp, for example "
                f"{str(event_ids[int(np.argmax(nat))])!r}. Every event needs one."
            )

        event_order = _event_order(timestamps, event_ids)
        object_order = _object_order(object_codes, object_ids)
        event_rank = _inverse(event_order)
        object_rank = _inverse(object_order)

        self = object.__new__(cls)
        self._cache = {}
        self._event_ids = read_only(event_ids[event_order])
        self._event_types = event_types
        self._event_codes = read_only(event_codes[event_order])
        self._timestamps = read_only(timestamps[event_order])
        self._object_ids = read_only(object_ids[object_order])
        self._object_types = object_types
        self._object_codes = read_only(object_codes[object_order])

        qualifiers, codes = encode(np.concatenate([relations[2], object_relations[2]]))
        self._qualifiers = qualifiers
        cut = relations[2].shape[0]
        self._rel_event, self._rel_object, self._rel_qualifier = _canonical_relation(
            event_rank[relations[0]], object_rank[relations[1]], codes[:cut]
        )
        self._source, self._target, self._o2o_qualifier = _canonical_relation(
            object_rank[object_relations[0]], object_rank[object_relations[1]], codes[cut:]
        )

        self._event_attrs = {}
        for name in sorted(event_attrs):
            rows, raw = event_attrs[name]
            values, present = typed(raw, event_codes[rows])
            rows = event_rank[rows[present]]
            if rows.shape[0]:
                if bool((rows[1:] <= rows[:-1]).any()):
                    order = np.argsort(rows, kind="stable")
                    rows, values = rows[order], values[order]
                _check_one_value(rows, None, values, name, self._event_ids)
                self._event_attrs[name] = Attr(rows, values)
        self._object_attrs = {}
        for name in sorted(object_attrs):
            rows, raw, times = object_attrs[name]
            values, present = typed(raw, object_codes[rows])
            rows, times = object_rank[rows[present]], times[present]
            if rows.shape[0]:
                order = np.lexsort((time_key(times), rows))
                rows, values, times = rows[order], values[order], times[order]
                fresh = _check_one_value(rows, times, values, name, self._object_ids)
                self._object_attrs[name] = Attr(rows[fresh], values[fresh], times[fresh])
        return self

    @classmethod
    def from_event_table(
        cls,
        table: Any,
        /,
        *,
        objects: Mapping[str, str | Sequence[str]] | Sequence[str],
        activity: str | Auto = AUTO,
        timestamp: str | Auto = AUTO,
        event_id: str | None = None,
        object_attributes: Mapping[str, Sequence[str]] | None = None,
        sep: str | None = None,
        prefix_ids: bool = False,
        unit: str | None = None,
        missing: Literal["error", "drop"] = "error",
    ) -> OCEL:
        """Build a log from one event table that has several id columns.

        This is the front door for behavioral and ERP data: keep every id column instead of
        choosing one as the case.

        Parameters
        ----------
        table
            One row per event: a dict of columns, a list of dicts, a `Table`, or a pandas,
            polars or Arrow table.
        objects
            ``{object type: id column}``, or a list of columns that then also name the types.
            Several columns for one type (``{"user": ["sender", "receiver"]}``) use the column
            name as the qualifier. A cell holds one id, a list of ids, a delimited string (see
            ``sep``) or nothing (missing, empty text or an empty list).
        activity, timestamp
            Their columns; inferred from well-known names by default.
        event_id
            Column with unique event ids. By default events are named ``e1``, ``e2``, ... in
            row order, so events with equal timestamps keep the order of the table.
        object_attributes
            ``{object type: columns}``: columns that describe an object rather than the event.
            The first value counts from the beginning; when a later event shows another value,
            it is recorded as a change at the time of that event.
        sep
            Split text cells of the id columns at this separator, e.g. ``","``.
        prefix_ids
            Name objects ``"<type>:<id>"``. Needed when two types use the same ids, such as
            running numbers.
        unit
            Unit of numeric timestamps: ``"s"``, ``"ms"``, ``"us"`` or ``"ns"``.
        missing
            ``"drop"`` discards events without an activity or timestamp; ``"error"`` raises.

        Notes
        -----
        All remaining columns become event attributes.

        Examples
        --------
        >>> import intarsia as ia
        >>> clicks = [
        ...     {"event_name": "view", "ts": 10, "user": 7, "session": "s1", "order": None},
        ...     {"event_name": "buy", "ts": 20, "user": 7, "session": "s1", "order": 501},
        ...     {"event_name": "refund", "ts": 90, "user": 7, "session": None, "order": 501},
        ... ]
        >>> ocel = ia.ocel.OCEL.from_event_table(
        ...     clicks, activity="event_name", objects=["user", "session", "order"], unit="s"
        ... )
        >>> ocel.relations.head(3)
        event_id  object_id  object_type  qualifier
        e1        s1         session
        e1        7          user
        e2        501        order
        [3 rows × 4 columns]
        """
        what = "OCEL.from_event_table"
        columns = as_columns(table, what)
        types = _object_columns(objects, columns, what)
        used = {c for cols in types.values() for c in cols}
        activity = _infer(activity, "activity", columns, used, what)
        timestamp = _infer(timestamp, "timestamp", columns, used, what)
        labels, no_label = _ids(pick(columns, activity, what), what, activity)
        try:
            times = to_datetime64(pick(columns, timestamp, what), unit=unit)
        except SchemaError as exc:
            raise SchemaError(f"{what}: column {timestamp!r}: {exc}") from None
        n = labels.shape[0]
        if event_id is None:
            ids = np.char.add("e", np.arange(1, n + 1).astype(str)) if n else labels
            no_id = np.zeros(n, dtype=bool)
        else:
            ids, no_id = _ids(pick(columns, event_id, what), what, event_id)
        keep = _present(
            {activity: no_label, timestamp: np.isnat(times), str(event_id): no_id}, missing, what
        )
        position = np.cumsum(keep) - 1  # input row -> event

        # -- objects and relations -------------------------------------------------------
        taken: dict[str, str] = {}
        object_ids: list[Strs] = []
        object_labels: list[Strs] = []
        pairs: dict[str, tuple[Ints, Ints]] = {}
        relations: list[Relation] = []
        offset = 0
        for name, cols in types.items():
            parts = [_id_cells(pick(columns, c, what), sep, what, c) for c in cols]
            rows = np.concatenate([p[0] for p in parts])
            raw = np.concatenate([p[1] for p in parts])
            roles = np.repeat(
                np.asarray(cols if len(cols) > 1 else [""]), [p[0].shape[0] for p in parts]
            )
            alive = keep[rows]
            if not alive.all():
                rows, raw, roles = rows[alive], raw[alive], roles[alive]
            distinct, codes = group_ids(raw)
            if prefix_ids:
                distinct = np.char.add(f"{name}:", distinct) if distinct.shape[0] else distinct
            else:
                for text in distinct.tolist():
                    if taken.setdefault(text, name) != name:
                        raise SchemaError(
                            f"{what}: id {text!r} is used by the object types {taken[text]!r} "
                            f"and {name!r}, but object ids must be unique. Pass "
                            f"prefix_ids=True to name them '{taken[text]}:{text}' and "
                            f"'{name}:{text}'."
                        )
            pairs[name] = (position[rows], codes + offset)
            relations.append((*pairs[name], roles))
            object_ids.append(distinct)
            object_labels.append(np.full(distinct.shape[0], name))
            offset += distinct.shape[0]

        ids, times, labels = ids[keep], times[keep], labels[keep]

        # -- attributes --------------------------------------------------------------------
        described = _described(object_attributes, types, columns, what)
        roles_used = used | {activity, timestamp, event_id}
        object_attrs: dict[str, RawTimedAttr] = {}
        if described:
            rank = _inverse(_event_order(times, ids))
            for column, owners in described.items():
                values = _pick_rows(columns[column], keep)
                found = [_history(*pairs[owner], values, times, rank) for owner in owners]
                object_attrs[column] = (
                    np.concatenate([f[0] for f in found]),
                    _join([f[1] for f in found]),
                    np.concatenate([f[2] for f in found]),
                )
        every = np.arange(ids.shape[0], dtype=np.int64)
        event_attrs = {
            name: (every, _pick_rows(values, keep))
            for name, values in columns.items()
            if name not in roles_used and name not in described
        }
        nothing = np.empty(0, dtype=np.int64)
        return cls._assemble(
            event_ids=ids,
            event_labels=labels,
            timestamps=times,
            object_ids=np.concatenate(object_ids) if object_ids else np.empty(0, dtype=str),
            object_labels=(
                np.concatenate(object_labels) if object_labels else np.empty(0, dtype=str)
            ),
            relations=(
                np.concatenate([r[0] for r in relations] or [nothing]),
                np.concatenate([r[1] for r in relations] or [nothing]),
                np.concatenate([r[2] for r in relations] or [np.empty(0, dtype=str)]),
            ),
            object_relations=_no_relations(),
            event_attrs=event_attrs,
            object_attrs=object_attrs,
        )

    @classmethod
    def from_tables(
        cls,
        *,
        events: Any,
        objects: Any = None,
        relations: Any = None,
        object_relations: Any = None,
        object_changes: Any = None,
        unit: str | None = None,
        dangling: Dangling = "error",
    ) -> OCEL:
        """Build a log from separate tables of events, objects and relations.

        Each table is a dict of columns, a list of dicts, a `Table`, or a pandas, polars or
        Arrow table. Columns are recognized by name; the first name below is the usual one,
        and the names of the OCEL 2.0 relational format (``ocel_id``, ``ocel_type``, ...) work
        as well.

        Parameters
        ----------
        events
            ``event_id``, ``activity`` (or ``event_type``), ``timestamp``; every other column
            is an event attribute.
        objects
            ``object_id``, ``object_type``; every other column is an attribute whose value
            holds from the beginning. May be omitted if ``relations`` has an ``object_type``
            column.
        relations
            ``event_id``, ``object_id`` and optionally ``qualifier``.
        object_relations
            ``source_id``, ``target_id`` and optionally ``qualifier``.
        object_changes
            Attribute values that changed later: ``object_id``, ``attribute``, ``timestamp``,
            ``value``.
        unit
            Unit of numeric timestamps.
        dangling
            What to do with relations and changes that mention an unknown event or object:
            ``"error"`` raises, ``"drop"`` ignores them.

        Examples
        --------
        >>> import intarsia as ia
        >>> ocel = ia.ocel.OCEL.from_tables(
        ...     events=[
        ...         {"event_id": "e1", "activity": "create", "timestamp": "2024-05-01"},
        ...         {"event_id": "e2", "activity": "pay", "timestamp": "2024-05-03"},
        ...     ],
        ...     objects={"object_id": ["o1"], "object_type": ["order"], "price": [10.0]},
        ...     relations={"event_id": ["e1", "e2"], "object_id": ["o1", "o1"]},
        ...     object_changes=[
        ...         {
        ...             "object_id": "o1",
        ...             "attribute": "price",
        ...             "timestamp": "2024-05-02",
        ...             "value": 9.0,
        ...         }
        ...     ],
        ... )
        >>> ocel.objects_at("2024-05-01")["price"], ocel.objects_at()["price"]
        (array([10.]), array([9.]))

        The tables of a log build the same log again (except that integer attributes with gaps
        are shown, and so read back, as floats; files keep them as integers):

        >>> again = ia.ocel.OCEL.from_tables(
        ...     events=ocel.events,
        ...     objects=ocel.objects,
        ...     relations=ocel.relations,
        ...     object_relations=ocel.object_relations,
        ...     object_changes=ocel.object_changes,
        ... )
        >>> again == ocel
        True
        """
        if dangling not in ("error", "drop"):
            raise OptionError(f"dangling must be 'error' or 'drop', got {dangling!r}")
        ev = as_columns(events, "events")
        id_col = _known(ev, _EVENT_ID, "events", "event id")
        type_col = _known(ev, _EVENT_TYPE, "events", "activity")
        time_col = _known(ev, _TIME, "events", "timestamp")
        event_ids = _required_ids(ev[id_col], "events", id_col)
        event_labels = _required_ids(ev[type_col], "events", type_col)
        timestamps = _times(ev[time_col], unit, "events", time_col)

        rel = {} if relations is None else as_columns(relations, "relations")
        rel_event = rel_object = np.empty(0, dtype=str)
        if rel:
            rel_event = _required_ids(
                *_column(rel, _EVENT_ID[:2] + _EVENT_ID[3:5], "relations", "event id")
            )
            rel_object = _required_ids(
                *_column(rel, _OBJECT_ID[:2] + _OBJECT_ID[3:5], "relations", "object id")
            )
        rel_type = next((c for c in _OBJECT_TYPE if c in rel), None)

        object_attrs: dict[str, RawTimedAttr] = {}
        if objects is not None:
            ob = as_columns(objects, "objects")
            if not ob:
                ob = {"object_id": [], "object_type": []}
            oid_col = _known(ob, _OBJECT_ID, "objects", "object id")
            otype_col = _known(ob, _OBJECT_TYPE, "objects", "object type")
            object_ids = _required_ids(ob[oid_col], "objects", oid_col)
            object_labels = _required_ids(ob[otype_col], "objects", otype_col)
            rows = np.arange(object_ids.shape[0], dtype=np.int64)
            start = np.zeros(rows.shape[0], dtype=np.int64)
            for name, values in ob.items():
                if name not in (oid_col, otype_col):
                    object_attrs[name] = (rows, values, start)
        elif rel_type is not None:
            object_labels = _required_ids(rel[rel_type], "relations", rel_type)
            object_ids, codes = group_ids(rel_object)
            first = np.full(object_ids.shape[0], -1, dtype=np.int64)
            first[codes[::-1]] = np.arange(codes.shape[0], dtype=np.int64)[::-1]
            clash = np.flatnonzero(object_labels != object_labels[first[codes]])
            if clash.shape[0]:
                at = int(clash[0])
                raise SchemaError(
                    f"relations: object {str(rel_object[at])!r} has two types, "
                    f"{str(object_labels[first[codes[at]]])!r} and {str(object_labels[at])!r}"
                )
            object_labels = object_labels[first]
        elif rel or object_relations is not None or object_changes is not None:
            raise SchemaError(
                "the types of the objects are unknown: pass objects=<table with object_id and "
                "object_type>, or add an 'object_type' column to relations"
            )
        else:
            object_ids = object_labels = np.empty(0, dtype=str)

        links = _link(
            (locate(event_ids, rel_event), locate(object_ids, rel_object)),
            (rel_event, rel_object),
            ("event", "object"),
            _qualifier(rel, rel_event.shape[0]),
            "relations",
            dangling,
        )
        o2o = _no_relations()
        ob_rel = (
            {} if object_relations is None else as_columns(object_relations, "object_relations")
        )
        if ob_rel:
            source = _required_ids(*_column(ob_rel, _SOURCE, "object_relations", "source object"))
            target = _required_ids(*_column(ob_rel, _TARGET, "object_relations", "target object"))
            o2o = _link(
                (locate(object_ids, source), locate(object_ids, target)),
                (source, target),
                ("object", "object"),
                _qualifier(ob_rel, source.shape[0]),
                "object_relations",
                dangling,
            )
        changes = {} if object_changes is None else as_columns(object_changes, "object_changes")
        if changes:
            _add_changes(object_attrs, changes, object_ids, unit, dangling)
        every = np.arange(event_ids.shape[0], dtype=np.int64)
        return cls._assemble(
            event_ids=event_ids,
            event_labels=event_labels,
            timestamps=timestamps,
            object_ids=object_ids,
            object_labels=object_labels,
            relations=links,
            object_relations=o2o,
            event_attrs={
                name: (every, values)
                for name, values in ev.items()
                if name not in (id_col, type_col, time_col)
            },
            object_attrs=object_attrs,
        )

    @classmethod
    def from_log(
        cls,
        log: EventLog,
        /,
        *,
        object_type: str = "case",
        objects: Mapping[str, str | Sequence[str]] | Sequence[str] = (),
        sep: str | None = None,
        prefix_ids: bool = False,
    ) -> OCEL:
        """Turn an ordinary event log into an object-centric one.

        Every case becomes an object of type ``object_type``, and the case attributes become
        its attributes. ``objects`` promotes more columns (or case attributes) to object types;
        it, ``sep`` and ``prefix_ids`` work as in :meth:`from_event_table`.

        Examples
        --------
        >>> import intarsia as ia
        >>> log = ia.datasets.request_handling()
        >>> ocel = ia.ocel.OCEL.from_log(log, object_type="request", objects=["resource"])
        >>> ocel.object_types, ocel.n_objects
        (('request', 'resource'), 13)
        >>> ia.ocel.flatten(ocel, object_type="request").to_traces() == log.to_traces()
        True
        """
        roles = log.roles
        timestamp = roles.require("timestamp", needed_for="OCEL.from_log()")
        columns: dict[str, Any] = dict(log.to_columns(case_attributes=True))
        more = _object_columns(objects, columns, "OCEL.from_log")
        if object_type in more:
            raise SchemaError(
                f"object type {object_type!r} is given twice: as object_type= and in objects="
            )
        used = {c for cols in more.values() for c in cols}
        return cls.from_event_table(
            columns,
            objects={object_type: roles.case, **more},
            activity=roles.activity,
            timestamp=timestamp,
            object_attributes={object_type: [c for c in log.case_columns if c not in used]},
            sep=sep,
            prefix_ids=prefix_ids,
        )

    # ================================================================== sizes and arrays

    @property
    def n_events(self) -> int:
        """Number of events."""
        return int(self._event_ids.shape[0])

    @property
    def n_objects(self) -> int:
        """Number of objects of all types."""
        return int(self._object_ids.shape[0])

    @property
    def n_relations(self) -> int:
        """Number of event-to-object relations (differently qualified ones count separately)."""
        return int(self._rel_event.shape[0])

    @property
    def n_object_relations(self) -> int:
        """Number of object-to-object relations."""
        return int(self._source.shape[0])

    def __len__(self) -> int:
        return self.n_events

    @property
    def event_types(self) -> tuple[str, ...]:
        """The activities that occur, sorted."""
        return self._event_types

    @property
    def object_types(self) -> tuple[str, ...]:
        """The object types that occur, sorted."""
        return self._object_types

    @property
    def event_ids(self) -> Strs:
        """Event ids, in canonical order (read-only, like every array here)."""
        return self._event_ids

    @property
    def event_type_codes(self) -> Ints:
        """Index into :attr:`event_types` for every event."""
        return self._event_codes

    @property
    def activities(self) -> Strs:
        """The activity of every event."""
        labels: Strs = self._cached(
            "activities", lambda: _labels(self._event_types, self._event_codes)
        )
        return labels

    @property
    def timestamps(self) -> NDArray[np.datetime64]:
        """The time of every event (naive UTC, ascending)."""
        return self._timestamps

    @property
    def object_ids(self) -> Strs:
        """Object ids, grouped by type."""
        return self._object_ids

    @property
    def object_type_codes(self) -> Ints:
        """Index into :attr:`object_types` for every object."""
        return self._object_codes

    @property
    def relation_events(self) -> Ints:
        """Index of the event of every event-to-object relation (ascending)."""
        return self._rel_event

    @property
    def relation_objects(self) -> Ints:
        """Index of the object of every event-to-object relation."""
        return self._rel_object

    @property
    def event_attributes(self) -> tuple[str, ...]:
        """Names of the event attributes."""
        return tuple(self._event_attrs)

    @property
    def object_attributes(self) -> tuple[str, ...]:
        """Names of the object attributes."""
        return tuple(self._object_attrs)

    @property
    def time_range(self) -> tuple[np.datetime64, np.datetime64] | None:
        """First and last timestamp, or ``None`` without events."""
        return (self._timestamps[0], self._timestamps[-1]) if self.n_events else None

    def event_attr(self, name: str, /) -> NDArray[Any]:
        """Values of an event attribute, one per event.

        Events without a value have ``nan``, ``NaT`` or ``None``, depending on the type; integers
        with gaps therefore appear as floats, unless they are too large to be exact as floats.
        """
        attr = self._attr(self._event_attrs, name, "event")
        return read_only(dense(attr.rows, attr.values, self.n_events))

    def object_attr(self, name: str, /, *, at: TimestampLike | None = None) -> NDArray[Any]:
        """Values of an object attribute, one per object, as of the time ``at``.

        By default these are the final values. Objects without a value have ``nan``, ``NaT`` or
        ``None``.
        """
        attr = self._attr(self._object_attrs, name, "object")
        moment = None if at is None else parse_timestamp(at)
        return read_only(dense(*attr.as_of(self.n_objects, moment), self.n_objects))

    def objects_of_type(self, object_type: str, /) -> slice:
        """The block of objects of one type (objects are grouped by type)."""
        code = self._type_code(object_type)
        low, high = np.searchsorted(self._object_codes, [code, code + 1]).tolist()
        return slice(low, high)

    # ================================================================== tables

    @property
    def events(self) -> Table:
        """The events: ``event_id``, ``activity``, ``timestamp`` and the attributes.

        An attribute called like one of these columns is shown as ``event.<name>``.
        """
        data: dict[str, Any] = {
            "event_id": self._event_ids,
            "activity": self.activities,
            "timestamp": self._timestamps,
        }
        for name in self._event_attrs:
            data[free_name(name, data, "event")] = self.event_attr(name)
        return Table(data)

    @property
    def objects(self) -> Table:
        """The objects: ``object_id``, ``object_type`` and the attribute values they start with.

        Later values are in :attr:`object_changes`; :meth:`objects_at` combines the two.
        """
        return self._objects(lambda attr: attr.initial())

    def objects_at(self, time: TimestampLike | None = None, /) -> Table:
        """The objects with their attribute values as of ``time`` (default: the final values)."""
        moment = None if time is None else parse_timestamp(time)
        return self._objects(lambda attr: attr.as_of(self.n_objects, moment))

    def _objects(self, choose: Callable[[Attr], tuple[Ints, NDArray[Any]]]) -> Table:
        data: dict[str, Any] = {
            "object_id": self._object_ids,
            "object_type": _labels(self._object_types, self._object_codes),
        }
        for name, attr in self._object_attrs.items():
            data[free_name(name, data, "object")] = dense(*choose(attr), self.n_objects)
        return Table(data)

    @property
    def object_changes(self) -> Table:
        """Attribute values that were assigned later than "from the beginning".

        Columns ``object_id``, ``object_type``, ``attribute``, ``timestamp`` and ``value``.
        """
        rows: list[Ints] = []
        names: list[Strs] = []
        times: list[Ints] = []
        values: list[Any] = []
        for name, attr in self._object_attrs.items():
            assert attr.times is not None
            late = attr.times != 0
            count = int(late.sum())
            rows.append(attr.rows[late])
            names.append(np.full(count, name))
            times.append(attr.times[late])
            late_values = attr.values[late]
            values.extend(
                list(late_values) if late_values.dtype.kind == "M" else late_values.tolist()
            )
        index = np.concatenate(rows) if rows else np.empty(0, dtype=np.int64)
        when = np.concatenate(times) if times else np.empty(0, dtype=np.int64)
        return Table(
            {
                "object_id": self._object_ids[index],
                "object_type": _labels(self._object_types, self._object_codes[index]),
                "attribute": np.concatenate(names) if names else np.empty(0, dtype=str),
                "timestamp": when.view("datetime64[ns]"),
                "value": _objects_array(values),
            }
        )

    @property
    def relations(self) -> Table:
        """Event-to-object relations: ``event_id``, ``object_id``, ``object_type``,
        ``qualifier``."""
        return Table(
            {
                "event_id": self._event_ids[self._rel_event],
                "object_id": self._object_ids[self._rel_object],
                "object_type": _labels(self._object_types, self._object_codes[self._rel_object]),
                "qualifier": _labels(self._qualifiers, self._rel_qualifier),
            }
        )

    @property
    def object_relations(self) -> Table:
        """Object-to-object relations: ``source_id``, ``target_id``, ``source_type``,
        ``target_type``, ``qualifier``."""
        return Table(
            {
                "source_id": self._object_ids[self._source],
                "target_id": self._object_ids[self._target],
                "source_type": _labels(self._object_types, self._object_codes[self._source]),
                "target_type": _labels(self._object_types, self._object_codes[self._target]),
                "qualifier": _labels(self._qualifiers, self._o2o_qualifier),
            }
        )

    def describe(self) -> Table:
        """Summary statistics of the log as a two-column `Table`.

        The same as :meth:`EventLog.describe <intarsia.core.EventLog.describe>` for an ordinary
        event log.

        Examples
        --------
        >>> import intarsia as ia
        >>> ia.ocel.datasets.order_management(n_orders=20).describe().head(4)
        metric            value
        events            ...
        activities        ...
        objects           ...
        object relations  ...
        [4 rows × 2 columns]
        """
        rows: list[tuple[str, Any]] = [
            ("events", self.n_events),
            ("activities", len(self._event_types)),
            ("objects", self.n_objects),
            ("object relations", self.n_object_relations),
        ]
        events, objects = self._pairs()
        counts = np.bincount(self._object_codes, minlength=len(self._object_types))
        for code, name in enumerate(self._object_types):
            chosen = events[self._object_codes[objects] == code]
            per_event = np.bincount(chosen, minlength=1)
            per_event = per_event[per_event > 0]
            detail = "no events"
            if per_event.shape[0]:
                detail = (
                    f"in {per_event.shape[0] / self.n_events:.0%} of events · "
                    f"{per_event.mean():.3g} per event (max {int(np.max(per_event))})"
                )
            rows.append((f"type {name}", f"{count_noun(int(counts[code]), 'object')} · {detail}"))
        if self.n_events:
            bare = self.n_events - int(np.unique(events).shape[0])
            rows += [
                ("events without objects", bare),
                ("first event", format_cell(self._timestamps[0])),
                ("last event", format_cell(self._timestamps[-1])),
            ]
        return Table(
            {
                "metric": [r[0] for r in rows],
                "value": object_array([r[1] for r in rows]),
            }
        )

    def summary(self) -> Table:
        """The log at a glance: the same table as :meth:`describe`."""
        return self.describe()

    # ================================================================== selection

    def filter_events(self, mask: ArrayLike, /, *, orphans: Orphans = "drop") -> OCEL:
        """Keep the events where ``mask`` is true, with their relations.

        Parameters
        ----------
        mask
            One boolean per event, aligned with :attr:`event_ids`.
        orphans
            ``"drop"`` also removes objects that are left without any event, ``"keep"`` keeps
            all objects.
        """
        keep = _mask(mask, self.n_events, "event")
        _check_orphans(orphans)
        alive = np.ones(self.n_objects, dtype=bool)
        if orphans == "drop":
            alive = np.zeros(self.n_objects, dtype=bool)
            alive[self._rel_object[keep[self._rel_event]]] = True
        return self._select(keep, alive)

    def filter_objects(self, mask: ArrayLike, /, *, orphans: Orphans = "drop") -> OCEL:
        """Keep the objects where ``mask`` is true, with their relations.

        Parameters
        ----------
        mask
            One boolean per object, aligned with :attr:`object_ids`.
        orphans
            ``"drop"`` also removes events that are left without any object, ``"keep"`` keeps
            all events.
        """
        keep = _mask(mask, self.n_objects, "object")
        _check_orphans(orphans)
        alive = np.ones(self.n_events, dtype=bool)
        if orphans == "drop":
            alive = np.zeros(self.n_events, dtype=bool)
            alive[self._rel_event[keep[self._rel_object]]] = True
        return self._select(alive, keep)

    def _select(self, events: NDArray[np.bool_], objects: NDArray[np.bool_]) -> OCEL:
        """Keep these events and objects and every relation between kept ones."""
        if events.all() and objects.all():
            return self
        new_event = np.cumsum(events) - 1
        new_object = np.cumsum(objects) - 1
        out = object.__new__(OCEL)
        out._cache = {}
        out._event_ids = read_only(_shrink(self._event_ids[events]))
        out._event_types, codes = _compact(self._event_types, self._event_codes[events])
        out._event_codes = read_only(codes)
        out._timestamps = read_only(self._timestamps[events])
        out._object_ids = read_only(_shrink(self._object_ids[objects]))
        out._object_types, codes = _compact(self._object_types, self._object_codes[objects])
        out._object_codes = read_only(codes)
        link = events[self._rel_event] & objects[self._rel_object]
        out._rel_event = read_only(new_event[self._rel_event[link]])
        out._rel_object = read_only(new_object[self._rel_object[link]])
        pair = objects[self._source] & objects[self._target]
        out._source = read_only(new_object[self._source[pair]])
        out._target = read_only(new_object[self._target[pair]])
        cut = int(link.sum())
        out._qualifiers, codes = _compact(
            self._qualifiers,
            np.concatenate([self._rel_qualifier[link], self._o2o_qualifier[pair]]),
        )
        out._rel_qualifier, out._o2o_qualifier = read_only(codes[:cut]), read_only(codes[cut:])
        out._event_attrs = {
            name: left
            for name, attr in self._event_attrs.items()
            if (left := attr.take(events, new_event, self._event_codes)) is not None
        }
        out._object_attrs = {
            name: left
            for name, attr in self._object_attrs.items()
            if (left := attr.take(objects, new_object, self._object_codes)) is not None
        }
        return out

    # ================================================================== identity

    def _state(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in _STATE}

    def equals(self, other: object, /) -> bool:
        """Whether ``other`` is an `OCEL` with the same content (``a == b`` is the same)."""
        if not isinstance(other, OCEL):
            return False
        if self is other:
            return True
        for name in _STATE:
            a, b = getattr(self, name), getattr(other, name)
            if isinstance(a, np.ndarray):
                if not same_values(a, b):
                    return False
            elif isinstance(a, dict):
                if a.keys() != b.keys() or not all(_same_attr(a[k], b[k]) for k in a):
                    return False
            elif a != b:
                return False
        return True

    def __eq__(self, other: object) -> bool:
        return self.equals(other) if isinstance(other, OCEL) else NotImplemented

    def __hash__(self) -> int:
        return hash(self.fingerprint())

    def fingerprint(self) -> str:
        """A stable hexadecimal hash of the content, equal for equal logs across processes."""

        def build() -> str:
            digest = hashlib.blake2b(b"intarsia.OCEL/1", digest_size=16)
            for name in _STATE:
                value = getattr(self, name)
                digest.update(f"|{name}|".encode())
                if isinstance(value, np.ndarray):
                    hash_array(digest, value)
                elif isinstance(value, dict):
                    for key, attr in value.items():
                        digest.update(f"|{key!r}|".encode("utf-8", "surrogatepass"))
                        hash_array(digest, attr.rows)
                        hash_array(digest, attr.values)
                        if attr.times is not None:
                            hash_array(digest, attr.times)
                else:
                    digest.update(repr(value).encode("utf-8", "surrogatepass"))
            return digest.hexdigest()

        text: str = self._cached("fingerprint", build)
        return text

    def __getstate__(self) -> dict[str, Any]:
        return self._state()

    def __setstate__(self, state: dict[str, Any]) -> None:
        for name, value in state.items():
            setattr(self, name, read_only(value) if isinstance(value, np.ndarray) else value)
        self._cache = {}

    # ================================================================== display

    def _headline(self) -> str:
        parts = [
            count_noun(self.n_events, "event"),
            count_noun(self.n_objects, "object"),
            count_noun(len(self._object_types), "object type"),
            count_noun(len(self._event_types), "activity"),
        ]
        span = self.time_range
        if span is not None:
            first, last = (str(t.astype("datetime64[D]")) for t in span)
            parts.append(first if first == last else f"{first} → {last}")
        return " · ".join(parts)

    def __repr__(self) -> str:
        return f"OCEL({self._headline()})"

    def _repr_html_(self) -> str:
        esc = html.escape
        counts = np.bincount(self._object_codes, minlength=len(self._object_types)).tolist()
        types = ", ".join(
            f"<code>{esc(t)}</code> × {c:,}"
            for t, c in zip(self._object_types, counts, strict=True)
        )
        lines = [f"<b>OCEL</b> · {esc(self._headline())}"]
        if types:
            lines.append(f"objects: {types}")
        for label, names in (
            ("event attributes", self._event_attrs),
            ("object attributes", self._object_attrs),
        ):
            if names:
                lines.append(f"{label}: " + ", ".join(f"<code>{esc(n)}</code>" for n in names))
        body = "".join(f"<div>{line}</div>" for line in lines)
        return (
            '<div class="intarsia-ocel" style="border:1px solid #8884;border-radius:6px;'
            f'padding:8px 12px;display:inline-block;line-height:1.5">{body}</div>'
        )

    def plot(self, **options: Any) -> Any:
        """Draw the object-centric directly-follows graph (see `intarsia.ocel.plot_ocdfg`)."""
        from intarsia.ocel._plot import plot_ocdfg

        return plot_ocdfg(self, **options)

    def ocdfg(self) -> OCDFG:
        """The object-centric directly-follows graph (see `intarsia.ocel.discover_ocdfg`)."""
        from intarsia.ocel._ocdfg import discover_ocdfg

        return discover_ocdfg(self)

    # ================================================================== internals

    def _cached(self, key: str, build: Callable[[], R]) -> R:
        if key not in self._cache:
            value: Any = build()
            self._cache[key] = read_only(value) if isinstance(value, np.ndarray) else value
        made: R = self._cache[key]
        return made

    def _pairs(self) -> tuple[Ints, Ints]:
        """Related (event, object) index pairs without repetition (qualifiers ignored)."""

        def build() -> tuple[Ints, Ints]:
            e, o = self._rel_event, self._rel_object
            fresh = np.ones(e.shape[0], dtype=bool)
            fresh[1:] = (e[1:] != e[:-1]) | (o[1:] != o[:-1])
            return (e, o) if fresh.all() else (read_only(e[fresh]), read_only(o[fresh]))

        return self._cached("pairs", build)

    def _by_object(self) -> tuple[Ints, Ints]:
        """The same pairs sorted by object, then event: ``(events, offsets of objects)``."""

        def build() -> tuple[Ints, Ints]:
            events, objects = self._pairs()
            order = np.argsort(objects, kind="stable")
            offsets = np.zeros(self.n_objects + 1, dtype=np.int64)
            np.cumsum(np.bincount(objects, minlength=self.n_objects), out=offsets[1:])
            return read_only(events[order]), read_only(offsets)

        return self._cached("by_object", build)

    def _type_code(self, object_type: str) -> int:
        if object_type not in self._object_types:
            raise SchemaError(
                f"no object type {object_type!r} in this log; object types are "
                f"{list(self._object_types)}"
            )
        return self._object_types.index(object_type)

    @staticmethod
    def _attr(attrs: dict[str, Attr], name: str, what: str) -> Attr:
        if name not in attrs:
            raise ColumnNotFoundError(
                f"no {what} attribute {name!r}; {what} attributes are {list(attrs)}"
            )
        return attrs[name]


_STATE = (
    "_event_types",
    "_object_types",
    "_qualifiers",
    "_event_codes",
    "_object_codes",
    "_timestamps",
    "_event_ids",
    "_object_ids",
    "_rel_event",
    "_rel_object",
    "_rel_qualifier",
    "_source",
    "_target",
    "_o2o_qualifier",
    "_event_attrs",
    "_object_attrs",
)


def _same_attr(a: Attr, b: Attr) -> bool:
    if (a.times is None) != (b.times is None):
        return False
    same_times = a.times is None or b.times is None or same_values(a.times, b.times)
    return same_times and same_values(a.rows, b.rows) and same_values(a.values, b.values)


# ---------------------------------------------------------------------- small helpers


def free_name(name: str, taken: Iterable[str], prefix: str) -> str:
    """``name``, or ``<prefix>.<name>`` if another column already has it."""
    while name in taken:
        name = f"{prefix}.{name}"
    return name


def _labels(vocabulary: tuple[str, ...], codes: Ints) -> Strs:
    if not vocabulary:
        return np.empty(0, dtype=str)
    out: Strs = np.asarray(vocabulary, dtype=str)[codes]
    return out


def _shrink(ids: Strs) -> Strs:
    """Drop unused width of a fixed-width string array."""
    if not ids.shape[0]:
        return np.empty(0, dtype=str)
    return ids.astype(f"U{max(1, int(np.char.str_len(ids).max()))}", copy=False)


def _compact(vocabulary: tuple[str, ...], codes: Ints) -> tuple[tuple[str, ...], Ints]:
    used = np.bincount(codes, minlength=len(vocabulary)) > 0
    if used.all():
        return vocabulary, codes
    names = tuple(v for v, u in zip(vocabulary, used.tolist(), strict=True) if u)
    return names, (np.cumsum(used) - 1)[codes]


def _inverse(order: Ints) -> Ints:
    out = np.empty(order.shape[0], dtype=np.int64)
    out[order] = np.arange(order.shape[0], dtype=np.int64)
    return out


def _event_order(times: NDArray[np.datetime64], ids: Strs) -> Ints:
    """Sort by time, ties by id (shorter first); string comparisons only where needed."""
    order: Ints = np.argsort(times, kind="stable").astype(np.int64)
    sorted_times = times[order]
    tie = sorted_times[1:] == sorted_times[:-1]
    if tie.any():
        at = np.flatnonzero(tie)
        if not shortlex_after(ids[order[at]], ids[order[at + 1]]).all():
            member = np.zeros(order.shape[0], dtype=bool)
            member[at] = member[at + 1] = True
            where = np.flatnonzero(member)
            rows = order[where]
            order[where] = rows[
                np.lexsort((ids[rows], np.char.str_len(ids[rows]), times[rows].view(np.int64)))
            ]
    return order


def _object_order(codes: Ints, ids: Strs) -> Ints:
    if codes.shape[0] > 1:
        step = np.diff(codes)
        if bool(((step > 0) | ((step == 0) & (ids[:-1] <= ids[1:]))).all()):
            return np.arange(codes.shape[0], dtype=np.int64)
    return np.lexsort((ids, codes)).astype(np.int64)


def _canonical_relation(a: Ints, b: Ints, qualifier: Ints) -> tuple[Ints, Ints, Ints]:
    """Sort by both ends and qualifier, and drop repetitions."""
    if a.shape[0] > 1:
        ahead = (a[1:] > a[:-1]) | (
            (a[1:] == a[:-1])
            & ((b[1:] > b[:-1]) | ((b[1:] == b[:-1]) & (qualifier[1:] > qualifier[:-1])))
        )
        if not ahead.all():
            many, kinds = int(np.max(b)) + 1, int(np.max(qualifier)) + 1
            if (int(np.max(a)) + 1) * many * kinds < 2**63:  # one sortable number per relation
                key = np.unique((a * many + b) * kinds + qualifier)
                key, qualifier = np.divmod(key, kinds)
                a, b = np.divmod(key, many)
                return read_only(a), read_only(b), read_only(qualifier)
            order = np.lexsort((qualifier, b, a))
            a, b, qualifier = a[order], b[order], qualifier[order]
            fresh = np.ones(a.shape[0], dtype=bool)
            fresh[1:] = (a[1:] != a[:-1]) | (b[1:] != b[:-1]) | (qualifier[1:] != qualifier[:-1])
            a, b, qualifier = a[fresh], b[fresh], qualifier[fresh]
    return read_only(a), read_only(b), read_only(qualifier)


def _check_unique(ids: Strs, what: str) -> None:
    items = ids.tolist()
    if len(set(items)) == len(items):
        return
    seen: set[str] = set()
    for item in items:
        if item in seen:
            raise SchemaError(
                f"{what} id {item!r} occurs more than once; {what} ids must be unique"
            )
        seen.add(item)


def _check_one_value(
    rows: Ints, times: Ints | None, values: NDArray[Any], name: str, ids: Strs
) -> NDArray[np.bool_]:
    """Mask of assignments that do not repeat the previous one; contradictions raise."""
    fresh = np.ones(rows.shape[0], dtype=bool)
    same = rows[1:] == rows[:-1]
    if times is not None:
        same = same & (times[1:] == times[:-1])
    if same.any():
        fresh[1:] = ~same
        repeated = np.flatnonzero(same)
        differ = np.asarray(values[repeated + 1] != values[repeated], dtype=bool)
        if differ.any():
            at = int(repeated[np.argmax(differ)])
            when = "" if times is None else f" at {times[at].astype('datetime64[ns]')}"
            raise SchemaError(
                f"attribute {name!r} of {str(ids[rows[at]])!r} has two different values{when}: "
                f"{format_cell(values[at])!r} and {format_cell(values[at + 1])!r}"
            )
    return fresh


def _mask(mask: ArrayLike, length: int, what: str) -> NDArray[np.bool_]:
    arr = np.asarray(mask)
    if arr.shape != (length,) or arr.dtype.kind != "b":
        if arr.shape == (0,) and length == 0:
            return np.zeros(0, dtype=bool)
        raise SchemaError(
            f"mask must be a boolean array with one value per {what} ({length}), got dtype "
            f"{arr.dtype} and shape {arr.shape}"
        )
    return arr


def _check_orphans(orphans: str) -> None:
    if orphans not in ("drop", "keep"):
        raise OptionError(f"orphans must be 'drop' or 'keep', got {orphans!r}")


def _no_relations() -> Relation:
    nothing = np.empty(0, dtype=np.int64)
    return nothing, nothing, np.empty(0, dtype=str)


# ---------------------------------------------------------------------- reading event tables


def _object_columns(
    objects: Mapping[str, str | Sequence[str]] | Sequence[str],
    columns: Mapping[str, Any],
    what: str,
) -> dict[str, list[str]]:
    if isinstance(objects, str):
        objects = [objects]
    items = objects if isinstance(objects, Mapping) else {name: name for name in objects}
    out: dict[str, list[str]] = {}
    for name, cols in items.items():
        if not isinstance(name, str) or not name:
            raise SchemaError(f"{what}: object types must be non-empty str, got {name!r}")
        out[name] = [cols] if isinstance(cols, str) else list(cols)
        if not out[name]:
            raise SchemaError(f"{what}: no id column given for object type {name!r}")
        for column in out[name]:
            pick(columns, column, what)
    return out


def _infer(
    given: str | Auto, role: str, columns: Mapping[str, Any], used: set[str], what: str
) -> str:
    from intarsia.core import infer_roles

    if isinstance(given, str):
        return given
    free = [c for c in columns if c not in used]
    probe = "\x00case"  # infer_roles insists on a case column, which an OCEL does not have
    options: dict[str, Any] = {
        "case": probe,
        "activity": AUTO if role == "activity" else probe + "2",
        "timestamp": AUTO if role == "timestamp" else None,
    }
    try:
        roles = infer_roles(
            [*free, probe, probe + "2"],
            start_timestamp=None,
            resource=None,
            constructor=what,
            **options,
        )
        found = roles.activity if role == "activity" else roles.timestamp
    except SchemaError as exc:
        if "equally plausible" in str(exc):
            raise SchemaError(f"{what}: {exc}") from None
        found = None
    if found is None:
        raise SchemaError(
            f"{what}: cannot tell which column is the {role}; columns are {list(columns)}. "
            f"Pass {role}=<column name>."
        )
    return found


def _present(gaps: Mapping[str, NDArray[np.bool_]], missing: str, what: str) -> NDArray[np.bool_]:
    if missing not in ("error", "drop"):
        raise OptionError(f"missing must be 'error' or 'drop', got {missing!r}")
    bad = np.any(np.stack(list(gaps.values())), axis=0)
    if bad.any() and missing == "error":
        found = ", ".join(f"{int(g.sum())} in {name!r}" for name, g in gaps.items() if g.any())
        raise MissingValueError(
            f"{what}: {int(bad.sum())} of {bad.shape[0]} events lack a required value ({found}). "
            "Clean the data, or pass missing='drop' to discard those events."
        )
    out: NDArray[np.bool_] = ~bad
    return out


def _pick_rows(values: Any, keep: NDArray[np.bool_]) -> Any:
    if keep.all():
        return values
    if isinstance(values, np.ndarray):
        return values[keep]
    return [v for v, ok in zip(values, keep.tolist(), strict=True) if ok]


_NESTED = (list, tuple, set, frozenset, np.ndarray)


def _id_cells(values: Any, sep: str | None, what: str, column: str) -> tuple[Ints, Strs]:
    """Row index and id of every object mentioned in an id column."""
    if sep is not None and not sep:
        raise SchemaError(f"{what}: sep must not be empty")
    plain = isinstance(values, np.ndarray) and values.dtype.kind in "iuf"
    items: list[Any] = []
    if not plain:
        items = values.tolist() if isinstance(values, np.ndarray) else list(values)
        kinds = set(map(type, items))
        nested = any(issubclass(k, _NESTED) for k in kinds)
        if any(issubclass(k, Mapping) for k in kinds):
            raise SchemaError(
                f"{what}: cells of {column!r} are dicts; expected ids or lists of ids"
            )
        if nested or (sep is not None and any(issubclass(k, str) for k in kinds)):
            cells: list[Any] = []
            for cell in items:
                if isinstance(cell, _NESTED):
                    cells.append(
                        sorted(cell, key=str) if isinstance(cell, set | frozenset) else cell
                    )
                elif sep is not None and isinstance(cell, str):
                    cells.append([part.strip() for part in cell.split(sep)])
                else:
                    cells.append((cell,))
            lengths = np.fromiter(map(len, cells), dtype=np.int64, count=len(cells))
            rows = np.repeat(np.arange(len(cells), dtype=np.int64), lengths)
            ids, gone = _ids([v for cell in cells for v in cell], what, column)
            real = ~gone & (ids != "")
            return rows[real], ids[real]
    ids, gone = _ids(values if plain else items, what, column)
    real = ~gone & (ids != "")
    return np.flatnonzero(real).astype(np.int64), ids[real]


def _described(
    given: Mapping[str, Sequence[str]] | None,
    types: Mapping[str, list[str]],
    columns: Mapping[str, Any],
    what: str,
) -> dict[str, list[str]]:
    """Column -> the object types it describes."""
    out: dict[str, list[str]] = {}
    for owner, names in (given or {}).items():
        if owner not in types:
            raise SchemaError(
                f"{what}: object_attributes mentions the object type {owner!r}, but objects= "
                f"defines {list(types)}"
            )
        for name in [names] if isinstance(names, str) else names:
            pick(columns, name, what)
            out.setdefault(name, []).append(owner)
    return out


def _history(
    events: Ints, objects: Ints, column: Any, times: NDArray[np.datetime64], rank: Ints
) -> tuple[Ints, NDArray[Any], Ints]:
    """Turn the values seen by events into the changes of their objects."""
    values, present = typed(column)
    slot = np.cumsum(present) - 1
    seen = present[events]
    events, objects = events[seen], objects[seen]
    order = np.lexsort((rank[events], objects))
    events, objects = events[order], objects[order]
    shown = values[slot[events]]
    when = times[events].astype(np.int64)
    # Of several values at one instant the last one counts.
    last = np.ones(events.shape[0], dtype=bool)
    last[:-1] = (objects[1:] != objects[:-1]) | (when[1:] != when[:-1])
    objects, shown, when = objects[last], shown[last], when[last]
    first = np.ones(objects.shape[0], dtype=bool)
    first[1:] = objects[1:] != objects[:-1]
    change = first.copy()
    change[1:] |= shown[1:] != shown[:-1]
    return objects[change], shown[change], np.where(first, 0, when)[change]


def _join(parts: list[NDArray[Any]]) -> NDArray[Any]:
    parts = [p for p in parts if p.shape[0]] or parts[:1]
    if len({p.dtype.kind for p in parts}) == 1:
        return np.concatenate(parts)
    items = [v for p in parts for v in (list(p) if p.dtype.kind == "M" else p.tolist())]
    return object_array(items)


# ---------------------------------------------------------------------- reading several tables


def _known(columns: Mapping[str, Any], names: Sequence[str], what: str, role: str) -> str:
    for name in names:
        if name in columns:
            return name
    raise SchemaError(
        f"{what}: no {role} column. Expected one of {', '.join(names)}; found {list(columns)}. "
        "Rename the column."
    )


def _column(
    columns: Mapping[str, Any], names: Sequence[str], what: str, role: str
) -> tuple[Any, str, str]:
    name = _known(columns, names, what, role)
    return columns[name], what, name


def _ids(values: Any, what: str, column: str) -> tuple[Strs, NDArray[np.bool_]]:
    try:
        return text_ids(values)
    except SchemaError as exc:
        raise SchemaError(f"{what}: column {column!r}: {exc}") from None


def _required_ids(values: Any, what: str, column: str) -> Strs:
    ids, gone = _ids(values, what, column)
    if gone.any():
        raise MissingValueError(
            f"{what}: {int(gone.sum())} of {gone.shape[0]} rows have no value in {column!r} "
            f"(first: row {int(np.argmax(gone))})"
        )
    return ids


def _times(values: Any, unit: str | None, what: str, column: str) -> NDArray[np.datetime64]:
    try:
        return to_datetime64(values, unit=unit)
    except SchemaError as exc:
        raise SchemaError(f"{what}: column {column!r}: {exc}") from None


def _qualifier(columns: Mapping[str, Any], n: int) -> Strs:
    name = next((q for q in _QUALIFIER if q in columns), None)
    return np.full(n, "") if name is None else text_ids(columns[name])[0]


def _link(
    ends: tuple[Ints, Ints],
    names: tuple[Strs, Strs],
    kinds: tuple[str, str],
    qualifiers: Strs,
    what: str,
    dangling: str,
) -> Relation:
    """Check that both ends of every relation exist."""
    known = (ends[0] >= 0) & (ends[1] >= 0)
    if known.all():
        return ends[0], ends[1], qualifiers
    if dangling == "error":
        at = int(np.argmin(known))
        side = 0 if ends[0][at] < 0 else 1
        raise_dangling(what, kinds[side], str(names[side][at]), int((~known).sum()))
    return ends[0][known], ends[1][known], qualifiers[known]


def raise_dangling(what: str, kind: str, name: str, count: int) -> NoReturn:
    raise SchemaError(
        f"{what}: {count} {'entry mentions an' if count == 1 else 'entries mention'} unknown "
        f"{kind}{'' if count == 1 else 's'}, for example {name!r}. Add the missing {kind}s, or "
        "pass dangling='drop' to ignore these entries."
    )


def _add_changes(
    attrs: dict[str, RawTimedAttr],
    changes: Mapping[str, Any],
    object_ids: Strs,
    unit: str | None,
    dangling: str,
) -> None:
    what = "object_changes"
    owner = _required_ids(*_column(changes, _OBJECT_ID, what, "object id"))
    names = _required_ids(*_column(changes, _ATTRIBUTE, what, "attribute name"))
    time_col = _known(changes, _TIME, what, "timestamp")
    times = _times(changes[time_col], unit, what, time_col)
    raw = pick(changes, "value", what)
    cells = raw if isinstance(raw, np.ndarray) else object_array(raw)
    rows = locate(object_ids, owner)
    known = rows >= 0
    if not known.all() and dangling == "error":
        raise_dangling(what, "object", str(owner[int(np.argmin(known))]), int((~known).sum()))
    # A change without a time holds from the beginning, as the standard suggests.
    when = np.where(np.isnat(times), EPOCH, times).astype(np.int64)
    for name in dict.fromkeys(names.tolist()):
        chosen = known & (names == name)
        part: RawTimedAttr = (rows[chosen], cells[chosen], when[chosen])
        if name in attrs:
            before = attrs[name]
            merged = np.concatenate([_objects_array(before[1]), _objects_array(part[1])])
            part = (
                np.concatenate([before[0], part[0]]),
                merged,
                np.concatenate([before[2], part[2]]),
            )
        attrs[name] = part


def _objects_array(values: Any) -> NDArray[Any]:
    if isinstance(values, np.ndarray):
        items = list(values) if values.dtype.kind == "M" else values.tolist()
    else:
        items = list(values)
    return object_array(items)
