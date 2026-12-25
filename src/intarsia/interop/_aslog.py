"""``as_log``: the single front door for event data of any shape."""

from __future__ import annotations

import dataclasses
import datetime as dt
import os
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal, TypeAlias

import numpy as np

from intarsia.core import (
    AUTO,
    EventLog,
    OptionError,
    PieceError,
    Roles,
    SchemaError,
    infer_roles,
    is_missing,
)
from intarsia.core.log import MissingPolicy
from intarsia.core.roles import OptionalRoleArg, RoleArg
from intarsia.interop._columns import Column, build_log, to_timestamps
from intarsia.interop._export import role_metadata
from intarsia.interop._frames import (
    _isinstance,
    embedded_schema,
    frame_columns,
    mapping_columns,
    record_columns,
)

__all__ = ["Shape", "as_log", "table_columns"]

Shape: TypeAlias = Literal["auto", "traces", "variants", "cases", "records", "columns"]
_SHAPES = ("auto", "traces", "variants", "cases", "records", "columns")
_RECORD_NAMES = ("case_id", "activity", "timestamp")


def as_log(
    data: Any,
    /,
    *,
    case: RoleArg = AUTO,
    activity: RoleArg = AUTO,
    timestamp: OptionalRoleArg = AUTO,
    start_timestamp: OptionalRoleArg = AUTO,
    resource: OptionalRoleArg = AUTO,
    case_attributes: Sequence[str] | None = None,
    roles: Roles | Mapping[str, str | None] | EventLog | None = None,
    columns: Sequence[str] | None = None,
    shape: Shape = "auto",
    unit: str | None = None,
    timestamp_format: str | None = None,
    missing: MissingPolicy = "error",
    **options: Any,
) -> EventLog:
    """Turn event data of any reasonable shape into an :class:`EventLog`.

    Parameters
    ----------
    data
        One of

        * an ``EventLog`` (returned as is, or with the roles you override);
        * a table with one row per event: a pandas, polars or pyarrow table, a polars
          ``LazyFrame``, a DuckDB relation, an intarsia ``Table``, any object with the Arrow
          PyCapsule interface or the dataframe interchange protocol, an executed database
          cursor, a dict of columns, a NumPy structured array, a list of dicts;
        * a table with one row per *case* whose activity column holds lists;
        * a list of ``(case, activity[, timestamp])`` tuples;
        * a list of traces, a ``{variant: count}`` mapping, or a
          ``{case_id: [activities]}`` mapping (order-only logs);
        * the path of a file :func:`intarsia.io.read` can read.
    case, activity, timestamp, start_timestamp, resource
        Column names of the roles. Left out, they are inferred from well-known names (see
        :func:`intarsia.infer_roles`); ``None`` says that the log has no such role. Tables
        made by ``log.to_arrow()`` and ``log.to_pandas()`` remember their roles.
    case_attributes
        Columns that hold one value per case.
    roles
        All roles at once: a :class:`~intarsia.Roles`, a dict like ``log.roles.as_dict()``, or
        a log to read the table like. ``roles=log.roles`` and ``roles=log`` also restore the
        case attributes, which is the way back from containers that cannot remember them:
        ``as_log(log.to_polars(), roles=log.roles)``. A dict names the five roles only.
        Roles named individually and ``case_attributes`` win.
    columns
        Column names for rows given as tuples.
    shape
        Says what ``data`` is when plain Python data is ambiguous: ``"traces"``,
        ``"variants"``, ``"cases"``, ``"records"`` or ``"columns"``.
    unit
        Unit of numeric timestamps: ``"s"``, ``"ms"``, ``"us"`` or ``"ns"``.
    timestamp_format
        ``strptime`` format of text timestamps that are not ISO-8601.
    missing
        ``"error"`` or ``"drop"``: what to do with events without case, activity or time.
    **options
        Passed to the file reader when ``data`` is a path.

    Returns
    -------
    EventLog
        Timestamps are converted to naive UTC, integers with gaps to floats with ``nan``,
        text with gaps to objects with ``None``: the same data gives an equal log whatever
        container it came in.

    Raises
    ------
    SchemaError
        If roles cannot be resolved or the shape is ambiguous. The message shows the call
        to make.

    Examples
    --------
    >>> import intarsia as ia
    >>> a = ia.as_log([(1, "create", "2024-01-01 10:00"), (1, "pay", "2024-01-01 10:05")])
    >>> b = ia.as_log(
    ...     {
    ...         "case_id": [1, 1],
    ...         "activity": ["pay", "create"],
    ...         "timestamp": ["2024-01-01 10:05", "2024-01-01 10:00"],
    ...     }
    ... )
    >>> a.equals(b), a.to_traces()
    (True, [('create', 'pay')])
    >>> ia.as_log({("create", "pay"): 3, ("create",): 1})
    EventLog(4 cases · 7 events · 2 activities)
    >>> ia.as_log({"order-1": ["create", "pay"], "order-2": ["create"]}).case_ids
    array(['order-1', 'order-2'], dtype='<U7')
    >>> ia.as_log([{"order": 7, "what": "create"}], case="order", activity="what").roles.case
    'order'
    >>> frame = a.to_polars().rename({"case_id": "Order No", "activity": "Step"})
    >>> ia.as_log(frame, roles={"case": "Order No", "activity": "Step"}).to_traces()
    [('create', 'pay')]
    """
    if shape not in _SHAPES:
        raise OptionError(f"shape must be one of {_SHAPES}, got {shape!r}")
    named: dict[str, Any] = {
        "case": case,
        "activity": activity,
        "timestamp": timestamp,
        "start_timestamp": start_timestamp,
        "resource": resource,
    }
    settings: dict[str, Any] = {
        "case_attributes": case_attributes,
        "unit": unit,
        "timestamp_format": timestamp_format,
        "missing": missing,
    }
    if roles is not None:
        named = _with_roles(named, roles)
        if isinstance(roles, EventLog) and case_attributes is None and data is not roles:
            settings["like"] = role_metadata(roles)
        # None: a Roles object written by hand does not know the case attributes
        known = roles.case_attributes if isinstance(roles, Roles) else None
        if known is not None and case_attributes is None:
            settings["like"] = {"roles": named, "case_attributes": list(known)}
    return _as_log(data, named, settings, columns, shape, options)


def _with_roles(named: Mapping[str, Any], roles: Any) -> dict[str, Any]:
    """The roles named individually, completed by those of ``roles=``."""
    if isinstance(roles, EventLog):
        roles = roles.roles
    if isinstance(roles, Roles):
        given: dict[str, Any] = roles.as_dict()
    elif isinstance(roles, Mapping):
        given = dict(roles)
        unknown = [k for k in given if k not in named]
        if unknown:
            raise SchemaError(f"roles= has unknown roles {unknown}; roles are {list(named)}")
    else:
        raise SchemaError(
            "roles= takes an intarsia.Roles, a {role: column} dict or an EventLog, got "
            f"{type(roles).__name__}"
        )
    chosen = {v for v in named.values() if isinstance(v, str)}
    out: dict[str, Any] = {}
    for role, value in named.items():
        if value is AUTO and role in given:
            value = given[role]
            if value in chosen:  # its column was given another role
                value = AUTO if role in ("case", "activity") else None
        out[role] = value
    return out


def _as_log(
    data: Any,
    roles: dict[str, Any],
    settings: dict[str, Any],
    columns: Sequence[str] | None,
    shape: str,
    options: dict[str, Any],
) -> EventLog:
    like = settings.pop("like", None)
    if isinstance(data, str | os.PathLike):
        from intarsia.io import read_log

        for key, value in {**settings, "columns": columns}.items():
            if value is not None and not (key == "missing" and value == "error"):
                options[key] = value
        log = read_log(data, **{k: v for k, v in roles.items() if v is not AUTO}, **options)
        return log if like is None else _lift(log, like["case_attributes"])
    if options:
        raise PieceError(
            f"as_log() got unexpected options {sorted(options)}; reader options are accepted "
            "only when the data is a path"
        )
    if isinstance(data, EventLog):
        changed = {k: v for k, v in roles.items() if v is not AUTO}
        log = data.with_roles(**changed, unit=settings["unit"]) if changed else data
        if like is not None:
            return _lift(log, like["case_attributes"])
        attributes = settings["case_attributes"]
        return log.lift_to_case(*attributes) if attributes else log
    explicit = columns is not None or any(v is not AUTO and v is not None for v in roles.values())

    if isinstance(data, Mapping):
        kind = shape if shape != "auto" else _mapping_shape(data, explicit)
        if kind == "variants":
            _reject_roles(explicit, "a {variant: count} mapping")
            return EventLog.from_variants(data)
        if kind in ("cases", "traces"):
            _reject_roles(explicit, "a {case: activities} mapping")
            return _from_cases(data, settings)
        return _build(mapping_columns(data), roles, settings, like)

    if _isinstance(data, "intarsia.ocel", "OCEL"):
        raise SchemaError(
            "an object-centric log has no single case. Choose the object type that is the "
            "case, e.g. intarsia.ocel.flatten(ocel, object_type='order')."
        )
    table = frame_columns(data)
    if table is not None:
        embedded = embedded_schema(data)
        try:
            memory = {**(embedded or {}), **(like or {})}  # roles= wins over the table
            return _build(table, roles, settings, memory or None)
        except SchemaError as exc:
            asked = roles["case"] is AUTO or roles["activity"] is AUTO
            if asked and embedded is None and not _resolves(table, roles):
                hint = _forgetful(data)
                if hint:
                    raise SchemaError(f"{exc}\n{hint}") from None
            raise
    if isinstance(data, bytes) or not isinstance(data, Iterable):
        raise SchemaError(
            f"as_log cannot read a {type(data).__name__}. Pass a dataframe, a dict of columns, "
            "a list of dicts, a list of traces, a {variant: count} mapping or a file path."
        )
    if isinstance(data, np.ndarray) and data.ndim not in (1, 2):
        raise SchemaError(f"an array of events must have two dimensions, got shape {data.shape}")
    if isinstance(data, np.ndarray) and data.ndim == 2:
        rows = [tuple(row) for row in data.tolist()]  # rows of a table, as in a list of tuples
    else:
        rows = data.tolist() if isinstance(data, np.ndarray) else list(data)
    kind = shape if shape != "auto" else _sequence_shape(rows, explicit)
    if kind == "traces":
        _reject_roles(explicit, "a list of traces")
        return EventLog.from_traces(rows)
    if kind != "records":
        raise SchemaError(f"shape={shape!r} needs a mapping, got a {type(data).__name__}")
    return _build(_row_columns(rows, columns), roles, settings, like)


def _build(
    columns: Mapping[str, Column],
    roles: Mapping[str, Any],
    settings: Mapping[str, Any],
    embedded: Mapping[str, Any] | None,
) -> EventLog:
    if embedded is not None:
        return from_embedded(columns, embedded, roles, settings)
    return build_log(columns, **roles, **settings)


def _resolves(columns: Mapping[str, Column], roles: Mapping[str, Any]) -> bool:
    try:
        infer_roles(columns, **roles)
    except SchemaError:
        return False
    return True


def _forgetful(data: Any) -> str:
    """How to pass the roles of a table whose library has no place to store them."""
    if _isinstance(data, "polars", "DataFrame", "LazyFrame"):
        name = "polars frame"
    elif _isinstance(data, "duckdb", "DuckDBPyRelation"):
        name = "DuckDB table"
    else:
        return ""
    return (
        f"A {name} cannot remember the roles of a log. If this one was exported from a log, "
        "pass the roles of that log: as_log(data, roles=log.roles)."
    )


def _reject_roles(explicit: bool, what: str) -> None:
    if explicit:
        raise SchemaError(f"{what} has no columns, so roles and columns= cannot be given")


def from_embedded(
    columns: Mapping[str, Column],
    embedded: Mapping[str, Any],
    roles: Mapping[str, Any],
    settings: Mapping[str, Any],
) -> EventLog:
    """Build a log using the roles stored next to the data, unless the caller overrides.

    A remembered column that is gone (dropped, renamed) leaves its role to inference.
    """
    stored = {k: v for k, v in embedded["roles"].items() if v is None or v in columns}
    if "timestamp" not in stored:
        stored.pop("start_timestamp", None)  # it means nothing without the other
    roles = _with_roles(roles, {k: v for k, v in stored.items() if k in roles})
    for required in ("case", "activity"):
        if roles[required] is None and stored.get(required) is None:
            roles[required] = AUTO
    settings = {**settings, "objects": embedded.get("objects", ())}
    if settings.get("case_attributes") is not None:
        return build_log(columns, **roles, **settings)
    taken = {v for v in roles.values() if isinstance(v, str)}
    attributes = [a for a in embedded.get("case_attributes", ()) if a in columns and a not in taken]
    return _lift(build_log(columns, **roles, **settings), attributes)


def _lift(log: EventLog, names: Sequence[str]) -> EventLog:
    """Turn remembered case attributes back into such, where they still are one."""
    taken = log.roles.columns()
    for name in names:
        if name not in log.columns or name in taken:
            continue
        try:
            log = log.lift_to_case(name)
        except SchemaError:  # edited since it was exported: it stays an event column
            continue
    return log


# ---------------------------------------------------------------------- recognizing shapes


def _known_role(name: str) -> bool:
    """Whether a column name is a well-known name of some role."""
    a, b = "\0case", "\0activity"
    try:
        if infer_roles([name, a, b], case=a, activity=b, start_timestamp=None).timestamp:
            return True
        if infer_roles([name, a, b], case=a, activity=b, timestamp=None).resource:
            return True
    except SchemaError:  # pragma: no cover - defensive
        return True
    for role in ("case", "activity"):
        other = "activity" if role == "case" else "case"
        try:
            infer_roles([name, a], **{other: a}, timestamp=None, resource=None)
        except SchemaError:
            continue
        return True
    return False


_WORDS_HINT = (
    "as_log does not split strings into characters. For a compact toy log such as 'abc' use "
    "EventLog.from_traces or EventLog.from_text; for paths such as 'a>b>c' use "
    "intarsia.interop.from_paths; for one trace of labels pass [[...]]."
)


def _mapping_shape(data: Mapping[Any, Any], explicit: bool) -> str:
    if explicit:
        return "columns"
    if not data:
        return "cases"
    values = list(data.values())
    if all(isinstance(v, int | np.integer) and not isinstance(v, bool) for v in values):
        if any(isinstance(k, str) for k in data):
            raise SchemaError(
                "a {variant: count} mapping needs tuples of labels as keys, got the str "
                f"{next(k for k in data if isinstance(k, str))!r}. {_WORDS_HINT}"
            )
        return "variants"
    if any(isinstance(v, str) for v in values):
        raise SchemaError(f"the values of a {{case: activities}} mapping are str. {_WORDS_HINT}")
    names = [k for k in data if isinstance(k, str)]
    if len(names) < len(data):
        return "cases"
    if any(_known_role(n) for n in names):
        return "columns"
    if all(isinstance(v, list | tuple) and v and _is_case(v) for v in values):
        return "cases"
    return "columns"


def _is_case(values: Sequence[Any]) -> bool:
    """Labels, or (label, timestamp) pairs."""
    if all(isinstance(v, str) for v in values):
        return True
    return all(isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], str) for v in values)


def _from_cases(data: Mapping[Any, Any], settings: Mapping[str, Any]) -> EventLog:
    traces = [list(v) for v in data.values()]
    pairs = [e for t in traces for e in t if isinstance(e, tuple)]
    if not pairs:
        return EventLog.from_traces(traces, case_ids=list(data))
    if len(pairs) != sum(map(len, traces)) or any(len(p) != 2 for p in pairs):
        raise SchemaError(
            "the events of a {case: events} mapping must all be labels or all be "
            "(activity, timestamp) pairs"
        )
    rows = [(key, *event) for key, trace in zip(data, traces, strict=True) for event in trace]
    return build_log(
        _row_columns(rows, _RECORD_NAMES),
        case="case_id",
        activity="activity",
        timestamp="timestamp",
        start_timestamp=None,
        resource=None,
        **settings,
    )


def _is_time(value: Any) -> bool:
    if isinstance(value, dt.date | np.datetime64):
        return True
    if isinstance(value, str) and value[:4].isdigit():
        try:
            to_timestamps([value])
        except SchemaError:
            return False
        return True
    return False


def _sequence_shape(rows: list[Any], explicit: bool) -> str:
    if not rows:
        return "records" if explicit else "traces"
    first = rows[0]
    if isinstance(first, Mapping) or dataclasses.is_dataclass(first) or hasattr(first, "_fields"):
        return "records"
    if isinstance(first, EventLog):
        raise SchemaError("as_log got a list of logs; combine them with intarsia.concat(logs)")
    if any(isinstance(r, str) for r in rows):
        raise SchemaError(f"the elements of the list are str. {_WORDS_HINT}")
    if not isinstance(first, Iterable):
        raise SchemaError(
            f"as_log cannot read a list of {type(first).__name__}; expected dicts, tuples or traces"
        )
    if explicit:
        return "records"
    if not all(type(r) in (tuple, list) for r in rows):  # Trace objects, arrays
        return "traces"
    widths = {len(r) for r in rows}
    text = {isinstance(v, str) for r in rows for v in r}
    if len(text) == 1 and any(type(r) is list for r in rows):  # labels in lists
        return "traces"
    if len(widths) > 1 or widths <= {0, 1}:
        return "traces"
    if min(widths) > 3:  # rows that mix text and other values are records without names
        return "traces" if len(text) == 1 else "records"
    if not all(isinstance(v, str) for r in rows for v in r[:2]):
        if text != {False} or widths == {3}:
            return "records"  # labels are text: a number in front of one is a case id
        raise _ambiguous(first)
    if widths == {3}:
        third = [r[2] for r in rows if not is_missing(r[2])]
        if all(isinstance(v, str) for v in third):
            return "records" if third and all(map(_is_time, third)) else "traces"
        return "records"
    if {r[0] for r in rows} & {r[1] for r in rows}:
        return "traces"  # a label occurring in both places is an activity in both
    raise _ambiguous(first)


def _ambiguous(row: Any) -> SchemaError:
    return SchemaError(
        f"a list of pairs such as {row!r} may hold (case, activity) events or traces of two "
        "activities. Say which one you mean:\n"
        "    as_log(rows, columns=['case_id', 'activity'])\n"
        "    as_log(rows, shape='traces')"
    )


def _row_columns(rows: list[Any], columns: Sequence[str] | None) -> dict[str, Column]:
    """Columns of a list of dicts, dataclasses, named tuples or tuples."""
    first = rows[0] if rows else ()
    if dataclasses.is_dataclass(first):
        fields = [f.name for f in dataclasses.fields(first)]
        rows = [{name: getattr(row, name) for name in fields} for row in rows]
    elif hasattr(first, "_fields") and columns is None:
        columns = first._fields
    if rows and isinstance(rows[0], Mapping):
        if not all(isinstance(r, Mapping) for r in rows):
            odd = next(r for r in rows if not isinstance(r, Mapping))
            raise SchemaError(f"a list of dicts contains a {type(odd).__name__}: {odd!r}")
        table = record_columns(rows)
        if columns is None:
            return table
        absent: list[Any] = [None] * len(rows)
        return {name: table.get(name, absent) for name in columns}
    width = len(columns) if columns is not None else len(first)
    if columns is None:
        if width not in (0, 2, 3):
            raise SchemaError(
                f"rows of {width} values need names, e.g. as_log(rows, columns=['case_id', "
                "'activity', 'timestamp', ...])"
            )
        columns = _RECORD_NAMES[: width or 2]
    for i, row in enumerate(rows):
        if isinstance(row, str) or len(row) != width:
            raise SchemaError(f"row {i} is {row!r}, expected {width} values for {list(columns)}")
    cells = list(zip(*rows, strict=True)) if rows else [()] * width
    if len(set(columns)) != width:
        raise SchemaError(f"column names must be unique, got {list(columns)}")
    return {name: list(cells[i]) for i, name in enumerate(columns)}


def table_columns(data: Any, /, *, needed_for: str) -> dict[str, Column]:
    """Columns of anything that is a table: any dataframe, records, columns, or a path."""
    if isinstance(data, EventLog):
        return dict(data.to_columns(case_attributes=True))
    if isinstance(data, str | os.PathLike):
        from intarsia.io import read_columns

        return read_columns(data)
    if isinstance(data, Mapping):
        return mapping_columns(data)
    table = frame_columns(data)
    if table is not None:
        return table
    rows = list(data) if isinstance(data, Iterable) and not isinstance(data, bytes) else None
    if rows and (isinstance(rows[0], Mapping) or dataclasses.is_dataclass(rows[0])):
        return _row_columns(rows, None)
    if rows and hasattr(rows[0], "_fields"):
        return _row_columns(rows, None)
    raise SchemaError(
        f"{needed_for} expects a table: a dataframe of any library, a dict of columns, a list "
        f"of dicts or a file path, got {type(data).__name__}"
    )
