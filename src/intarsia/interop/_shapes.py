"""Tables that are not event logs yet: wide, path, interval and edge tables."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    AUTO,
    DurationLike,
    EventLog,
    MissingValueError,
    OptionError,
    SchemaError,
    TimestampLike,
    infer_roles,
    is_missing,
    parse_timestamp,
)
from intarsia.core.log import MissingPolicy
from intarsia.interop._aslog import table_columns
from intarsia.interop._columns import (
    Column,
    build_log,
    check_columns,
    key_values,
    normalize,
    normalize_all,
    to_timestamps,
)
from intarsia.models import DFG

__all__ = ["from_edges", "from_intervals", "from_paths", "from_wide"]


def _load(table: Any, function: str, **named: str | None) -> dict[str, Column]:
    columns = table_columns(table, needed_for=function)
    check_columns(columns)
    for argument, name in named.items():
        if name is not None and name not in columns:
            raise SchemaError(
                f"{function}: {argument}={name!r} is not a column. Available columns: "
                f"{list(columns)}"
            )
    return columns


def _attributes(
    chosen: Sequence[str] | None, columns: Mapping[str, Column], used: set[str], function: str
) -> list[str]:
    if chosen is None:
        return [name for name in columns if name not in used]
    for name in chosen:
        if name not in columns or name in used:
            raise SchemaError(
                f"{function}: case attribute {name!r} is not among the remaining columns "
                f"{[c for c in columns if c not in used]}"
            )
    return list(chosen)


def from_wide(
    table: Any,
    /,
    *,
    case: str | None,
    milestones: Mapping[str, str] | Sequence[str] | None = None,
    case_attributes: Sequence[str] | None = None,
    unit: str | None = None,
    timestamp_format: str | None = None,
    activity: str = "activity",
    timestamp: str = "timestamp",
) -> EventLog:
    """Build a log from one row per case with one timestamp column per milestone.

    A missing timestamp means that the step did not happen. A case that reached no
    milestone has no events and is therefore not in the log. Milestones with equal
    timestamps keep the order in which they are listed.

    Parameters
    ----------
    table
        Any table :func:`as_log` accepts, or the path of a file.
    case
        Column with the case id; ``None`` numbers the rows ``0, 1, 2, ...``.
    milestones
        ``{column: activity label}``, or a list of columns that are their own labels. By
        default, every column that holds timestamps.
    case_attributes
        Columns to keep as case attributes; by default all remaining ones.
    unit, timestamp_format
        As in :func:`as_log`.
    activity, timestamp
        Names of the columns to create.

    Examples
    --------
    >>> from intarsia.interop import from_wide
    >>> orders = {
    ...     "order_id": [1, 2],
    ...     "country": ["KR", "DE"],
    ...     "created_at": ["2024-01-01", "2024-01-02"],
    ...     "paid_at": ["2024-01-03", None],
    ... }
    >>> log = from_wide(
    ...     orders, case="order_id", milestones={"created_at": "create order", "paid_at": "pay"}
    ... )
    >>> log.to_traces(), log.case_attr("country")
    ([('create order', 'pay'), ('create order',)], array(['KR', 'DE'], dtype='<U2'))
    """
    columns = _load(table, "from_wide", case=case)
    if milestones is None:
        steps = {n: n for n, v in columns.items() if n != case and normalize(v).dtype.kind == "M"}
        if not steps:
            raise SchemaError(
                f"from_wide found no timestamp columns among {list(columns)}. Name them, e.g. "
                "milestones={'created_at': 'create order', 'paid_at': 'pay'}"
            )
    elif isinstance(milestones, Mapping):
        steps = dict(milestones)
    elif isinstance(milestones, str):
        raise SchemaError("milestones must be a mapping or a list of columns, not a str")
    else:
        steps = {name: name for name in milestones}
    absent = [name for name in steps if name not in columns]
    if absent or not steps or case in steps:
        raise SchemaError(
            f"from_wide: milestones {absent or list(steps)} are not usable columns. Available "
            f"columns: {[c for c in columns if c != case]}"
        )
    kept = _attributes(case_attributes, columns, {*steps, *([case] if case else [])}, "from_wide")
    case_name = case if case is not None else "case_id"
    for name in (case_name, *kept):
        if name in (activity, timestamp) or (case is None and name == case_name and name in kept):
            raise SchemaError(
                f"from_wide creates the columns {case_name!r}, {activity!r} and {timestamp!r}, "
                f"but {name!r} exists already. Choose other names with activity=... and "
                "timestamp=..., or leave the column out with case_attributes=[...]"
            )

    times = np.stack(
        [
            to_timestamps(columns[name], unit=unit, fmt=timestamp_format, where=f"column {name!r}")
            for name in steps
        ]
    )
    n_rows = times.shape[1]
    ids = key_values(columns[case]) if case is not None else np.arange(n_rows, dtype=np.int64)
    happened = ~np.isnat(times)
    step, row = np.nonzero(happened)  # milestone by milestone, so ties keep their order
    labels = np.array(list(steps.values()), dtype=object)
    data: dict[str, Any] = {
        case_name: ids[row],
        activity: labels[step],
        timestamp: times[happened],
        **{name: normalize(columns[name])[row] for name in kept},
    }
    log = EventLog.from_columns(
        data,
        case=case_name,
        activity=activity,
        timestamp=timestamp,
        start_timestamp=None,
        resource=None,
    )
    if log.n_cases != int(happened.any(axis=0).sum()):
        raise SchemaError(
            f"from_wide expects one row per case, but column {case!r} repeats ids. Pass "
            "case=None to number the rows, or use as_log if there is one row per event."
        )
    return log.lift_to_case(*kept)


def from_paths(
    table: Any,
    /,
    *,
    path: str | None = None,
    count: str | None = None,
    sep: str = ">",
    case_attributes: Sequence[str] = (),
    start: TimestampLike | None = None,
    step: DurationLike = "1h",
    case_step: DurationLike = "1d",
) -> EventLog:
    """Build a log from aggregated paths such as ``"home > search > buy"`` with counts.

    Parameters
    ----------
    table
        Any table :func:`as_log` accepts, the path of a file, a list of path strings, or a
        ``{path: count}`` mapping (for these two leave ``path`` and ``count`` out).
    path
        Column with the paths: text split on ``sep``, or lists of labels.
    count
        Column with the number of cases that followed the path; without it, one each.
    sep
        Separator between activities; spaces around labels are removed. With the default,
        ``"a -> b"`` is understood too.
    case_attributes
        Columns to keep as case attributes (for example a country or a device).
    start, step, case_step
        Optional synthetic timestamps, as in :meth:`EventLog.from_traces`.

    Returns
    -------
    EventLog
        One case per counted visit, with ids ``0, 1, 2, ...`` in row order.

    Examples
    --------
    >>> from intarsia.interop import from_paths
    >>> export = {"journey": ["home > search > buy", "home > leave"], "users": [2, 1]}
    >>> from_paths(export, path="journey", count="users").to_variants()
    {('home', 'search', 'buy'): 2, ('home', 'leave'): 1}
    >>> from_paths(["a>b", "a>c>b"]).to_traces()
    [('a', 'b'), ('a', 'c', 'b')]
    """
    if not isinstance(sep, str) or not sep.strip():
        raise OptionError(f"sep must be a non-blank str, got {sep!r}")
    columns: dict[str, Column]
    if path is None:
        if isinstance(table, Mapping) and all(np.isscalar(v) for v in table.values()):
            columns = {"path": list(table), "count": list(table.values())}
            path, count = "path", "count"
        elif isinstance(table, list | tuple) and all(isinstance(v, str) for v in table):
            columns, path = {"path": list(table)}, "path"
        else:
            raise SchemaError("from_paths needs the column that holds the paths: path=<column>")
    else:
        columns = _load(table, "from_paths", path=path, count=count)
    cells = normalize(columns[path]).tolist()
    repeats = _frequencies(columns[count], count) if count is not None else [1] * len(cells)
    kept = _attributes(case_attributes, columns, {path, *([count] if count else [])}, "from_paths")
    texts = [c for c in cells if isinstance(c, str)]
    if (
        sep == ">"
        and any(">" in t for t in texts)
        and all(t.count(">") == t.count("->") for t in texts)
    ):
        sep = "->"
    traces: list[tuple[str, ...]] = []
    for i, cell in enumerate(cells):
        if isinstance(cell, tuple):
            labels = tuple(str(x) for x in cell if x is not None)
        elif cell is None:
            labels = ()
        else:
            labels = tuple(part.strip() for part in str(cell).split(sep) if part.strip())
        if not labels and repeats[i]:
            raise SchemaError(
                f"from_paths: row {i} of column {path!r} holds no activities: {cell!r}"
            )
        traces.append(labels)
    rows = np.repeat(np.arange(len(cells)), repeats)
    return EventLog.from_traces(
        [traces[i] for i in rows.tolist()],
        start=start,
        step=step,
        case_step=case_step,
        case_attributes={name: normalize(columns[name])[rows] for name in kept},
    )


def _frequencies(values: Column, name: str) -> list[int]:
    arr = normalize(values)
    numeric = arr.dtype.kind in "iuf"
    if arr.size == 0:
        return []
    if not numeric or not np.isfinite(arr).all() or (arr < 0).any() or (arr != np.rint(arr)).any():
        bad = (
            next((v for v in arr.tolist() if v != v or v < 0 or v != round(v)), None)
            if numeric and not np.isinf(arr).any()
            else arr.tolist()[0]
        )
        raise SchemaError(f"column {name!r} must hold non-negative whole counts, got {bad!r}")
    return [int(v) for v in arr.tolist()]


def from_intervals(
    table: Any,
    /,
    *,
    case: str,
    state: str,
    start: str,
    end: str | None = None,
    open_end: str | TimestampLike = "start",
    resource: str | None = None,
    case_attributes: Sequence[str] | None = None,
    unit: str | None = None,
    timestamp_format: str | None = None,
    missing: MissingPolicy = "error",
    timestamp: str = "timestamp",
) -> EventLog:
    """Build a log from status-history rows with validity intervals.

    Each row becomes one event: the state is the activity, ``start`` plays the
    ``start_timestamp`` role and ``end`` the ``timestamp`` (completion) role.

    Parameters
    ----------
    table
        Any table :func:`as_log` accepts, or the path of a file.
    case, state, start
        Columns with the case id, the state, and the time the state began.
    end
        Column with the time the state ended. ``None`` if the table only records when a
        state began: it then lasts until the next state of the case begins, and the end is
        stored in a new column called ``timestamp``.
    open_end
        What to do with a state that has no end yet (missing, or a placeholder such as
        ``9999-12-31``): ``"start"`` completes it at its own start (duration zero),
        ``"latest"`` at the latest time in the table, ``"drop"`` removes the row, and a
        timestamp (for example the export date) completes it then.
    resource, case_attributes, unit, timestamp_format, missing
        As in :func:`as_log`. Other columns stay event columns.
    timestamp
        Name of the end column to create when ``end`` is ``None``.

    Examples
    --------
    >>> from intarsia.interop import from_intervals
    >>> history = [
    ...     {"ticket": 1, "status": "open", "since": "2024-01-01", "until": "2024-01-03"},
    ...     {"ticket": 1, "status": "closed", "since": "2024-01-03", "until": None},
    ... ]
    >>> log = from_intervals(history, case="ticket", state="status", start="since", end="until")
    >>> log.to_traces(), log.roles.start_timestamp, log.case_durations()
    ([('open', 'closed')], 'since', array([172800.]))
    """
    columns = _load(table, "from_intervals", case=case, state=state, start=start, end=end)
    if end is None and timestamp in columns:
        raise SchemaError(
            f"from_intervals would create the column {timestamp!r}, which exists already. If it "
            f"holds the end of the interval pass end={timestamp!r}, else choose another name "
            "with timestamp=..."
        )
    begin = to_timestamps(
        columns[start], unit=unit, fmt=timestamp_format, where=f"column {start!r}"
    )
    ids, states = key_values(columns[case]), key_values(columns[state])
    absent = (
        np.isnat(begin)
        | np.fromiter(map(is_missing, ids.tolist()), bool, ids.shape[0])
        | np.fromiter(map(is_missing, states.tolist()), bool, states.shape[0])
    )
    if absent.any() and missing == "error":
        raise MissingValueError(
            f"from_intervals: {int(absent.sum())} of {absent.shape[0]} rows have no case, state "
            "or start. Clean the data, or pass missing='drop' to discard those rows."
        )
    order = np.argsort(begin, kind="stable")
    order = order[~absent[order]]
    begin = begin[order]
    data: dict[str, Any] = {
        name: normalize(values)[order]
        for name, values in columns.items()
        if name not in (case, state, start, end)
    }
    data = {case: ids[order], state: states[order], start: begin, **data}
    finish = (
        _next_start(ids[order], begin)
        if end is None
        else to_timestamps(
            columns[end],
            unit=unit,
            fmt=timestamp_format,
            where=f"column {end!r}",
            outside="missing",
        )[order]
    )
    unknown = np.isnat(finish)
    known = finish[~unknown]
    if known.size and (known < begin[~unknown]).all():
        raise SchemaError(
            f"every interval ends before it starts: start={start!r} and end={end!r} look swapped"
        )
    if isinstance(open_end, str) and open_end == "drop":
        data = {name: values[~unknown] for name, values in data.items()}
        finish = known
    elif unknown.any():
        if isinstance(open_end, str) and open_end == "start":
            fill: Any = begin[unknown]
        elif isinstance(open_end, str) and open_end == "latest":
            fill = np.max(np.concatenate([begin, known]))
        else:
            try:
                fill = parse_timestamp(open_end)
            except (SchemaError, TypeError):
                raise SchemaError(
                    f"open_end must be 'start', 'latest', 'drop' or a timestamp, got {open_end!r}"
                ) from None
        finish = finish.copy()
        finish[unknown] = fill
    data[end if end is not None else timestamp] = finish
    return build_log(
        data,
        case=case,
        activity=state,
        timestamp=end if end is not None else timestamp,
        start_timestamp=start,
        resource=resource if resource is not None else _find_resource(data, case, state),
        case_attributes=case_attributes,
        constructor="from_intervals",
    )


def _find_resource(data: Mapping[str, Any], case: str, state: str) -> str | None:
    found = infer_roles(
        data, case=case, activity=state, timestamp=None, start_timestamp=None, resource=AUTO
    )
    return found.resource


def _next_start(ids: NDArray[Any], begin: NDArray[Any]) -> NDArray[Any]:
    """Start of the next row of the same case; rows come sorted by start."""
    table = {key: i for i, key in enumerate(dict.fromkeys(ids.tolist()))}
    codes = np.fromiter((table[key] for key in ids.tolist()), np.int64, ids.shape[0])
    order = np.argsort(codes, kind="stable")
    out = np.full(begin.shape[0], np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    same = codes[order][1:] == codes[order][:-1]
    out[order[:-1][same]] = begin[order[1:][same]]
    return out


def from_edges(
    table: Any,
    /,
    *,
    source: str,
    target: str,
    count: str | None = None,
    metrics: Sequence[str] = (),
    start: str | None = None,
    end: str | None = None,
) -> DFG:
    """Build a directly-follows graph from an aggregated transition table.

    Parameters
    ----------
    table
        Any table :func:`as_log` accepts, or the path of a file, with one row per
        transition. Repeated transitions are added up.
    source, target
        Columns with the activity left and the activity entered. A row without source
        counts cases that start with the target, a row without target cases that end with
        the source.
    count
        Column with the frequency; without it every row counts once.
    metrics
        Numeric columns to attach as edge metrics, e.g. a mean duration. The transitions
        must then be unique.
    start, end
        Labels of artificial start and end nodes in the table (e.g. ``"(entry)"``), which
        are treated like a missing source or target.

    Examples
    --------
    >>> from intarsia.interop import from_edges
    >>> moves = {
    ...     "from": [None, "cart", "cart", "pay"],
    ...     "to": ["cart", "pay", "leave", None],
    ...     "n": [10, 7, 3, 7],
    ... }
    >>> dfg = from_edges(moves, source="from", target="to", count="n")
    >>> dict(dfg.edges), dict(dfg.start_activities)
    ({('cart', 'leave'): 3, ('cart', 'pay'): 7}, {'cart': 10})
    """
    columns = normalize_all(_load(table, "from_edges", source=source, target=target, count=count))
    for name in metrics:
        if name not in columns or columns[name].dtype.kind not in "iufb":
            raise SchemaError(f"from_edges: metric {name!r} is not a numeric column")
    n = columns[source].shape[0]
    freq = _frequencies(columns[count], count) if count is not None else [1] * n

    def labels(name: str, marker: str | None) -> list[str | None]:
        return [
            None if is_missing(v) or (marker is not None and v == marker) else str(v)
            for v in columns[name].tolist()
        ]

    edges: dict[tuple[str, str], int] = {}
    starts: dict[str, int] = {}
    ends: dict[str, int] = {}
    layers: dict[str, dict[tuple[str, str], float]] = {name: {} for name in metrics}
    values = {name: columns[name].tolist() for name in metrics}
    for i, (a, b) in enumerate(zip(labels(source, start), labels(target, end), strict=True)):
        if a is None and b is None:
            raise SchemaError(f"from_edges: row {i} has neither a source nor a target")
        if a is None:
            assert b is not None
            starts[b] = starts.get(b, 0) + freq[i]
        elif b is None:
            ends[a] = ends.get(a, 0) + freq[i]
        else:
            if metrics and (a, b) in edges:
                raise SchemaError(
                    f"from_edges: the transition {a!r} -> {b!r} occurs twice, so its metrics "
                    "are ambiguous. Aggregate the table first."
                )
            edges[a, b] = edges.get((a, b), 0) + freq[i]
            for name in metrics:
                layers[name][a, b] = float(values[name][i])
    return DFG(edges, start_activities=starts, end_activities=ends, edge_metrics=layers)
