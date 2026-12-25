"""Changing the case notion: sessions and other groupings."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from intarsia.core import (
    DurationLike,
    EventLog,
    MissingValueError,
    SchemaError,
    check_choice,
    count_noun,
    factorize,
    option_error,
    piece,
)
from intarsia.stats.toolkit import as_names, begin_ns, compact, ts_ns, window_ns

__all__ = ["recase", "sessionize"]


@piece
def sessionize(
    log: EventLog, /, *, gap: DurationLike = "30min", name: str = "session_id"
) -> EventLog:
    """Split cases into sessions wherever nothing happens for a while.

    The usual first step for behavior logs: a user is active, leaves and comes back, and
    each visit should be a case of its own.

    Parameters
    ----------
    gap
        Longest pause inside a session. An event that begins *more* than ``gap`` after the
        previous event of its case opens a new session.
    name
        Name of the new case column.

    Returns
    -------
    EventLog
        The same events with sessions as cases. Session ids are ``"<case>/<number>"``,
        numbered from 1 in order of time and zero-padded so that they sort correctly. The
        former case id and all case attributes are kept as case attributes.

    Raises
    ------
    MissingRoleError
        If the log is order-only.
    SchemaError
        If a column called ``name`` already exists.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_records(
    ...     [
    ...         ("mina", "view", "2024-01-01 09:00"),
    ...         ("mina", "buy", "2024-01-01 09:10"),
    ...         ("mina", "view", "2024-01-01 21:00"),
    ...     ],
    ...     columns=["user_id", "event", "ts"],
    ... )
    >>> sessions = log | ia.prep.sessionize(gap="30min")
    >>> dict(zip(sessions.case_ids.tolist(), sessions.to_traces()))
    {'mina/1': ('view', 'buy'), 'mina/2': ('view',)}
    >>> sessions.case_attr("user_id")
    array(['mina', 'mina'], dtype='<U4')
    """
    as_names([name], "name", where="sessionize()")
    ts, begin = ts_ns(log, "sessionize()"), begin_ns(log, "sessionize()")
    if name in log.columns or name in log.case_columns:
        raise SchemaError(
            f"the log already has a column {name!r}; pass another name, e.g. "
            "sessionize(name='visit_id')"
        )
    limit = window_ns(gap, "gap")
    opens = log.positions == 0
    if limit is not None:
        opens[1:] |= begin[1:] - ts[:-1] > limit
    first = np.flatnonzero(opens)
    owner = log.case_index[first]
    number = np.cumsum(opens)[first] - np.cumsum(opens)[log.offsets[:-1]][owner] + 1
    most = int(np.max(number, initial=0))
    padded = np.array([f"/{i:0{len(str(most))}d}" for i in range(1, most + 1)], dtype=str)
    ids = np.char.add(log.case_ids[owner].astype(str), padded[number - 1])
    old = log.roles.case
    data = {**log.to_columns(case_attributes=True), name: ids[np.cumsum(opens) - 1]}
    roles = {**log.roles.as_dict(), "case": name}
    return EventLog.from_columns(data, **roles, case_attributes=[old, *log.case_columns])  # type: ignore[arg-type]


@piece
def recase(
    log: EventLog,
    /,
    *,
    by: str | Sequence[str],
    name: str | None = None,
    missing: Literal["error", "drop"] = "error",
) -> EventLog:
    """Regroup the events into cases by one or more other columns.

    Look at the same events from another angle: orders per customer, tickets per agent,
    activity per user and day.

    Parameters
    ----------
    by
        Event column(s) or case attribute(s) whose values identify the new cases.
    name
        Name of the new case column when ``by`` has several columns; by default the names
        joined with ``"+"``.
    missing
        What to do with events without a value in ``by``: ``"error"`` raises, ``"drop"``
        removes them.

    Returns
    -------
    EventLog
        With one column in ``by``, that column takes the case role (and loses the resource
        role if it had it). With several, a new column holds their values joined with
        ``"/"``. The former case id becomes an ordinary event column, and so do case
        attributes, unless the former case id is part of ``by`` (then they are still
        constant per case).

    Notes
    -----
    Events are ordered by timestamp inside the new cases. In an order-only log the order
    of events from different former cases is not known; they are put one case after the
    other.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.datasets.request_handling()
    >>> by_person = log | ia.prep.recase(by="resource")
    >>> by_person.n_cases, by_person.trace(case_id="Yuri").activities
    (7, ('register request', 'register request'))
    >>> (log | ia.prep.recase(by=["channel", "resource"])).trace(2).case_id
    'email/Jun'
    """
    columns = as_names(by, "by", where="recase()")
    if not columns:
        raise option_error("by", by, "at least one column", where="recase()")
    check_choice(missing, ("error", "drop"), "missing", where="recase()")
    old = log.roles.case
    if columns == [old]:
        return log
    data: dict[str, Any] = log.to_columns(case_attributes=True)
    for column in columns:
        if column not in data:
            log[column]  # raises ColumnNotFoundError with the available names
    if len(columns) == 1:
        new = columns[0]
    else:
        new = name if name is not None else "+".join(columns)
        if new in data:
            raise SchemaError(f"the log already has a column {new!r}; pass another name=...")
        data[new] = _join([data[c] for c in columns])
    lost = sum(v is None for v in data[new]) if data[new].dtype.kind == "O" else 0
    if lost and missing == "error":
        raise MissingValueError(
            f"{count_noun(lost, 'event')} without a value in {columns} would belong to no case. "
            "Pass missing='drop' to discard them."
        )
    lifted = [c for c in log.case_columns if c != new] if old in columns else []
    roles = {**log.roles.as_dict(), "case": new}
    taken = log.roles.role_of(new)
    if taken == "resource":  # a column plays one role, and it now is the case
        roles["resource"] = None
    elif taken not in (None, "case"):
        raise SchemaError(f"{new!r} is the {taken} column and cannot identify cases as well")
    return EventLog.from_columns(data, **roles, case_attributes=lifted, missing=missing)  # type: ignore[arg-type]


def _join(columns: list[Any]) -> Any:
    """Join columns cell by cell into one string per event, ``None`` if a part is missing."""
    encoded = [factorize(column) for column in columns]
    combined = np.zeros(columns[0].shape[0], dtype=np.int64)
    absent = np.zeros(combined.shape[0], dtype=bool)
    for uniques, codes in encoded:
        size = len(uniques) + 1
        absent |= codes < 0
        # Re-number after each column so that the product of sizes cannot overflow.
        seen = int(np.max(combined, initial=0)) + 1
        combined = compact(combined * size + codes + 1, seen * size)[1]
    _, sample = np.unique(combined, return_index=True)
    parts = [
        [str(uniques[c]) if c >= 0 else "" for c in codes[sample].tolist()]
        for uniques, codes in encoded
    ]
    rows = list(zip(*parts, strict=True))
    names = ["/".join(row) for row in rows]
    if len(set(names)) < len(set(rows)):  # a value contains "/": escape to stay unambiguous
        names = ["/".join(p.replace("\\", "\\\\").replace("/", "\\/") for p in r) for r in rows]
    out = np.array([*names, None], dtype=object)[combined]
    out[absent] = None
    return out
