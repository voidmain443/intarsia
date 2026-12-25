"""Preparing events: lifecycle pairs, repetitions, labels, derived columns, privacy."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    ColumnNotFoundError,
    DurationLike,
    EventLog,
    OptionError,
    PieceError,
    SchemaError,
    check_choice,
    check_range,
    factorize,
    piece,
    warn_missing_activities,
)
from intarsia.stats.toolkit import (
    activity_labels,
    as_names,
    begin_ns,
    compact,
    same_case,
    ts_ns,
    window_ns,
)

__all__ = [
    "FEATURES",
    "add_start_end",
    "collapse_repeats",
    "enrich",
    "merge_lifecycle",
    "pseudonymize",
    "relabel",
]

_LIFECYCLE_NAMES = ("lifecycle:transition", "lifecycle_transition", "lifecycle", "transition")


@piece
def merge_lifecycle(
    log: EventLog,
    /,
    *,
    column: str | None = None,
    start: str = "start",
    complete: str = "complete",
    by: str | Sequence[str] = (),
    unmatched: Literal["keep", "drop"] = "keep",
    name: str = "start_timestamp",
) -> EventLog:
    """Pair start and complete rows into single events that know when they began.

    Inside each case, the first unfinished ``start`` of an activity is paired with the
    next ``complete`` of the same activity (first in, first out). The merged event keeps
    the timestamp and all columns of the ``complete`` row.

    Parameters
    ----------
    column
        Column with the lifecycle transition; by default the first of
        ``lifecycle:transition``, ``lifecycle_transition``, ``lifecycle``, ``transition``
        that exists.
    start, complete
        Values that mark the beginning and the end of an activity (case-insensitive).
        Rows with any other transition (*schedule*, *suspend*, ...) are removed.
    by
        Further columns that must agree within a pair, such as an activity instance id or
        the resource.
    unmatched
        ``"keep"``: a ``complete`` without ``start`` stays with a missing start timestamp;
        a ``start`` without ``complete`` stays as an event without duration at its start.
        ``"drop"``: both are removed.
    name
        Name of the new start-timestamp column.

    Returns
    -------
    EventLog
        One event per pair, with the ``start_timestamp`` role and without the lifecycle
        column.

    Raises
    ------
    MissingRoleError
        If the log is order-only.
    SchemaError
        If there is no lifecycle column, or the log already has start timestamps.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_records(
    ...     [
    ...         (1, "pick", "start", "2024-01-01 09:00"),
    ...         (1, "pick", "complete", "2024-01-01 09:20"),
    ...         (1, "pack", "start", "2024-01-01 10:00"),
    ...         (1, "pack", "complete", "2024-01-01 10:05"),
    ...     ],
    ...     columns=["case_id", "activity", "lifecycle", "timestamp"],
    ... )
    >>> merged = log | ia.prep.merge_lifecycle()
    >>> merged.to_traces(), ia.to_seconds(merged.timestamps - merged.start_timestamps)
    ([('pick', 'pack')], array([1200.,  300.]))
    """
    check_choice(unmatched, ("keep", "drop"), "unmatched", where="merge_lifecycle()")
    ts = ts_ns(log, "merge_lifecycle()")
    if log.has_start_timestamps:
        raise SchemaError(
            f"the log already has start timestamps ({log.roles.start_timestamp!r}); its events "
            "are intervals and need no merging"
        )
    as_names([name], "name", where="merge_lifecycle()")
    if column is not None:
        as_names([column], "column", where="merge_lifecycle()")
    else:
        column = next((c for c in _LIFECYCLE_NAMES if c in log.columns), None)
        if column is None:
            raise SchemaError(
                "found no lifecycle column; name it with merge_lifecycle(column=...). Columns "
                f"are {list(log.columns)}"
            )
    if name in log.columns or name in log.case_columns:
        raise SchemaError(f"the log already has a column {name!r}; pass another name=...")
    uniques, codes = factorize(log[column])
    words = [str(u).strip().lower() for u in uniques]
    is_start = np.array([*(w == start.lower() for w in words), False])[codes]
    is_complete = np.array([*(w == complete.lower() for w in words), False])[codes]

    group = compact(
        log.case_index * max(log.n_activities, 1) + log.activity_codes,
        max(log.n_cases * log.n_activities, 1),
    )[1]
    for extra in as_names(by, "by", where="merge_lifecycle()"):
        values, extra_codes = factorize(log[extra])
        size = len(values) + 1
        seen = int(np.max(group, initial=0)) + 1
        group = compact(group * size + extra_codes + 1, seen * size)[1]

    # Rows of interest by group and time; on equal timestamps starts come first.
    rows = np.flatnonzero(is_start | is_complete)
    rows = rows[np.lexsort((is_complete[rows], ts[rows], group[rows]))]
    groups, begins = group[rows], is_start[rows]
    paired = ~begins & ~_unopened(groups, begins)
    # The k-th paired complete of a group belongs to its k-th start.
    starts = rows[begins]
    ends = rows[paired]
    n_groups = int(np.max(group, initial=0)) + 1
    base = np.cumsum(np.bincount(groups[begins], minlength=n_groups))
    base -= np.bincount(groups[begins], minlength=n_groups)
    ends_before = np.cumsum(np.bincount(groups[paired], minlength=n_groups))
    ends_before -= np.bincount(groups[paired], minlength=n_groups)
    rank = np.arange(ends.shape[0]) - ends_before[groups[paired]]
    partner = starts[base[groups[paired]] + rank]

    began = np.full(log.n_events, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    began[ends] = log.timestamps[partner]
    keep = np.zeros(log.n_events, dtype=bool)
    keep[ends] = True
    if unmatched == "keep":
        keep |= is_complete
        orphans = is_start.copy()
        orphans[partner] = False
        keep |= orphans
        began[orphans] = log.timestamps[orphans]
    merged = log.filter_events(keep).with_column(name, began[keep]).drop_columns(column)
    return merged.with_roles(start_timestamp=name)


def _unopened(groups: NDArray[np.int64], begins: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Which completes find no open start, in rows sorted by group and time.

    With +1 for a start and -1 for a complete, those are the rows at which the running
    balance of the group reaches a new low below zero.
    """
    if groups.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    balance = np.cumsum(np.where(begins, 1, -1))
    first = np.concatenate(([True], groups[1:] != groups[:-1]))
    opening = np.flatnonzero(first)
    index = np.cumsum(first) - 1
    before = balance[opening] - np.where(begins[opening], 1, -1)
    # Shift every group far below the previous one, so one running minimum serves all.
    shift = index * (2 * groups.shape[0] + 2)
    level = balance - before[index] - shift
    low = np.minimum.accumulate(level)
    previous = np.concatenate((level[:1], low[:-1]))
    out: NDArray[np.bool_] = ~begins & (
        level < np.where(first, -shift, np.minimum(previous, -shift))
    )
    return out


@piece
def collapse_repeats(
    log: EventLog,
    /,
    *,
    keep: Literal["first", "last"] = "first",
    within: DurationLike | None = None,
) -> EventLog:
    """Collapse runs of the same activity into a single event.

    Useful for double clicks, page reloads and status updates that repeat the status.

    Parameters
    ----------
    keep
        Which event of a run to keep, with all its columns.
    within
        Only collapse repetitions that follow the previous one within this time; needs
        timestamps.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.prep.collapse_repeats(ia.EventLog.from_text("aabbba, ab")).to_traces()
    [('a', 'b', 'a'), ('a', 'b')]
    """
    check_choice(keep, ("first", "last"), "keep", where="collapse_repeats()")
    codes = log.activity_codes
    repeats = same_case(log) & (codes[1:] == codes[:-1])
    if within is not None:
        ts = ts_ns(log, "collapse_repeats(within=...)")
        window = window_ns(within)
        if window is not None:
            repeats &= np.diff(ts) <= window
    mask = np.ones(log.n_events, dtype=bool)
    if keep == "first":
        mask[1:] = ~repeats
    else:
        mask[:-1] = ~repeats
    return log.filter_events(mask)


@piece
def relabel(
    log: EventLog,
    /,
    *,
    mapping: Mapping[str, str] | Callable[[str], str],
    regex: bool = False,
    other: str | None = None,
) -> EventLog:
    r"""Rename activities; mapping several to one label abstracts the log.

    Parameters
    ----------
    mapping
        A dict from old to new label, or a function applied to every distinct label. A key
        that does not occur in the log renames nothing and gives an
        :class:`intarsia.MissingActivityWarning` (regular expressions are not checked).
    regex
        Treat the keys of the dict as regular expressions. For each label the first
        expression found in it is replaced by its value, as with :func:`re.sub` (the value
        may refer to groups, ``r"\1"``); anchor with ``^...$`` to replace whole labels.
    other
        Label for all activities the dict does not match; by default they stay as they
        are.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("/item/1 /item/27 /cart/pay, /item/3 /help")
    >>> (log | ia.prep.relabel(mapping={r"^/item/\d+$": "item"}, regex=True)).to_traces()
    [('item', 'item', '/cart/pay'), ('item', '/help')]
    >>> (log | ia.prep.relabel(mapping={"/cart/pay": "buy"}, other="browse")).to_traces()
    [('browse', 'browse', 'buy'), ('browse', 'browse')]
    """
    if not isinstance(mapping, Mapping):
        if not callable(mapping):
            raise PieceError(f"mapping must be a dict or a function, got {type(mapping).__name__}")
        if regex or other is not None:
            raise OptionError("regex and other only apply when mapping is a dict")
        return log.map_activities(mapping)
    table = dict(mapping)
    if not regex:
        warn_missing_activities(log, list(table), where="relabel()")
        return log.map_activities(lambda label: table.get(label, label if other is None else other))
    try:
        rules = [(re.compile(pattern), value) for pattern, value in table.items()]
    except re.error as exc:
        raise OptionError(f"relabel(): invalid regular expression {exc.pattern!r}: {exc}") from None
    except TypeError:
        raise PieceError("relabel(regex=True) needs strings as the keys of mapping") from None

    def rename(label: str) -> str:
        for pattern, value in rules:
            if pattern.search(label):
                try:
                    return pattern.sub(value, label)
                except (re.error, IndexError) as exc:
                    raise OptionError(
                        f"relabel(): invalid replacement {value!r} for {pattern.pattern!r}: {exc}"
                    ) from None
        return label if other is None else other

    return log.map_activities(rename)


def _spread(values: NDArray[Any], source: NDArray[np.int64]) -> NDArray[Any]:
    """Take ``values[source]``, with a missing value wherever ``source`` is ``-1``."""
    gaps = source < 0
    if values.dtype.kind in "iu" and gaps.any():
        values = values.astype(np.float64)
    elif values.dtype.kind in "Ub":
        values = values.astype(object)
    out = values[source] if values.shape[0] else values
    if gaps.any():
        out[gaps] = {"f": np.nan, "M": "NaT", "m": "NaT"}.get(values.dtype.kind)
    return out


@piece
def add_start_end(
    log: EventLog, /, *, start: str | None = "START", end: str | None = "END"
) -> EventLog:
    """Add an artificial first and last event to every case.

    Gives a process a single entry and exit, which some discovery algorithms and flow
    diagrams need.

    Parameters
    ----------
    start, end
        Labels of the artificial activities; ``None`` leaves one out.

    Returns
    -------
    EventLog
        The artificial events carry the time at which the case starts (its earliest start
        timestamp, if the log has those) and ends, and
        missing values in all other event columns (integer columns become float for that).

    Raises
    ------
    SchemaError
        If the log already has an activity with one of the labels.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.prep.add_start_end(ia.EventLog.from_text("ab, a")).to_traces()
    [('START', 'a', 'b', 'END'), ('START', 'a', 'END')]
    """
    added = [label for label in (start, end) if label is not None]
    as_names(added, "start` / `end", where="add_start_end()")
    clash = [label for label in added if label in log.activities]
    if clash or len(set(added)) < len(added):
        raise SchemaError(
            f"the labels {added} must differ from each other and from the activities of the "
            "log; pass other ones with start=... and end=..."
        )
    if not added or log.n_cases == 0:
        return log
    n, cases = log.n_events, np.arange(log.n_cases, dtype=np.int64)
    lead = int(start is not None)
    source = np.full(n + log.n_cases * len(added), -1, dtype=np.int64)
    source[np.arange(n) + log.case_index * len(added) + lead] = np.arange(n)
    owner = np.repeat(cases, log.case_lengths + len(added))
    first = log.offsets[:-1] + cases * len(added)
    last = log.offsets[1:] + cases * len(added) + lead

    labels = _spread(activity_labels(log)[log.activity_codes], source)
    if start is not None:
        labels[first] = start
    if end is not None:
        labels[last] = end
    data: dict[str, Any] = {}
    for column in log.columns:
        if column == log.roles.case:
            data[column] = log.case_ids[owner]
        elif column == log.roles.activity:
            data[column] = labels
        else:
            data[column] = _spread(log[column], source)
            if column in (log.roles.timestamp, log.roles.start_timestamp):
                if start is not None:
                    begin = begin_ns(log, "add_start_end()")
                    opened = np.minimum.reduceat(begin, log.offsets[:-1])
                    data[column][first] = opened.view("datetime64[ns]")
                if end is not None:
                    data[column][last] = log.timestamps[log.offsets[1:] - 1]
    data |= {name: log.case_attr(name)[owner] for name in log.case_columns}
    return EventLog.from_columns(data, **log.roles.as_dict(), case_attributes=log.case_columns)  # type: ignore[arg-type]


FEATURES = (
    "position",
    "elapsed",
    "remaining",
    "since_previous",
    "previous_activity",
    "next_activity",
)
"""Features :func:`enrich` can add."""
_TIMED = ("elapsed", "remaining", "since_previous")


@piece
def enrich(
    log: EventLog, /, *, features: Iterable[str] | None = None, prefix: str = ""
) -> EventLog:
    """Add columns that describe each event's place in its case.

    The columns describe cases **in retrospect**, with the whole case known. They suit
    plots, statistics and filters. Do not use them as they are to train a predictive
    model: some contain information from the future (see Notes). ``intarsia.predict``
    computes its own features from what is known at each event.

    Parameters
    ----------
    features
        Any of

        * ``"position"``: number of earlier events in the case,
        * ``"elapsed"``: seconds from the start of the case to the timestamp of the event;
          the case starts at the earliest start timestamp of *any* of its events, or at
          its first timestamp if the log has no start timestamps,
        * ``"remaining"``: seconds from the timestamp of the event to the last timestamp
          of the case,
        * ``"since_previous"``: seconds between the timestamps of the previous event and
          this one (``nan`` for the first); start timestamps play no role,
        * ``"previous_activity"``, ``"next_activity"``: label of the neighbouring event
          (``None`` at the ends of the case).

        By default all that the log supports: the three durations need timestamps.
    prefix
        Prepended to the column names, to avoid clashes.

    Raises
    ------
    MissingRoleError
        If a duration is requested explicitly and the log is order-only.
    SchemaError
        If a column with one of the names already exists.

    Notes
    -----
    Known when the event is recorded: ``position``, ``since_previous``,
    ``previous_activity``, and ``elapsed`` in a log without start timestamps.

    Known only later: ``remaining`` and ``next_activity``, by definition, and ``elapsed``
    in a log with start timestamps. There, an event recorded later may have begun
    earlier, and its start then counts as the start of the case for all events. In return
    ``elapsed + remaining`` always equals :meth:`EventLog.case_durations`.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc", start="2024-01-01", step="1min")
    >>> rich = log | ia.prep.enrich(features=["elapsed", "remaining", "next_activity"])
    >>> rich["elapsed"], rich["remaining"], rich["next_activity"]
    (array([  0.,  60., 120.]), array([120.,  60.,   0.]), array(['b', 'c', None], dtype=object))
    """
    if features is None:
        chosen = [f for f in FEATURES if log.has_timestamps or f not in _TIMED]
    else:
        chosen = as_names(features, "features", where="enrich()")
    as_names([prefix], "prefix", where="enrich()")
    for feature in chosen:
        check_choice(feature, FEATURES, "features", where="enrich()")
        if prefix + feature in log.columns or prefix + feature in log.case_columns:
            raise SchemaError(
                f"the log already has a column {prefix + feature!r}; pass prefix='...' or drop "
                "it first with log.drop_columns(...)"
            )
    out = log
    for feature in chosen:
        out = out.with_column(prefix + feature, _feature(log, feature))
    return out


def _feature(log: EventLog, feature: str) -> NDArray[Any]:
    if feature == "position":
        return log.positions
    neighbours = same_case(log)
    if feature in ("previous_activity", "next_activity"):
        codes = np.full(log.n_events, log.n_activities, dtype=np.int64)
        if feature == "next_activity":
            codes[:-1][neighbours] = log.activity_codes[1:][neighbours]
        else:
            codes[1:][neighbours] = log.activity_codes[:-1][neighbours]
        return np.array([*log.activities, None], dtype=object)[codes]
    ts = ts_ns(log, f"enrich(features=[{feature!r}])")
    if feature == "since_previous":
        out = np.full(log.n_events, np.nan)
        out[1:][neighbours] = np.diff(ts)[neighbours] / 1e9
        return out
    if log.n_cases == 0:
        return np.empty(0, dtype=np.float64)
    if feature == "remaining":
        return np.asarray((ts[log.offsets[1:] - 1][log.case_index] - ts) / 1e9)
    begin = np.minimum.reduceat(begin_ns(log, "enrich()"), log.offsets[:-1])
    return np.asarray((ts - begin[log.case_index]) / 1e9)


@piece(sensitive=("salt",))
def pseudonymize(
    log: EventLog,
    /,
    *,
    salt: str,
    columns: str | Sequence[str] | None = None,
    length: int = 16,
) -> EventLog:
    """Replace identifying values by stable pseudonyms so that a log can be shared.

    Equal values get equal pseudonyms, in every column and in every log processed with the
    same ``salt``, so joins, cases and resources stay intact. The pseudonym is a keyed
    BLAKE2b hash.

    Parameters
    ----------
    salt
        Secret key. Whoever knows it can test guesses such as a list of e-mail addresses,
        so choose a long random one, keep it private and never ship it with the log.
        Printing a piece or pipeline shows it as ``***``, and so does
        ``get_params(redact=True)``; plain ``get_params()`` and pickles contain the real
        value.
    columns
        Event columns and case attributes to replace; by default the case id and, if the
        log has one, the resource.
    length
        Number of hexadecimal digits of a pseudonym (8 to 64).

    Returns
    -------
    EventLog
        Cases are sorted by their new ids, which also hides their original order. Missing
        values stay missing.

    Notes
    -----
    This is pseudonymization, not anonymization: timestamps, rare activity sequences and
    the columns you do not list may still identify people.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.datasets.request_handling()
    >>> shared = log | ia.prep.pseudonymize(salt="use a long random secret")
    >>> shared.case_ids.dtype, len(set(shared.resources.tolist())), "Hana" in shared.resources
    (dtype('<U16'), 7, False)
    >>> sorted(shared.to_traces()) == sorted(log.to_traces())
    True
    """
    # The messages never show the salt.
    if not isinstance(salt, str):
        raise PieceError(f"option `salt` must be a str, got {type(salt).__name__}")
    if not salt:
        raise OptionError("option `salt` must not be empty; use a long random secret")
    check_range(length, "length", low=8, high=64, integer=True, where="pseudonymize()")
    if columns is None:
        chosen = [c for c in (log.roles.case, log.roles.resource) if c is not None]
    else:
        chosen = as_names(columns, "columns", where="pseudonymize()")
    data: dict[str, Any] = log.to_columns(case_attributes=True)
    key = hashlib.blake2b(salt.encode("utf-8", "surrogatepass")).digest()
    names: dict[str, str] = {}
    for column in chosen:
        if column not in data:
            raise ColumnNotFoundError(
                f"no column or case attribute {column!r} in this log; it has {list(data)}"
            )
        if column in (log.roles.timestamp, log.roles.start_timestamp):
            raise SchemaError(f"{column!r} holds timestamps, which cannot be pseudonymized")
        uniques, codes = factorize(data[column])
        hashed = []
        for value in uniques:
            text = str(value)
            digest = hashlib.blake2b(text.encode("utf-8", "surrogatepass"), key=key, digest_size=32)
            hashed.append(digest.hexdigest()[:length])
            if names.setdefault(hashed[-1], text) != text:
                raise SchemaError(
                    f"two values got the same pseudonym; use more than length={length} digits"
                )
        if codes.shape[0] and int(np.min(codes)) < 0:
            data[column] = np.array([*hashed, None], dtype=object)[codes]
        else:
            data[column] = np.array(hashed, dtype=str)[codes]
    return EventLog.from_columns(data, **log.roles.as_dict(), case_attributes=log.case_columns)  # type: ignore[arg-type]
