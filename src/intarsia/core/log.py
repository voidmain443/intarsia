"""``EventLog``: the immutable, columnar event log at the center of intarsia."""

from __future__ import annotations

import hashlib
import html
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from itertools import chain
from typing import Any, Concatenate, Literal, ParamSpec, TypeVar, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from intarsia.core._arrays import read_only as _ro
from intarsia.core._arrays import unmasked as _unmasked
from intarsia.core._factorize import (
    factorize,
    integer_ids,
    normalize_activities,
    normalize_case_ids,
)
from intarsia.core._lazy import resolve_feature
from intarsia.core._pipe import Pipeable
from intarsia.core._text import count_noun, format_cell, format_timestamps
from intarsia.core.errors import (
    ColumnNotFoundError,
    EmptyLogError,
    MissingValueError,
    OptionError,
    ParseError,
    PieceError,
    SchemaError,
)
from intarsia.core.options import option_error
from intarsia.core.rng import Seed, as_rng
from intarsia.core.roles import AUTO, ROLE_NAMES, OptionalRoleArg, RoleArg, Roles, infer_roles
from intarsia.core.table import COUNT, Table, _to_list, as_column
from intarsia.core.time import (
    DurationLike,
    TimestampLike,
    humanize_duration,
    parse_duration,
    parse_timestamp,
    to_datetime64,
)

__all__ = ["EventLog", "Trace", "concat"]

P = ParamSpec("P")
R = TypeVar("R")

MissingPolicy = Literal["error", "drop"]


# A '>' that stands alone: the separator of the arrow form of from_text / to_text.
_ARROW = re.compile(r"(?:^|\s+)>(?=\s|$)")


def _plain_values(arr: NDArray[Any], raw: bool) -> list[Any]:
    """A column as a list of Python values, as records hold them.

    Timestamps become ``datetime`` (microseconds; ``None`` for ``NaT``) unless ``raw``,
    which keeps the ``numpy.datetime64`` values.
    """
    if arr.dtype.kind == "M" and not raw:
        return arr.astype("datetime64[us]").tolist()  # type: ignore[no-any-return]
    return _to_list(arr)


def _same_values(a: NDArray[Any], b: NDArray[Any]) -> bool:
    """Exact column equality: same dtype kind, same values, ``nan`` equal to ``nan``."""
    if a.shape != b.shape or a.dtype.kind != b.dtype.kind:
        return False
    if a.dtype.kind == "O":
        return bool(a.tolist() == b.tolist())
    if a.dtype.kind in "fMm":
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def _hash_array(digest: Any, arr: NDArray[Any]) -> None:
    kind = arr.dtype.kind
    digest.update(f"{kind}{arr.shape[0]}|".encode())
    if kind in "iu":
        digest.update(np.ascontiguousarray(arr, dtype="<i8").tobytes())
    elif kind == "f":
        values = np.ascontiguousarray(arr, dtype="<f8") + 0.0  # -0.0 -> 0.0
        values[np.isnan(values)] = np.nan  # one canonical nan payload
        digest.update(values.tobytes())
    elif kind == "b":
        digest.update(np.ascontiguousarray(arr).tobytes())
    elif kind in "Mm":
        unit = "datetime64[ns]" if kind == "M" else "timedelta64[ns]"
        digest.update(np.ascontiguousarray(arr.astype(unit)).view("<i8").tobytes())
    elif kind == "U":
        digest.update("\x1f".join(arr.tolist()).encode("utf-8", "surrogatepass"))
    else:
        digest.update(repr(arr.tolist()).encode("utf-8", "surrogatepass"))


def _sequence_hashes(
    codes: NDArray[np.int32], positions: NDArray[np.int64], starts: NDArray[np.int64], n_codes: int
) -> tuple[NDArray[np.uint64], NDArray[np.uint64]]:
    """Two independent position-weighted hashes of every case's code sequence.

    Wrap-around ``uint64`` arithmetic: ``sum(salt[code] * base ** position)``. Used to group
    equal traces without a Python loop; the caller verifies the groups exactly.
    """
    rng = np.random.default_rng(0x6A6F67616B)  # fixed seed: hashes are reproducible
    salt = rng.integers(1, 2**63, size=(2, max(n_codes, 1)), dtype=np.uint64)
    bases = np.array([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F], dtype=np.uint64)
    longest = int(np.max(positions)) + 1
    keys = []
    with np.errstate(over="ignore"):
        for k in range(2):
            powers = np.cumprod(np.full(longest, bases[k], dtype=np.uint64))
            keys.append(np.add.reduceat(salt[k][codes] * powers[positions], starts))
    return keys[0], keys[1]


def _synthetic_timestamps(
    lengths: NDArray[np.int64],
    start: TimestampLike,
    step: DurationLike,
    case_step: DurationLike,
) -> NDArray[np.datetime64]:
    base = parse_timestamp(start).astype(np.int64)
    step_ns = round(parse_duration(step) * 1e9)
    case_ns = round(parse_duration(case_step) * 1e9)
    if step_ns < 0:
        raise SchemaError("step must not be negative")
    n_cases = lengths.shape[0]
    total = int(lengths.sum())
    starts = np.cumsum(lengths) - lengths
    position = np.arange(total, dtype=np.int64) - np.repeat(starts, lengths)
    case = np.repeat(np.arange(n_cases, dtype=np.int64), lengths)
    return (base + case * case_ns + position * step_ns).view("datetime64[ns]")


class EventLog(Pipeable):
    """An immutable, columnar event log with value semantics.

    An event log is a table of *events*; each event belongs to a *case* and names an
    *activity*. intarsia keeps your column names and records which column plays which role in
    a :class:`Roles` object. Timestamps are optional: a log that only knows the order of
    events is a complete, valid log.

    Do not call ``EventLog(...)``. Use one of the constructors:

    * :meth:`from_traces` / :meth:`from_variants` / :meth:`from_text` for sequences,
    * :meth:`from_records` for a list of dicts or tuples,
    * :meth:`from_columns` for a mapping of arrays (what dataframe adapters use).

    **Canonical layout.** Whatever the input order, a log stores its events grouped by
    case, cases sorted by case id, and events inside a case stably sorted by timestamp
    (ties, and logs without timestamps, keep input order). All event-level arrays are
    aligned with that order, and the events of case ``i`` are the slice
    ``offsets[i]:offsets[i + 1]``. Every case has at least one event.

    Every exposed array is read-only and every method returns a new log.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_traces([["a", "b", "c"], ["a", "c"]])
    >>> log
    EventLog(2 cases · 5 events · 3 activities)
    >>> log.activities, log.offsets, log.activity_codes
    (('a', 'b', 'c'), array([0, 3, 5]), array([0, 1, 2, 0, 2], dtype=int32))
    >>> log.to_traces()
    [('a', 'b', 'c'), ('a', 'c')]

    Bring your own schema:

    >>> log = ia.EventLog.from_records(
    ...     [
    ...         {"order": 7, "step": "pay", "at": "2024-01-01 10:05"},
    ...         {"order": 7, "step": "create", "at": "2024-01-01 10:00"},
    ...         {"order": 9, "step": "create", "at": "2024-01-02 08:00"},
    ...     ],
    ...     case="order",
    ...     activity="step",
    ...     timestamp="at",
    ... )
    >>> log.roles.case, log.to_traces(), log.columns
    ('order', [('create', 'pay'), ('create',)], ('order', 'step', 'at'))
    """

    __slots__ = (
        "__weakref__",
        "_activities",
        "_cache",
        "_case_attrs",
        "_case_ids",
        "_codes",
        "_columns",
        "_names",
        "_offsets",
        "_roles",
    )
    __array_ufunc__ = None

    _case_ids: NDArray[Any]
    _offsets: NDArray[np.int64]
    _activities: tuple[str, ...]
    _codes: NDArray[np.int32]
    _columns: dict[str, NDArray[Any]]
    _case_attrs: dict[str, NDArray[Any]]
    _roles: Roles
    _names: tuple[str, ...]
    _cache: dict[str, Any]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise PieceError(
            "EventLog cannot be built with EventLog(...). Use a constructor: "
            "EventLog.from_traces, from_variants, from_text, from_records or from_columns."
        )

    # ================================================================== construction

    @classmethod
    def _from_parts(
        cls,
        *,
        case_ids: NDArray[Any],
        offsets: NDArray[np.int64],
        activities: tuple[str, ...],
        codes: NDArray[Any],
        columns: dict[str, NDArray[Any]],
        case_attrs: dict[str, NDArray[Any]],
        roles: Roles,
        names: tuple[str, ...],
    ) -> EventLog:
        """Assemble a log from canonical parts without validation (internal).

        ``columns`` holds every event column except the case and activity columns, which
        are derived from ``case_ids`` and ``codes``.
        """
        log = object.__new__(cls)
        log._case_ids = _ro(case_ids)
        log._offsets = _ro(np.asarray(offsets, dtype=np.int64))
        log._activities = activities
        log._codes = _ro(np.asarray(codes, dtype=np.int32))
        log._columns = {k: _ro(v) for k, v in columns.items()}
        log._case_attrs = {k: _ro(v) for k, v in case_attrs.items()}
        # the roles of a log name its case attributes, so `as_log(frame, roles=log.roles)`
        # can rebuild the same log
        log._roles = roles.replace(case_attributes=tuple(case_attrs))
        log._names = names
        log._cache = {}
        return log

    @classmethod
    def _assemble(
        cls,
        *,
        case_ids: NDArray[Any],
        lengths: NDArray[Any],
        activities: tuple[str, ...],
        codes: NDArray[Any],
        columns: dict[str, NDArray[Any]],
        case_attrs: dict[str, NDArray[Any]],
        roles: Roles,
        names: tuple[str, ...],
    ) -> EventLog:
        """Like :meth:`_from_parts`, from case lengths, compacting the vocabulary."""
        offsets = np.zeros(lengths.shape[0] + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])
        if activities:
            used = np.bincount(codes, minlength=len(activities)) > 0
            if not used.all():
                codes = (np.cumsum(used) - 1)[codes]
                activities = tuple(a for a, u in zip(activities, used.tolist(), strict=True) if u)
        return cls._from_parts(
            case_ids=case_ids,
            offsets=offsets,
            activities=activities,
            codes=codes,
            columns=columns,
            case_attrs=case_attrs,
            roles=roles,
            names=names,
        )

    @classmethod
    def from_columns(
        cls,
        columns: Mapping[str, ArrayLike | Iterable[Any]],
        /,
        *,
        case: RoleArg = AUTO,
        activity: RoleArg = AUTO,
        timestamp: OptionalRoleArg = AUTO,
        start_timestamp: OptionalRoleArg = AUTO,
        resource: OptionalRoleArg = AUTO,
        case_attributes: Sequence[str] | None = None,
        unit: str | None = None,
        missing: MissingPolicy = "error",
    ) -> EventLog:
        """Build a log from a mapping of equally long columns (one value per event).

        This is the general constructor; the others, and all dataframe and file adapters,
        end up here. Rows may come in any order.

        Parameters
        ----------
        columns
            Mapping from column name to array-like. Names are kept as they are.
        case, activity
            Names of the case and activity columns. Left as ``AUTO`` they are inferred from
            well-known names (see :func:`infer_roles`).
        timestamp, start_timestamp, resource
            Names of the optional role columns; ``None`` for "this log has none", ``AUTO``
            to infer. Timestamps may be ``datetime64``, ``datetime``, ISO-8601 strings or
            epoch numbers (with ``unit``); timezone-aware values are converted to UTC.
        case_attributes
            Names of columns that hold one value per case (repeated on each of its events).
            They are stored once per case and read with :meth:`case_attr`.
        unit
            Unit of numeric timestamps: ``"s"``, ``"ms"``, ``"us"`` or ``"ns"``.
        missing
            What to do with events whose case, activity or timestamp is missing
            (``None``, ``nan``, ``NaT``): ``"error"`` raises, ``"drop"`` removes them.

        Raises
        ------
        SchemaError
            On unequal column lengths, unknown or ambiguous roles, unparseable timestamps,
            or a case attribute that varies inside a case.
        MissingValueError
            If values are missing and ``missing="error"``.

        Examples
        --------
        >>> import intarsia as ia
        >>> log = ia.EventLog.from_columns(
        ...     {
        ...         "session_id": ["s2", "s1", "s1", "s2"],
        ...         "event_name": ["view", "view", "buy", "leave"],
        ...         "ts": [1700000300, 1700000000, 1700000060, 1700000400],
        ...         "country": ["KR", "DE", "DE", "KR"],
        ...     },
        ...     unit="s",
        ...     case_attributes=["country"],
        ... )
        >>> log.case_ids, log.to_traces(), log.case_attr("country")
        (array(['s1', 's2'], dtype='<U2'), [('view', 'buy'), ('view', 'leave')], \
array(['DE', 'KR'], dtype='<U2'))
        """
        if missing not in ("error", "drop"):
            raise option_error("missing", missing, "'error' or 'drop'", where="from_columns()")
        if not isinstance(columns, Mapping):
            raise SchemaError(
                f"from_columns expects a mapping of column name -> values, got "
                f"{type(columns).__name__}. For a list of dicts use EventLog.from_records."
            )
        names = tuple(columns)
        for name in names:
            if not isinstance(name, str):
                raise SchemaError(f"column names must be str, got {name!r}")
        # Array-likes of other libraries (pandas / polars Series, Arrow arrays...) expose
        # __array__; converting here keeps them off the slow generic-iterable path.
        columns = {
            name: np.asarray(values)
            if not isinstance(values, np.ndarray | list | tuple) and hasattr(values, "__array__")
            else _unmasked(values)  # masked entries are missing values, in every role
            for name, values in columns.items()
        }
        roles = infer_roles(
            names,
            case=case,
            activity=activity,
            timestamp=timestamp,
            start_timestamp=start_timestamp,
            resource=resource,
            constructor="EventLog.from_columns",
        )
        lifted = tuple(case_attributes or ())
        for name in lifted:
            if name not in names:
                raise SchemaError(f"case attribute {name!r} is not a column; columns: {names}")
            if roles.role_of(name) is not None:
                raise SchemaError(
                    f"column {name!r} plays the {roles.role_of(name)!r} role and cannot also "
                    "be a case attribute"
                )

        # -- encode the role columns ------------------------------------------------
        raw_case = columns[roles.case]
        raw_activity = columns[roles.activity]
        owned: set[str] = set()  # columns whose array is fresh (safe to keep without a copy)
        case_values = raw_case if isinstance(raw_case, np.ndarray | list) else list(raw_case)
        act_values = (
            raw_activity if isinstance(raw_activity, np.ndarray | list) else list(raw_activity)
        )
        case_uniques, case_codes = factorize(case_values)
        act_uniques, act_codes = factorize(act_values)
        n = case_codes.shape[0]
        extras: dict[str, NDArray[Any]] = {}
        for name in names:
            if name in (roles.case, roles.activity):
                continue
            raw = columns[name]
            if name in (roles.timestamp, roles.start_timestamp):
                try:
                    arr = to_datetime64(raw, unit=unit)
                except SchemaError as exc:
                    raise SchemaError(f"column {name!r}: {exc}") from None
                owned.add(name)
            else:
                arr = as_column(raw)
                if not isinstance(raw, np.ndarray) or arr is not raw:
                    owned.add(name)
            extras[name] = arr
        for name, length in [(roles.activity, act_codes.shape[0])] + [
            (k, v.shape[0]) for k, v in extras.items()
        ]:
            if length != n:
                raise SchemaError(
                    f"all columns must have the same length: {roles.case!r} has {n} values, "
                    f"{name!r} has {length}"
                )

        # -- missing values -----------------------------------------------------------
        bad = (case_codes < 0) | (act_codes < 0)
        counts = {
            roles.case: int((case_codes < 0).sum()),
            roles.activity: int((act_codes < 0).sum()),
        }
        ts = extras[roles.timestamp] if roles.timestamp is not None else None
        if ts is not None and roles.timestamp is not None:
            nat = np.isnat(ts)
            counts[roles.timestamp] = int(nat.sum())
            bad |= nat
        if bad.any():
            found = ", ".join(f"{c} in {k!r}" for k, c in counts.items() if c)
            if missing == "error":
                raise MissingValueError(
                    f"{int(bad.sum())} of {n} events have a missing case, activity or "
                    f"timestamp ({found}). Clean the data, or pass missing='drop' to discard "
                    "those events."
                )
            keep = ~bad
            case_codes = case_codes[keep]
            act_codes = act_codes[keep]
            extras = {k: v[keep] for k, v in extras.items()}
            owned.update(extras)
            ts = extras[roles.timestamp] if roles.timestamp is not None else None

        # -- canonical vocabularies ---------------------------------------------------
        case_ids, case_map = normalize_case_ids(case_uniques)
        case_codes = case_map[case_codes]
        activities, act_map = normalize_activities(act_uniques)
        act_codes = act_map[act_codes]
        lengths = np.bincount(case_codes, minlength=case_ids.shape[0])
        present = lengths > 0
        if not present.all():  # cases that lost all events to missing="drop"
            case_codes = (np.cumsum(present) - 1)[case_codes]
            case_ids = case_ids[present]
            lengths = lengths[present]

        # -- canonical order ----------------------------------------------------------
        order: NDArray[np.intp] | None = None
        if case_codes.shape[0] > 1:
            step = np.diff(case_codes)
            in_order = bool((step >= 0).all())
            if in_order and ts is not None:
                in_order = bool(((ts[1:] >= ts[:-1]) | (step > 0)).all())
            if not in_order:
                if ts is None:
                    order = np.argsort(case_codes, kind="stable")
                else:
                    order = np.lexsort((ts, case_codes))
        if order is not None:
            act_codes = act_codes[order]
            extras = {k: v[order] for k, v in extras.items()}
        else:
            extras = {k: (v if k in owned else v.copy()) for k, v in extras.items()}

        log = cls._assemble(
            case_ids=case_ids,
            lengths=lengths,
            activities=activities,
            codes=act_codes,
            columns=extras,
            case_attrs={},
            roles=roles,
            names=names,
        )
        return log.lift_to_case(*lifted) if lifted else log

    @classmethod
    def from_records(
        cls,
        records: Iterable[Mapping[str, Any]] | Iterable[Sequence[Any]],
        /,
        *,
        columns: Sequence[str] | None = None,
        case: RoleArg = AUTO,
        activity: RoleArg = AUTO,
        timestamp: OptionalRoleArg = AUTO,
        start_timestamp: OptionalRoleArg = AUTO,
        resource: OptionalRoleArg = AUTO,
        case_attributes: Sequence[str] | None = None,
        unit: str | None = None,
        missing: MissingPolicy = "error",
    ) -> EventLog:
        """Build a log from one record per event: dicts, or tuples plus ``columns``.

        Keys missing from a dict count as missing values. The other parameters are those
        of :meth:`from_columns`.

        Examples
        --------
        >>> import intarsia as ia
        >>> log = ia.EventLog.from_records(
        ...     [(1, "a"), (2, "a"), (1, "b")], columns=["case_id", "activity"]
        ... )
        >>> log.to_traces()
        [('a', 'b'), ('a',)]
        """
        rows = records if isinstance(records, list | tuple) else list(records)
        data: dict[str, list[Any]]
        if rows and isinstance(rows[0], Mapping):
            keys = (
                list(columns)
                if columns is not None
                else list(dict.fromkeys(chain.from_iterable(rows)))
            )
            data = {key: [row.get(key) for row in rows] for key in keys}  # type: ignore[union-attr]
        else:
            if columns is None:
                raise SchemaError(
                    "records given as tuples need their column names, e.g. "
                    "EventLog.from_records(rows, columns=['case_id', 'activity', 'timestamp']). "
                    "(An empty list of records needs them too.)"
                )
            keys = list(columns)
            width = len(keys)
            for row in rows:
                if len(row) != width:
                    raise SchemaError(f"record {row!r} does not have {width} values ({keys})")
            data = {key: [row[j] for row in rows] for j, key in enumerate(keys)}  # type: ignore[index]
        try:
            return cls.from_columns(
                data,
                case=case,
                activity=activity,
                timestamp=timestamp,
                start_timestamp=start_timestamp,
                resource=resource,
                case_attributes=case_attributes,
                unit=unit,
                missing=missing,
            )
        except SchemaError as exc:
            if "from_columns" in str(exc):
                raise type(exc)(str(exc).replace("from_columns", "from_records")) from None
            raise

    @classmethod
    def from_traces(
        cls,
        traces: Iterable[Iterable[Any]],
        /,
        *,
        case_ids: Sequence[Any] | NDArray[Any] | None = None,
        start: TimestampLike | None = None,
        step: DurationLike = "1h",
        case_step: DurationLike = "1d",
        case_attributes: Mapping[str, ArrayLike | Sequence[Any]] | None = None,
        case: str = "case_id",
        activity: str = "activity",
        timestamp: str = "timestamp",
    ) -> EventLog:
        """Build a log from a list of traces (each a sequence of activity labels).

        Parameters
        ----------
        traces
            One sequence of labels per case. Labels are converted to ``str``. A plain
            string is a trace of one-character activities (``"abc"`` is ``a, b, c``).
        case_ids
            One id per trace; defaults to ``0, 1, 2, ...``. Cases are stored sorted by id,
            so with the default ids :meth:`to_traces` returns the traces in input order.
        start
            If given, synthetic timestamps are attached: event ``j`` of trace ``i`` happens
            at ``start + i * case_step + j * step``. Without it the log is order-only.
        step, case_step
            Spacing of the synthetic timestamps (seconds, or strings like ``"30min"``).
        case_attributes
            Mapping of name to one value per trace.
        case, activity, timestamp
            Column names to use.

        Raises
        ------
        SchemaError
            If a trace is empty (every case needs at least one event), or ids repeat.

        Examples
        --------
        >>> import intarsia as ia
        >>> ia.EventLog.from_traces(["abc", "ac"]).to_traces()
        [('a', 'b', 'c'), ('a', 'c')]
        >>> log = ia.EventLog.from_traces(
        ...     [["a", "b"], ["a"]], case_ids=["y", "x"], start="2024-01-01", step="30min"
        ... )
        >>> log.to_traces(), log.timestamps[:2]
        ([('a',), ('a', 'b')], array(['2024-01-02T00:00:00.000000000', \
'2024-01-01T00:00:00.000000000'],
              dtype='datetime64[ns]'))
        """
        sequences = [t if isinstance(t, list | tuple | str) else list(t) for t in traces]
        lengths = np.fromiter(map(len, sequences), dtype=np.int64, count=len(sequences))
        if lengths.shape[0] and int(np.min(lengths)) == 0:
            raise SchemaError(
                f"trace {int(np.argmin(lengths))} is empty: every case needs at least one "
                "event. Remove empty traces before building the log."
            )
        n_cases = lengths.shape[0]
        ids: NDArray[Any] | list[Any]
        if case_ids is None:
            ids = np.arange(n_cases, dtype=np.int64)
        else:
            ids = case_ids if isinstance(case_ids, np.ndarray) else list(case_ids)
            if len(ids) != n_cases:
                raise SchemaError(f"got {len(ids)} case ids for {n_cases} traces")
            if len(set(ids if isinstance(ids, list) else ids.tolist())) != n_cases:
                raise SchemaError("case_ids must be unique: several traces share an id")
        index = np.repeat(np.arange(n_cases), lengths)
        if isinstance(ids, np.ndarray):
            case_column: NDArray[Any] | list[Any] = ids[index]
        else:
            case_column = [ids[i] for i in index.tolist()]
        data: dict[str, Any] = {
            case: case_column,
            activity: list(chain.from_iterable(sequences)),
        }
        if start is not None:
            data[timestamp] = _synthetic_timestamps(lengths, start, step, case_step)
        attrs = dict(case_attributes or {})
        for name, values in attrs.items():
            column = as_column(values)
            if column.shape[0] != n_cases:
                raise SchemaError(
                    f"case attribute {name!r} has {column.shape[0]} values for {n_cases} traces"
                )
            if name in data:
                raise SchemaError(f"case attribute {name!r} clashes with a column name")
            data[name] = column[index]
        return cls.from_columns(
            data,
            case=case,
            activity=activity,
            timestamp=timestamp if start is not None else None,
            start_timestamp=None,
            resource=None,
            case_attributes=list(attrs),
        )

    @classmethod
    def from_variants(
        cls,
        variants: Mapping[Sequence[Any], int] | Iterable[tuple[Sequence[Any], int]],
        /,
        *,
        start: TimestampLike | None = None,
        step: DurationLike = "1h",
        case_step: DurationLike = "1d",
        case: str = "case_id",
        activity: str = "activity",
        timestamp: str = "timestamp",
    ) -> EventLog:
        """Build a log from variants and their frequencies.

        Cases are numbered ``0, 1, 2, ...`` in the order the variants are given. The other
        parameters are those of :meth:`from_traces`.

        Examples
        --------
        >>> import intarsia as ia
        >>> log = ia.EventLog.from_variants({("a", "b", "c"): 3, ("a", "c"): 1})
        >>> log.n_cases, log.to_variants()
        (4, {('a', 'b', 'c'): 3, ('a', 'c'): 1})
        """
        items = list(variants.items()) if isinstance(variants, Mapping) else list(variants)
        traces: list[Sequence[Any]] = []
        for variant, count in items:
            if isinstance(count, bool) or not isinstance(count, int | np.integer) or count < 0:
                raise SchemaError(
                    f"variant frequency must be a non-negative int, got {count!r} for {variant!r}"
                )
            traces.extend([variant] * int(count))
        return cls.from_traces(
            traces,
            start=start,
            step=step,
            case_step=case_step,
            case=case,
            activity=activity,
            timestamp=timestamp,
        )

    @classmethod
    def from_text(
        cls,
        text: str,
        /,
        *,
        sep: str | None = None,
        start: TimestampLike | None = None,
        step: DurationLike = "1h",
        case_step: DurationLike = "1d",
    ) -> EventLog:
        """Build a toy log from a compact text notation.

        Grammar::

            log      := trace (("," | ";" | newline) trace)*
            trace    := body [("*" | "^") count]
            body     := one-character activities         abcd       (compact form)
                      | labels separated by whitespace   reg check  (word form)
                      | labels separated by " > "        register request > decide
                                                                    (arrow form)

        The arrow form is for ordinary labels, which contain spaces: a ``>`` that stands
        alone (whitespace or the end of the trace on both sides) separates two labels,
        and a label keeps its inner spaces. A trace of one such label ends with the
        arrow: ``register request >``. The arrow form is used for all traces as soon as
        one trace body contains such an arrow; otherwise the word form is used for all
        traces as soon as one trace body contains whitespace. Force a form with
        ``sep=""`` (characters), ``sep=" "`` (words) or ``sep=">"`` (arrows; any other
        string splits on that string). ``count`` repeats the trace. Empty items are
        ignored, so a trailing comma is fine.

        Parameters
        ----------
        text
            The notation, e.g. ``"abcd*3, acbd*2, aed"``.
        sep
            Activity separator inside a trace; ``None`` chooses automatically.
        start, step, case_step
            Optional synthetic timestamps, as in :meth:`from_traces`.

        Raises
        ------
        ParseError
            If the text does not follow the grammar.

        Examples
        --------
        >>> import intarsia as ia
        >>> ia.EventLog.from_text("abcd*3, acbd*2, aed").to_variants()
        {('a', 'b', 'c', 'd'): 3, ('a', 'c', 'b', 'd'): 2, ('a', 'e', 'd'): 1}
        >>> ia.EventLog.from_text("접수 심사 지급 *2, 접수 반려").to_variants()
        {('접수', '심사', '지급'): 2, ('접수', '반려'): 1}
        >>> ia.EventLog.from_text("register request > check ticket > decide *2").to_variants()
        {('register request', 'check ticket', 'decide'): 2}
        """
        if not isinstance(text, str):
            raise PieceError(f"from_text expects a str, got {type(text).__name__}")
        parsed: list[tuple[str, int]] = []
        for raw in text.replace(";", ",").replace("\n", ",").split(","):
            item = raw.strip()
            if not item:
                continue
            body, count = item, 1
            for mark in ("*", "^"):
                head, found, tail = item.rpartition(mark)
                if found:
                    if not tail.strip().isdigit():
                        raise ParseError(
                            f"cannot parse trace {item!r}: expected a count after {mark!r}, "
                            "as in 'abc*3'"
                        )
                    body, count = head.strip(), int(tail)
                    break
            if not body:
                raise ParseError(f"cannot parse trace {item!r}: it has no activities")
            parsed.append((body, count))
        words = any(len(body.split()) > 1 for body, _ in parsed) if sep is None else sep != ""
        arrows = sep is None and any(_ARROW.search(body) for body, _ in parsed)
        variants: list[tuple[Sequence[str], int]] = []
        for body, count in parsed:
            if arrows:
                labels: Sequence[str] = [
                    part.strip() for part in _ARROW.split(body) if part.strip()
                ]
            elif not words:
                labels = [c for c in body if not c.isspace()]
            elif sep is None or sep.isspace():
                labels = body.split()
            else:
                labels = [part.strip() for part in body.split(sep) if part.strip()]
            variants.append((tuple(labels), count))
        return cls.from_variants(variants, start=start, step=step, case_step=case_step)

    # ================================================================== canonical arrays

    @property
    def n_cases(self) -> int:
        """Number of cases."""
        return int(self._case_ids.shape[0])

    @property
    def n_events(self) -> int:
        """Number of events."""
        return int(self._codes.shape[0])

    @property
    def n_activities(self) -> int:
        """Number of distinct activities."""
        return len(self._activities)

    def __len__(self) -> int:
        """Number of cases."""
        return self.n_cases

    def __iter__(self) -> Iterator[Trace]:
        """Iterate over the cases as :class:`Trace` views, in canonical order."""
        return (Trace(self, i) for i in range(self.n_cases))

    @property
    def roles(self) -> Roles:
        """Which column plays which role."""
        return self._roles

    @property
    def case_ids(self) -> NDArray[Any]:
        """Sorted unique case ids, shape ``(n_cases,)``; ``int64`` or ``str`` dtype."""
        return self._case_ids

    @property
    def offsets(self) -> NDArray[np.int64]:
        """CSR offsets, shape ``(n_cases + 1,)``: case ``i`` owns events
        ``offsets[i]:offsets[i + 1]``. ``offsets[:-1]`` indexes each case's first event and
        ``offsets[1:] - 1`` its last.
        """
        return self._offsets

    @property
    def case_lengths(self) -> NDArray[np.int64]:
        """Number of events of each case, shape ``(n_cases,)``; always ``>= 1``."""
        return self._cached("case_lengths", lambda: np.diff(self._offsets))

    @property
    def case_index(self) -> NDArray[np.int64]:
        """Case ordinal of each event, shape ``(n_events,)``, non-decreasing."""
        return self._cached(
            "case_index",
            lambda: np.repeat(np.arange(self.n_cases, dtype=np.int64), self.case_lengths),
        )

    @property
    def positions(self) -> NDArray[np.int64]:
        """Zero-based position of each event inside its case, shape ``(n_events,)``."""
        return self._cached(
            "positions",
            lambda: (
                np.arange(self.n_events, dtype=np.int64)
                - np.repeat(self._offsets[:-1], self.case_lengths)
            ),
        )

    @property
    def activities(self) -> tuple[str, ...]:
        """The activity vocabulary: the distinct labels in **alphabetical order**.

        Codes (:attr:`activity_codes`) index into it. The order is the sorted order of
        the labels, *not* the order in which the activities first occur and not the
        order of the process: do not take the steps of a funnel or the columns of a
        chart from it. For the process order use the most frequent variant,
        ``log.variants()["variant"][0]``, a discovered model, or
        ``intarsia.stats.activity_position(log)``, which orders the activities by where in
        their cases they occur.

        Examples
        --------
        >>> import intarsia as ia
        >>> log = ia.EventLog.from_text("register check pay *3, register pay")
        >>> log.activities
        ('check', 'pay', 'register')
        >>> log.variants()["variant"][0]
        ('register', 'check', 'pay')
        """
        return self._activities

    @property
    def activity_codes(self) -> NDArray[np.int32]:
        """Activity code of each event, shape ``(n_events,)``, ``int32``."""
        return self._codes

    @property
    def labels(self) -> NDArray[np.str_]:
        """Activity label of each event, shape ``(n_events,)`` (``activities[codes]``)."""

        def build() -> NDArray[np.str_]:
            if not self._activities:
                return np.empty(0, dtype="<U1")
            return np.asarray(self._activities)[self._codes]

        return self._cached("labels", build)

    @property
    def has_timestamps(self) -> bool:
        """Whether the log has a ``timestamp`` role."""
        return self._roles.timestamp is not None

    @property
    def has_start_timestamps(self) -> bool:
        """Whether the log has a ``start_timestamp`` role."""
        return self._roles.start_timestamp is not None

    @property
    def has_resources(self) -> bool:
        """Whether the log has a ``resource`` role."""
        return self._roles.resource is not None

    @property
    def timestamps(self) -> NDArray[np.datetime64]:
        """Timestamp of each event, ``datetime64[ns]`` (naive UTC), never ``NaT``.

        Raises
        ------
        MissingRoleError
            If the log is order-only.
        """
        return self._columns[self._roles.require("timestamp", needed_for="log.timestamps")]

    @property
    def start_timestamps(self) -> NDArray[np.datetime64]:
        """Start timestamp of each event, ``datetime64[ns]``; may contain ``NaT``.

        Raises
        ------
        MissingRoleError
            If the log has no ``start_timestamp`` role.
        """
        column = self._roles.require("start_timestamp", needed_for="log.start_timestamps")
        return self._columns[column]

    @property
    def resources(self) -> NDArray[Any]:
        """Resource of each event (the column of the ``resource`` role).

        Raises
        ------
        MissingRoleError
            If the log has no ``resource`` role.
        """
        return self._columns[self._roles.require("resource", needed_for="log.resources")]

    @property
    def time_range(self) -> tuple[np.datetime64, np.datetime64] | None:
        """``(first, last)`` timestamp, or ``None`` for an order-only or empty log."""
        if not self.has_timestamps or self.n_events == 0:
            return None
        ts = self.timestamps
        return (np.min(ts[self._offsets[:-1]]), np.max(ts[self._offsets[1:] - 1]))

    def case_durations(self) -> NDArray[np.float64]:
        """Duration of each case in float seconds, shape ``(n_cases,)``.

        The time from the first to the last timestamp of the case. With a
        ``start_timestamp`` role, the case begins at its earliest start timestamp.

        Raises
        ------
        MissingRoleError
            If the log is order-only.
        """
        column = self._roles.require("timestamp", needed_for="log.case_durations()")
        ts = self._columns[column].view(np.int64)
        if self.n_cases == 0:
            return np.empty(0, dtype=np.float64)
        first = ts[self._offsets[:-1]]
        if self._roles.start_timestamp is not None:
            start = self._columns[self._roles.start_timestamp]
            begin = np.where(np.isnat(start), ts, start.view(np.int64))
            first = np.minimum(first, np.minimum.reduceat(begin, self._offsets[:-1]))
        out: NDArray[np.float64] = (ts[self._offsets[1:] - 1] - first) / 1e9
        return _ro(out)

    # ================================================================== columns

    @property
    def columns(self) -> tuple[str, ...]:
        """Names of the event-level columns, in their original order."""
        return self._names

    @property
    def case_columns(self) -> tuple[str, ...]:
        """Names of the case-level attributes."""
        return tuple(self._case_attrs)

    def __contains__(self, name: object) -> bool:
        """Whether ``name`` is an event-level column."""
        return name in self._names

    def __getitem__(self, name: str) -> NDArray[Any]:
        """Return the event-level column ``name`` as a read-only array ``(n_events,)``."""
        if name in self._columns:
            return self._columns[name]
        if name == self._roles.activity:
            return self.labels
        if name == self._roles.case:
            return self._cached("case_column", lambda: self._case_ids[self.case_index])
        if name in self._case_attrs:
            raise ColumnNotFoundError(
                f"{name!r} is a case attribute, not an event column: use "
                f"log.case_attr({name!r}), or log.broadcast_to_events({name!r}) first"
            )
        raise ColumnNotFoundError(
            f"no event column {name!r} in this log; columns are {list(self._names)}"
        )

    def case_attr(self, name: str, /) -> NDArray[Any]:
        """Return the case attribute ``name`` as a read-only array ``(n_cases,)``.

        The name of the case column itself is accepted and returns :attr:`case_ids`.
        """
        if name in self._case_attrs:
            return self._case_attrs[name]
        if name == self._roles.case:
            return self._case_ids
        if name in self._names:
            raise ColumnNotFoundError(
                f"{name!r} is an event column, not a case attribute: use log[{name!r}], or "
                f"log.lift_to_case({name!r}) if it is constant inside each case"
            )
        raise ColumnNotFoundError(
            f"no case attribute {name!r} in this log; case attributes are {list(self._case_attrs)}"
        )

    def code_of(self, activity: str, /) -> int:
        """Return the code of an activity label.

        Raises
        ------
        KeyError
            If the label is not in the vocabulary.
        """
        index: dict[str, int] = self._cached(
            "code_index", lambda: {a: i for i, a in enumerate(self._activities)}
        )
        try:
            return index[activity]
        except KeyError:
            raise KeyError(
                f"no activity {activity!r} in this log; activities are {list(self._activities)}"
            ) from None

    # ================================================================== filtering

    def _gather_cases(self, index: NDArray[np.intp], new_ids: NDArray[Any] | None) -> EventLog:
        """Build the log made of the cases at ``index`` (internal; trusts its input)."""
        lengths = self.case_lengths[index]
        starts = np.cumsum(lengths) - lengths
        events = np.repeat(self._offsets[:-1][index] - starts, lengths) + np.arange(
            int(lengths.sum()), dtype=np.int64
        )
        return self._assemble(
            case_ids=self._case_ids[index] if new_ids is None else new_ids,
            lengths=lengths,
            activities=self._activities,
            codes=self._codes[events],
            columns={k: v[events] for k, v in self._columns.items()},
            case_attrs={k: v[index] for k, v in self._case_attrs.items()},
            roles=self._roles,
            names=self._names,
        )

    def filter_events(self, mask: ArrayLike, /) -> EventLog:
        """Keep the events where the boolean ``mask`` (length ``n_events``) is true.

        Cases left without events disappear, and the activity vocabulary is re-compacted.

        Examples
        --------
        >>> import intarsia as ia
        >>> log = ia.EventLog.from_text("abc, bb")
        >>> log.filter_events(log.labels != "b").to_traces()
        [('a', 'c')]
        """
        keep = self._mask(mask, self.n_events, "events")
        lengths = np.bincount(self.case_index[keep], minlength=self.n_cases)
        alive = lengths > 0
        return self._assemble(
            case_ids=self._case_ids[alive],
            lengths=lengths[alive],
            activities=self._activities,
            codes=self._codes[keep],
            columns={k: v[keep] for k, v in self._columns.items()},
            case_attrs={k: v[alive] for k, v in self._case_attrs.items()},
            roles=self._roles,
            names=self._names,
        )

    def filter_cases(self, mask: ArrayLike, /) -> EventLog:
        """Keep the cases where the boolean ``mask`` (length ``n_cases``) is true.

        Examples
        --------
        >>> import intarsia as ia
        >>> log = ia.EventLog.from_text("abc, ab, a")
        >>> log.filter_cases(log.case_lengths >= 2).n_cases
        2
        """
        keep = self._mask(mask, self.n_cases, "cases")
        return self._gather_cases(np.flatnonzero(keep), None)

    def take_cases(self, indices: ArrayLike, /, *, reindex: bool = False) -> EventLog:
        """Select cases by position.

        Parameters
        ----------
        indices
            Positions into the canonical case order (negative values count from the end).
        reindex
            ``False`` (default): the result keeps the original case ids, so it is the
            subset of the selected cases in canonical order and ``indices`` must not
            repeat. ``True``: the selected cases get fresh ids ``0, 1, 2, ...`` in the
            order given, so repetitions are allowed (bootstrap resampling).

        Examples
        --------
        >>> import intarsia as ia
        >>> log = ia.EventLog.from_text("a, bb, ccc")
        >>> log.take_cases([2, 0]).to_traces()
        [('a',), ('c', 'c', 'c')]
        >>> log.take_cases([2, 2, 0], reindex=True).to_traces()
        [('c', 'c', 'c'), ('c', 'c', 'c'), ('a',)]
        """
        index = np.asarray(indices)
        if index.ndim != 1 or (index.size and index.dtype.kind not in "iu"):
            raise SchemaError(
                "take_cases expects a one-dimensional array of integer positions; for a "
                "boolean mask use filter_cases"
            )
        index = index.astype(np.intp)
        n = self.n_cases
        if index.size and (int(np.min(index)) < -n or int(np.max(index)) >= n):
            raise IndexError(f"case positions out of range for a log with {n} cases")
        index = np.where(index < 0, index + n, index)
        if reindex:
            return self._gather_cases(index, np.arange(index.shape[0], dtype=np.int64))
        unique = np.unique(index)
        if unique.shape[0] != index.shape[0]:
            raise SchemaError(
                "take_cases got repeated positions, which would duplicate case ids. Pass "
                "reindex=True to give the selected cases fresh ids."
            )
        return self._gather_cases(unique, None)

    def head(self, n: int = 5, /) -> EventLog:
        """Return the first ``n`` cases in canonical order."""
        return self._gather_cases(np.arange(min(max(n, 0), self.n_cases)), None)

    def sample(
        self,
        n: int | None = None,
        /,
        *,
        frac: float | None = None,
        seed: Seed = None,
        replace: bool = False,
    ) -> EventLog:
        """Draw a random sample of cases.

        Parameters
        ----------
        n
            Number of cases to draw.
        frac
            Fraction of cases to draw (rounded); give either ``n`` or ``frac``.
        seed
            ``int`` for a reproducible sample, a ``numpy.random.Generator``, or ``None``.
        replace
            Draw with replacement (a bootstrap sample). Because a case may then appear
            several times, the sampled cases get fresh ids ``0, 1, 2, ...``.

        Examples
        --------
        >>> import intarsia as ia
        >>> log = ia.EventLog.from_text("abc*10, ac*10")
        >>> log.sample(5, seed=1).n_cases, log.sample(frac=0.5, seed=1).n_cases
        (5, 10)
        >>> log.sample(5, seed=1).equals(log.sample(5, seed=1))
        True
        """
        if (n is None) == (frac is None):
            raise OptionError("sample(): give exactly one of the options `n` and `frac`")
        if frac is not None:
            if frac < 0 or (frac > 1 and not replace):
                raise option_error(
                    "frac", frac, "between 0 and 1 (or above 1 with replace=True)", where="sample()"
                )
            n = round(frac * self.n_cases)
        assert n is not None
        if n < 0 or (n > self.n_cases and not replace):
            raise OptionError(
                f"cannot sample {n} of {self.n_cases} cases without replacement; pass "
                "replace=True for a bootstrap sample"
            )
        if replace and n > 0 and self.n_cases == 0:
            raise EmptyLogError("cannot sample cases from an empty log")
        rng = as_rng(seed)
        if replace:
            return self.take_cases(rng.integers(0, self.n_cases, size=n), reindex=True)
        return self.take_cases(rng.choice(self.n_cases, size=n, replace=False))

    def split_by(self, column: str, /) -> dict[Any, EventLog]:
        """Split the log by the values of an event column or a case attribute.

        Returns
        -------
        dict
            ``{value: sub-log}``, keys in sorted order. Splitting on a case attribute
            partitions the cases; splitting on an event column partitions the events.
            Missing values are grouped under ``None``.

        Examples
        --------
        >>> import intarsia as ia
        >>> log = ia.EventLog.from_traces(
        ...     ["ab", "ac", "a"], case_attributes={"arm": ["A", "B", "A"]}
        ... )
        >>> {arm: part.n_cases for arm, part in log.split_by("arm").items()}
        {'A': 2, 'B': 1}
        """
        by_case = column in self._case_attrs or column == self._roles.case
        values = self.case_attr(column) if by_case else self[column]
        uniques, codes = factorize(values)
        try:
            order = sorted(range(len(uniques)), key=uniques.__getitem__)
        except TypeError:
            order = list(range(len(uniques)))
        select = self.filter_cases if by_case else self.filter_events
        out: dict[Any, EventLog] = {uniques[i]: select(codes == i) for i in order}
        if codes.size and int(np.min(codes)) < 0:
            out[None] = select(codes < 0)
        return out

    # ================================================================== columns: edits

    def _replace(self, **changes: Any) -> EventLog:
        parts: dict[str, Any] = {
            "case_ids": self._case_ids,
            "offsets": self._offsets,
            "activities": self._activities,
            "codes": self._codes,
            "columns": self._columns,
            "case_attrs": self._case_attrs,
            "roles": self._roles,
            "names": self._names,
        }
        parts.update(changes)
        return self._from_parts(**parts)

    def _rebuild(self, columns: dict[str, Any], roles: Roles, lifted: Sequence[str]) -> EventLog:
        return EventLog.from_columns(columns, **roles.as_dict(), case_attributes=lifted)  # type: ignore[arg-type]

    def with_column(self, name: str, values: ArrayLike | Iterable[Any], /) -> EventLog:
        """Return a log with the event column ``name`` added or replaced.

        ``values`` must be aligned with the canonical event order (compute them from this
        log's arrays). Replacing a role column re-encodes or re-sorts the log as needed;
        replacing the case column turns case attributes into ordinary event columns.

        Examples
        --------
        >>> import intarsia as ia
        >>> log = ia.EventLog.from_text("abc, ab")
        >>> log.with_column("is_last", log.positions == log.case_lengths[log.case_index] - 1)[
        ...     "is_last"
        ... ]
        array([False, False,  True, False,  True])
        """
        if not isinstance(name, str):
            raise SchemaError(f"column names must be str, got {name!r}")
        if name in self._case_attrs:
            raise SchemaError(
                f"{name!r} is already a case attribute; drop it first or pick another name"
            )
        column = as_column(values)
        if column.shape[0] != self.n_events:
            raise SchemaError(
                f"column {name!r} has {column.shape[0]} values, the log has {self.n_events} events"
            )
        if self._roles.role_of(name) is not None:
            data = self.to_columns(case_attributes=True)
            data[name] = column
            lifted = self.case_columns if name != self._roles.case else ()
            return self._rebuild(data, self._roles, lifted)
        names = self._names if name in self._names else (*self._names, name)
        return self._replace(columns={**self._columns, name: column.copy()}, names=names)

    def with_case_attr(
        self, name: str, values: ArrayLike | Iterable[Any] | Mapping[Any, Any], /
    ) -> EventLog:
        """Return a log with the case attribute ``name`` added or replaced.

        Parameters
        ----------
        name
            Attribute name; must not clash with an event column.
        values
            One value per case aligned with :attr:`case_ids`, or a mapping from case id to
            value (cases not in the mapping get ``None``).

        Examples
        --------
        >>> import intarsia as ia
        >>> log = ia.EventLog.from_text("abc, ab")
        >>> log.with_case_attr("long", log.case_lengths > 2).case_attr("long")
        array([ True, False])
        """
        if not isinstance(name, str):
            raise SchemaError(f"case attribute names must be str, got {name!r}")
        if name in self._names:
            raise SchemaError(f"{name!r} is already an event column; pick another name")
        if isinstance(values, Mapping):
            column = as_column([values.get(cid) for cid in self._case_ids.tolist()])
        else:
            column = as_column(values)
        if column.shape[0] != self.n_cases:
            raise SchemaError(
                f"case attribute {name!r} has {column.shape[0]} values, the log has "
                f"{self.n_cases} cases"
            )
        return self._replace(case_attrs={**self._case_attrs, name: column.copy()})

    def drop_columns(self, *names: str) -> EventLog:
        """Return a log without the given event columns or case attributes.

        The case and activity columns cannot be dropped. Dropping the timestamp column
        turns the log into an order-only log (the current event order is kept).
        """
        roles = self._roles
        for name in names:
            if name not in self._names and name not in self._case_attrs:
                raise ColumnNotFoundError(
                    f"cannot drop {name!r}: no such event column or case attribute; columns "
                    f"are {list(self._names)}, case attributes {list(self._case_attrs)}"
                )
            role = roles.role_of(name)
            if role in ("case", "activity"):
                raise SchemaError(f"cannot drop {name!r}: it is the {role} column")
            if role == "timestamp" and roles.start_timestamp not in (None, *names):
                raise SchemaError(
                    f"cannot drop the timestamp column {name!r} while keeping the start "
                    f"timestamp column {roles.start_timestamp!r}"
                )
            if role is not None:
                roles = roles.replace(**{role: None})
        return self._replace(
            columns={k: v for k, v in self._columns.items() if k not in names},
            case_attrs={k: v for k, v in self._case_attrs.items() if k not in names},
            names=tuple(n for n in self._names if n not in names),
            roles=roles,
        )

    def with_roles(
        self,
        *,
        case: RoleArg = AUTO,
        activity: RoleArg = AUTO,
        timestamp: OptionalRoleArg = AUTO,
        start_timestamp: OptionalRoleArg = AUTO,
        resource: OptionalRoleArg = AUTO,
        unit: str | None = None,
    ) -> EventLog:
        """Return a log in which other columns play the roles.

        Roles not mentioned stay as they are. Changing ``activity`` re-encodes the
        vocabulary; changing ``case`` or ``timestamp`` re-groups and re-sorts the events.
        When the case column changes, case attributes become ordinary event columns.

        Examples
        --------
        >>> import intarsia as ia
        >>> log = ia.EventLog.from_columns(
        ...     {"case_id": [1, 1, 2], "activity": ["a", "b", "a"], "team": ["x", "y", "x"]}
        ... )
        >>> log.with_roles(activity="team").activities
        ('x', 'y')
        """
        changes = {
            role: value
            for role, value in zip(
                ROLE_NAMES, (case, activity, timestamp, start_timestamp, resource), strict=True
            )
            if value is not AUTO
        }
        roles = self._roles.replace(**changes)
        for role, column in roles.items():
            if column is not None and column not in self._names:
                if column in self._case_attrs:
                    raise SchemaError(
                        f"{column!r} is a case attribute; call log.broadcast_to_events"
                        f"({column!r}) before giving it the {role!r} role"
                    )
                raise ColumnNotFoundError(
                    f"{role}={column!r} is not a column; columns are {list(self._names)}"
                )
        if roles == self._roles:
            return self
        same_case = roles.case == self._roles.case
        data = self.to_columns(case_attributes=True)
        lifted = self.case_columns if same_case else ()
        return EventLog.from_columns(data, **roles.as_dict(), case_attributes=lifted, unit=unit)  # type: ignore[arg-type]

    def map_activities(self, mapping: Mapping[str, Any] | Callable[[str], Any], /) -> EventLog:
        """Rename (and thereby possibly merge) activities.

        Parameters
        ----------
        mapping
            A dict from old to new label (labels not in it stay unchanged), or a function
            applied to every label of the vocabulary. New labels are converted to ``str``.

        Examples
        --------
        >>> import intarsia as ia
        >>> log = ia.EventLog.from_text("abc, acb")
        >>> log.map_activities({"b": "x", "c": "x"}).to_traces()
        [('a', 'x', 'x'), ('a', 'x', 'x')]
        >>> log.map_activities(str.upper).activities
        ('A', 'B', 'C')
        """
        if isinstance(mapping, Mapping):
            renamed = [mapping.get(a, a) for a in self._activities]
        elif callable(mapping):
            renamed = [mapping(a) for a in self._activities]
        else:
            raise PieceError("map_activities expects a mapping or a callable")
        for old, new in zip(self._activities, renamed, strict=True):
            if new is None or (isinstance(new, float) and new != new):
                raise SchemaError(f"activity {old!r} was mapped to a missing value")
        activities, remap = normalize_activities(renamed)
        return self._replace(activities=activities, codes=remap[self._codes])

    def lift_to_case(self, *columns: str) -> EventLog:
        """Turn event columns that are constant inside every case into case attributes.

        Raises
        ------
        SchemaError
            If a column varies inside a case, or plays a role.

        Examples
        --------
        >>> import intarsia as ia
        >>> log = ia.EventLog.from_columns(
        ...     {"case_id": [1, 1, 2], "activity": ["a", "b", "a"], "tier": ["gold"] * 2 + ["free"]}
        ... )
        >>> lifted = log.lift_to_case("tier")
        >>> lifted.columns, lifted.case_columns, lifted.case_attr("tier")
        (('case_id', 'activity'), ('tier',), array(['gold', 'free'], dtype='<U4'))
        """
        attrs = dict(self._case_attrs)
        first_event = self._offsets[:-1]
        for name in columns:
            if self._roles.role_of(name) is not None:
                raise SchemaError(
                    f"column {name!r} plays the {self._roles.role_of(name)!r} role and cannot "
                    "become a case attribute"
                )
            values = self[name]
            per_case = values[first_event]
            if not _same_values(per_case[self.case_index], values):
                spread = per_case[self.case_index]
                if values.dtype.kind == "O":
                    differs = np.fromiter(
                        (a != b for a, b in zip(spread.tolist(), values.tolist(), strict=True)),
                        dtype=bool,
                        count=values.shape[0],
                    )
                else:
                    differs = spread != values
                    if values.dtype.kind in "fMm":
                        both_missing = (
                            np.isnan(values) & np.isnan(spread)
                            if values.dtype.kind == "f"
                            else np.isnat(values) & np.isnat(spread)
                        )
                        differs &= ~both_missing
                case_id = self._case_ids[self.case_index[int(np.argmax(differs))]].item()
                raise SchemaError(
                    f"column {name!r} is not constant inside each case (for example in case "
                    f"{case_id!r}), so it cannot be a case attribute"
                )
            attrs[name] = per_case
        return self._replace(
            columns={k: v for k, v in self._columns.items() if k not in columns},
            names=tuple(n for n in self._names if n not in columns),
            case_attrs=attrs,
        )

    def broadcast_to_events(self, *names: str) -> EventLog:
        """Turn case attributes into event columns (the value repeats on each event).

        With no names, all case attributes are broadcast.
        """
        chosen = names or self.case_columns
        columns = dict(self._columns)
        for name in chosen:
            columns[name] = self.case_attr(name)[self.case_index]
            if name == self._roles.case:
                raise SchemaError(f"{name!r} is the case column, it is already event-level")
        return self._replace(
            columns=columns,
            names=(*self._names, *chosen),
            case_attrs={k: v for k, v in self._case_attrs.items() if k not in chosen},
        )

    @classmethod
    def concat(
        cls,
        logs: Iterable[EventLog],
        /,
        *,
        keys: Sequence[Any] | None = None,
        key_name: str = "source",
    ) -> EventLog:
        """Concatenate logs. See :func:`intarsia.concat`."""
        return concat(logs, keys=keys, key_name=key_name)

    def pipe(
        self, func: Callable[Concatenate[EventLog, P], R], /, *args: P.args, **kwargs: P.kwargs
    ) -> R:
        """Call ``func(self, *args, **kwargs)`` and return its result.

        For method-chaining with functions that are not pieces.

        Examples
        --------
        >>> import intarsia as ia
        >>> ia.EventLog.from_text("abc*2").pipe(lambda log, k: log.n_events * k, 10)
        60
        """
        return func(self, *args, **kwargs)

    # ================================================================== views, exports

    @overload
    def trace(self, index: int, /) -> Trace: ...
    @overload
    def trace(self, /, *, case_id: Any) -> Trace: ...
    def trace(self, index: int | None = None, /, *, case_id: Any = None) -> Trace:
        """Return one case as a :class:`Trace` view.

        Parameters
        ----------
        index
            Position in the canonical case order (negative values count from the end).
        case_id
            Alternatively, the id of the case (keyword-only, because ids may be integers
            too).

        Examples
        --------
        >>> import intarsia as ia
        >>> log = ia.EventLog.from_traces(["ab", "c"], case_ids=["x", "y"])
        >>> log.trace(0).activities, log.trace(case_id="y").activities
        (('a', 'b'), ('c',))
        """
        if (index is None) == (case_id is None):
            raise PieceError("pass either a position, log.trace(0), or log.trace(case_id=...)")
        if index is not None:
            if isinstance(index, bool) or not isinstance(index, int | np.integer):
                raise PieceError(
                    f"log.trace() takes an integer position; to look a case up by id use "
                    f"log.trace(case_id={index!r})"
                )
            n = self.n_cases
            if not -n <= index < n:
                raise IndexError(f"case position {index} out of range for a log with {n} cases")
            return Trace(self, int(index) % n)
        ids = self._case_ids
        wanted = case_id
        if ids.dtype.kind == "U" and not isinstance(wanted, str):
            wanted = str(wanted)
        elif ids.dtype.kind in "iu":
            # Compare exactly: NumPy would turn an int64/uint64 mix into float64.
            whole = isinstance(wanted, int | np.integer) or (
                isinstance(wanted, float | np.floating) and float(wanted).is_integer()
            )
            limits = np.iinfo(ids.dtype)
            if isinstance(wanted, bool) or not whole or not limits.min <= int(wanted) <= limits.max:
                raise KeyError(f"no case with id {case_id!r} in this log")
            wanted = ids.dtype.type(int(wanted))
        try:
            pos = int(np.searchsorted(ids, wanted))
        except (TypeError, ValueError):
            pos = self.n_cases
        if pos >= self.n_cases or ids[pos] != wanted:
            raise KeyError(f"no case with id {case_id!r} in this log")
        return Trace(self, pos)

    def _variant_groups(self) -> tuple[NDArray[np.int64], list[tuple[str, ...]], NDArray[np.int64]]:
        """Compute ``(variant index per case, variant tuples, counts)`` in final order."""

        def build() -> tuple[NDArray[np.int64], list[tuple[str, ...]], NDArray[np.int64]]:
            n = self.n_cases
            if n == 0:
                return np.empty(0, dtype=np.int64), [], np.empty(0, dtype=np.int64)
            codes = self._codes
            starts = self._offsets[:-1]
            lengths = self.case_lengths
            keys = _sequence_hashes(codes, self.positions, starts, len(self._activities))
            pos = self.positions
            order = np.lexsort((keys[1], keys[0], lengths))
            sk0, sk1, sl = keys[0][order], keys[1][order], lengths[order]
            new = np.ones(n, dtype=bool)
            new[1:] = (sk0[1:] != sk0[:-1]) | (sk1[1:] != sk1[:-1]) | (sl[1:] != sl[:-1])
            group_sorted = np.cumsum(new) - 1
            group = np.empty(n, dtype=np.int64)
            group[order] = group_sorted
            rep = order[np.flatnonzero(new)]  # one representative case per group
            # Verify exactly: every case must equal its representative, event by event.
            twin = starts[rep[group]][self.case_index] + pos
            if not np.array_equal(codes, codes[twin]):  # a hash collision: group exactly
                table: dict[bytes, int] = {}
                raw = codes.tobytes()
                off = (self._offsets * codes.itemsize).tolist()
                group = np.fromiter(
                    (table.setdefault(raw[off[i] : off[i + 1]], len(table)) for i in range(n)),
                    dtype=np.int64,
                    count=n,
                )
                _, rep = np.unique(group, return_index=True)
            counts = np.bincount(group, minlength=rep.shape[0])
            code_list = codes.tolist()
            off_list = self._offsets.tolist()
            code_tuples = [tuple(code_list[off_list[c] : off_list[c + 1]]) for c in rep.tolist()]
            # Vocabulary is sorted, so code order is label order.
            ranking = sorted(
                range(len(code_tuples)), key=lambda g: (-int(counts[g]), code_tuples[g])
            )
            rank = np.empty(len(ranking), dtype=np.int64)
            rank[ranking] = np.arange(len(ranking))
            acts = self._activities
            variants = [tuple(acts[c] for c in code_tuples[g]) for g in ranking]
            return _ro(rank[group]), variants, _ro(counts[ranking])

        result: tuple[NDArray[np.int64], list[tuple[str, ...]], NDArray[np.int64]] = self._cached(
            "variants", build
        )
        return result

    def variants(self) -> Table:
        """Return the variants (distinct traces) of the log as a :class:`Table`.

        Returns
        -------
        Table
            Columns ``variant`` (tuple of labels), ``cases`` (how many cases follow it)
            and ``share`` (``cases / n_cases``, a fraction that is displayed as a
            percentage), ordered by cases descending, then by variant
            lexicographically. Row ``k`` is the variant that :attr:`variant_index` calls
            ``k``.

        Examples
        --------
        >>> import intarsia as ia
        >>> ia.EventLog.from_text("abcd*3, acbd*2, aed").variants()
        variant       cases  share
        ⟨a, b, c, d⟩      3  50.0%
        ⟨a, c, b, d⟩      2  33.3%
        ⟨a, e, d⟩         1  16.7%
        [3 rows × 3 columns]
        """
        _, variants, counts = self._variant_groups()
        return Table(
            {
                "variant": np.fromiter(variants, dtype=object, count=len(variants)),
                "cases": counts,
                "share": counts / max(self.n_cases, 1),
            },
            units={"cases": "count", "share": "share"},
        )

    @property
    def variant_index(self) -> NDArray[np.int64]:
        """Row of :meth:`variants` that each case follows, shape ``(n_cases,)``."""
        return self._variant_groups()[0]

    @property
    def variant_codes(self) -> tuple[NDArray[np.int32], ...]:
        """The variants as arrays of activity codes, in the order of :meth:`variants`.

        ``log.variant_codes[k]`` is variant ``k`` as a read-only ``int32`` array of
        indices into :attr:`activities`, so ``[log.activities[c] for c in
        log.variant_codes[k]]`` are the labels of ``log.variants()["variant"][k]``. For
        algorithms that work on codes (alignments, replay): no labels are built or
        looked up on the way.

        Examples
        --------
        >>> import intarsia as ia
        >>> log = ia.EventLog.from_text("abcd*3, acbd*2, aed")
        >>> [codes.tolist() for codes in log.variant_codes]
        [[0, 1, 2, 3], [0, 2, 1, 3], [0, 4, 3]]
        """

        def build() -> tuple[NDArray[np.int32], ...]:
            group = self._variant_groups()[0]
            _, first = np.unique(group, return_index=True)  # one case per variant, in order
            offsets = self._offsets
            return tuple(_ro(self._codes[offsets[c] : offsets[c + 1]]) for c in first.tolist())

        result: tuple[NDArray[np.int32], ...] = self._cached("variant_codes", build)
        return result

    def to_text(self, *, sep: str | None = None) -> str:
        """Return the traces in the notation that :meth:`from_text` reads.

        The inverse of :meth:`from_text` for the control flow: one item per variant with
        its count, most frequent first (the order of :meth:`variants`), so that
        ``EventLog.from_text(log.to_text())`` has the same traces as ``log``. Timestamps,
        case ids and attributes are not part of the notation.

        Parameters
        ----------
        sep
            ``None`` chooses the shortest form that ``from_text(text)`` reads back
            exactly: the compact form (``abcd*3``) if every activity is a single
            character, words separated by spaces (``register check *3``) if no label
            contains whitespace, and otherwise the arrow form, which holds ordinary
            labels: ``register request > check ticket > decide *3``. ``" "`` forces
            words (read back with ``from_text(text, sep=" ")``) and ``">"`` forces
            arrows (read back with ``from_text(text)``).

        Raises
        ------
        SchemaError
            If a label cannot be written even in the arrow form: it is empty, starts or
            ends with whitespace, contains ``,``, ``;`` or a line break, or contains a
            ``>`` that stands alone. With ``sep=" "`` also if a label contains
            whitespace.

        Examples
        --------
        >>> import intarsia as ia
        >>> ia.EventLog.from_traces([["a", "b"], ["a", "c"], ["a", "b"]]).to_text()
        'ab*2, ac'
        >>> log = ia.EventLog.from_traces([["접수", "심사"], ["접수", "반려"], ["접수", "심사"]])
        >>> log.to_text()
        '접수 심사 *2, 접수 반려'
        >>> ia.EventLog.from_text(log.to_text()).to_variants() == log.to_variants()
        True
        >>> requests = ia.datasets.request_handling()
        >>> requests.to_text().split(", ")[0]
        'register request > examine casually > check ticket > decide > pay compensation *2'
        >>> ia.EventLog.from_text(requests.to_text()).to_variants() == requests.to_variants()
        True
        """
        if sep not in (None, " ", ">"):
            raise SchemaError(f"to_text() writes sep=None, sep=' ' or sep='>', got sep={sep!r}")
        variants = self.to_variants()
        spaced = any(any(c.isspace() for c in a) for a in self._activities)
        arrows = sep == ">" or (
            sep is None
            and (
                spaced
                # words that from_text(text) would read as one activity per character
                or (
                    bool(variants)
                    and any(len(a) != 1 for a in self._activities)
                    and all(len(v) == 1 for v in variants)
                )
                # a word '>' would be read as an arrow
                or ">" in self._activities
            )
        )
        if arrows:
            bad = [
                a
                for a in self._activities
                if not a
                or a != a.strip()
                or any(c in ",;\n" for c in a)
                or _ARROW.search(a) is not None
            ]
            rule = (
                "A label must not be empty, start or end with whitespace, contain ',', "
                "';' or a line break, or contain a '>' that stands alone."
            )
        else:
            bad = [a for a in self._activities if not a or any(c.isspace() or c in ",;" for c in a)]
            rule = (
                "With sep=' ' a label must not be empty or contain whitespace, ',' or ';'; "
                "to_text() without sep writes labels with spaces as 'a b > c d'."
            )
        if bad:
            shown = ", ".join(repr(a) for a in bad[:5]) + (" ..." if len(bad) > 5 else "")
            raise SchemaError(
                f"to_text() cannot write {count_noun(len(bad), 'activity')} in the notation "
                f"of from_text(): {shown}. {rule} Rename them first, e.g. "
                "log.map_activities(str.strip), or use to_variants() / to_traces()."
            )
        words = arrows or sep is not None or any(len(a) != 1 for a in self._activities)
        joiner = " > " if arrows else " " if words else ""
        items = []
        for variant, count in variants.items():
            body = joiner.join(variant)
            if arrows and len(variant) == 1:
                body += " >"  # a lone label still shows the arrow that marks the form
            # A '*' or '^' inside a label would be taken for the count mark: write the count.
            counted = count != 1 or "*" in body or "^" in body
            items.append(f"{body}{' ' if words else ''}*{count}" if counted else body)
        return ", ".join(items)

    def plot(self, **options: Any) -> Any:
        """Draw the process map of the log: ``intarsia.plot.process_map(log, **options)``.

        Raises
        ------
        FeatureNotAvailableError
            If ``intarsia.plot`` is not part of this build.
        """
        draw = resolve_feature("intarsia.plot", "process_map", purpose="EventLog.plot()")
        return draw(self, **options)

    def to_traces(self) -> list[tuple[str, ...]]:
        """Return the traces as tuples of labels, in canonical case order."""
        labels = self.labels.tolist()
        off = self._offsets.tolist()
        return [tuple(labels[off[i] : off[i + 1]]) for i in range(self.n_cases)]

    def to_variants(self) -> dict[tuple[str, ...], int]:
        """Return ``{variant: count}``, ordered like :meth:`variants`."""
        _, variants, counts = self._variant_groups()
        return dict(zip(variants, counts.tolist(), strict=True))

    def to_columns(self, *, case_attributes: bool = False) -> dict[str, NDArray[Any]]:
        """Return the event-level columns as ``{name: array}`` (canonical order).

        Parameters
        ----------
        case_attributes
            Also include the case attributes, broadcast to one value per event.

        Notes
        -----
        ``EventLog.from_columns(log.to_columns(), **log.roles.as_dict())`` rebuilds an
        equal log (pass ``case_attributes=log.case_columns`` on both sides to keep those).
        """
        out = {name: self[name] for name in self._names}
        if case_attributes:
            index = self.case_index
            for name, values in self._case_attrs.items():
                out[name] = _ro(values[index])
        return out

    def to_records(
        self, *, case_attributes: bool = True, raw: bool = False
    ) -> list[dict[str, Any]]:
        """Return one dict per event (canonical order).

        A record holds what a row of :meth:`to_pandas` holds: the event columns and, by
        default, the case attributes, with plain Python values. A timestamp is a naive
        ``datetime.datetime`` in UTC; a missing one is ``None``. **A ``datetime`` holds
        microseconds**, so digits below a microsecond are cut off: ``raw=True`` is the
        exact form. :meth:`Trace.events` follows the same rule.

        Parameters
        ----------
        case_attributes
            Include the case attributes, repeated on every event of the case.
        raw
            Keep timestamps as ``numpy.datetime64[ns]`` values (nanosecond precision,
            ``NaT`` for missing), which is what the log stores.

        Examples
        --------
        >>> import intarsia as ia
        >>> log = ia.EventLog.from_text("ab", start="2024-01-01", step="30min")
        >>> log.to_records()[1]
        {'case_id': 0, 'activity': 'b', 'timestamp': datetime.datetime(2024, 1, 1, 0, 30)}
        >>> raw = log.to_records(raw=True)[1]["timestamp"]
        >>> type(raw).__name__, str(raw)
        ('datetime64', '2024-01-01T00:30:00.000000000')
        """
        columns = self.to_columns(case_attributes=case_attributes)
        names = list(columns)
        lists = [_plain_values(arr, raw) for arr in columns.values()]
        return [dict(zip(names, row, strict=True)) for row in zip(*lists, strict=True)]

    def to_pandas(self, **kwargs: Any) -> Any:
        """Return the log as a ``pandas.DataFrame`` (delegates to ``intarsia.interop``)."""
        func = resolve_feature("intarsia.interop", "to_pandas", purpose="EventLog.to_pandas()")
        return func(self, **kwargs)

    def to_polars(self, **kwargs: Any) -> Any:
        """Return the log as a ``polars.DataFrame`` (delegates to ``intarsia.interop``)."""
        func = resolve_feature("intarsia.interop", "to_polars", purpose="EventLog.to_polars()")
        return func(self, **kwargs)

    def to_arrow(self, **kwargs: Any) -> Any:
        """Return the log as a ``pyarrow.Table`` (delegates to ``intarsia.interop``)."""
        func = resolve_feature("intarsia.interop", "to_arrow", purpose="EventLog.to_arrow()")
        return func(self, **kwargs)

    # ================================================================== identity

    def equals(self, other: object, /) -> bool:
        """Whether ``other`` is a log with the same content.

        Two logs are equal when they have the same roles, the same event columns and case
        attributes (column order is irrelevant) and the same values in canonical order.
        ``log == other`` is the same test.
        """
        if not isinstance(other, EventLog):
            return False
        if self is other:
            return True
        if (
            self._roles != other._roles
            or self._activities != other._activities
            or set(self._names) != set(other._names)
            or set(self._case_attrs) != set(other._case_attrs)
        ):
            return False
        if not (
            _same_values(self._case_ids, other._case_ids)
            and np.array_equal(self._offsets, other._offsets)
            and np.array_equal(self._codes, other._codes)
        ):
            return False
        return all(_same_values(v, other._columns[k]) for k, v in self._columns.items()) and all(
            _same_values(v, other._case_attrs[k]) for k, v in self._case_attrs.items()
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EventLog):
            return NotImplemented
        return self.equals(other)

    def __hash__(self) -> int:
        return hash(self.fingerprint())

    def fingerprint(self) -> str:
        """Return a stable hexadecimal hash of the log's content.

        Equal logs (:meth:`equals`) have equal fingerprints, across processes and
        platforms. Use it as a cache key for experiment results.

        Examples
        --------
        >>> import intarsia as ia
        >>> a = ia.EventLog.from_text("abc, ac")
        >>> b = ia.EventLog.from_traces([["a", "b", "c"], ["a", "c"]])
        >>> a.fingerprint() == b.fingerprint(), len(a.fingerprint())
        (True, 32)
        """

        def build() -> str:
            digest = hashlib.blake2b(digest_size=16)
            digest.update(repr(("intarsia.EventLog/1", self._roles.as_dict())).encode())
            digest.update(repr(self._activities).encode("utf-8", "surrogatepass"))
            _hash_array(digest, self._case_ids)
            _hash_array(digest, self._offsets)
            _hash_array(digest, self._codes)
            for label, group in (("col", self._columns), ("attr", self._case_attrs)):
                for name in sorted(group):
                    digest.update(f"|{label}:{name!r}|".encode("utf-8", "surrogatepass"))
                    _hash_array(digest, group[name])
            return digest.hexdigest()

        text: str = self._cached("fingerprint", build)
        return text

    def __getstate__(self) -> dict[str, Any]:
        return {
            "case_ids": self._case_ids,
            "offsets": self._offsets,
            "activities": self._activities,
            "codes": self._codes,
            "columns": self._columns,
            "case_attrs": self._case_attrs,
            "roles": self._roles,
            "names": self._names,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._case_ids = _ro(state["case_ids"])
        self._offsets = _ro(state["offsets"])
        self._activities = state["activities"]
        self._codes = _ro(state["codes"])
        self._columns = {k: _ro(v) for k, v in state["columns"].items()}
        self._case_attrs = {k: _ro(v) for k, v in state["case_attrs"].items()}
        # (a pickle written before roles knew the case attributes gets them here)
        self._roles = state["roles"].replace(case_attributes=tuple(self._case_attrs))
        self._names = state["names"]
        self._cache = {}

    # ================================================================== display

    def _summary(self) -> list[str]:
        def plural(n: int, word: str, many: str | None = None) -> str:
            return f"{n:,} {word if n == 1 else (many or word + 's')}"

        parts = [
            plural(self.n_cases, "case"),
            plural(self.n_events, "event"),
            plural(self.n_activities, "activity", "activities"),
        ]
        span = self.time_range
        if span is not None:
            first, last = (str(t.astype("datetime64[D]")) for t in span)
            parts.append(first if first == last else f"{first} → {last}")
        return parts

    def __repr__(self) -> str:
        return f"EventLog({' · '.join(self._summary())})"

    def describe(self) -> Table:
        """Return summary statistics of the log as a two-column :class:`Table`.

        ``describe`` is **for reading**: one row per fact, values already formatted
        (``3h``, ``min 3 · median 4 · mean 3.83 · max 4``), which is what ``print(log
        .describe())`` and a notebook should show. To **compute** with the numbers use
        ``intarsia.stats.summary(log)``, which has one column per statistic and plain
        numbers (durations in seconds) in a single row. Here the counts are integers
        that display with thousands separators (``2,760``) and everything else is
        text; timestamps print to the second, as in the other tables.

        Examples
        --------
        >>> import intarsia as ia
        >>> ia.EventLog.from_text("abcd*3, acbd*2, aed", start="2024-01-01").describe()
        metric                value
        cases                 6
        events                23
        activities            5
        variants              3
        events per case       min 3 · median 4 · mean 3.83 · max 4
        first event           2024-01-01
        last event            2024-01-06 02:00:00
        median case duration  3h
        mean case duration    2h 50m
        [9 rows × 2 columns]
        """
        rows: list[tuple[str, Any]] = [
            ("cases", self.n_cases),
            ("events", self.n_events),
            ("activities", self.n_activities),
            ("variants", len(self._variant_groups()[1])),
        ]
        if self.n_cases:
            lengths = self.case_lengths
            rows.append(
                (
                    "events per case",
                    f"min {int(np.min(lengths)):,} · median {float(np.median(lengths)):,g} · "
                    f"mean {float(lengths.mean()):,.3g} · max {int(np.max(lengths)):,}",
                )
            )
        span = self.time_range
        if span is not None:
            durations = self.case_durations()
            first, last = format_timestamps(span)  # to the second, unless they would look equal
            rows += [
                ("first event", first),
                ("last event", last),
                ("median case duration", humanize_duration(float(np.median(durations)))),
                ("mean case duration", humanize_duration(float(durations.mean()))),
            ]
        if self.has_resources and self.n_events:
            rows.append(("resources", len(factorize(self.resources)[0])))
        return Table(
            {
                "metric": [r[0] for r in rows],
                "value": np.fromiter((r[1] for r in rows), dtype=object, count=len(rows)),
            },
            # the numbers of this column are counts: displayed with thousands separators
            units={"value": COUNT},
        )

    def _repr_html_(self) -> str:
        esc = html.escape
        roles = ", ".join(
            f"{role}=<code>{esc(col)}</code>" for role, col in self._roles.items() if col
        )
        extra = [n for n in self._names if self._roles.role_of(n) is None]
        lines = [f"<b>EventLog</b> · {esc(' · '.join(self._summary()))}", f"roles: {roles}"]
        if extra:
            lines.append("columns: " + ", ".join(f"<code>{esc(n)}</code>" for n in extra))
        if self._case_attrs:
            lines.append(
                "case attributes: " + ", ".join(f"<code>{esc(n)}</code>" for n in self._case_attrs)
            )
        if self.n_cases:
            top = self.variants().head(5)
            items = "".join(
                f"<li>{esc(format_cell(v))} × {c:,}</li>"
                for v, c in zip(top["variant"].tolist(), top["cases"].tolist(), strict=True)
            )
            lines.append(f"top variants:<ol style='margin:0'>{items}</ol>")
        body = "".join(f"<div>{line}</div>" for line in lines)
        return (
            '<div class="intarsia-log" style="border:1px solid #8884;border-radius:6px;'
            f'padding:8px 12px;display:inline-block;line-height:1.5">{body}</div>'
        )

    # ================================================================== internals

    def _cached(self, key: str, build: Callable[[], R]) -> R:
        try:
            cached: R = self._cache[key]
        except KeyError:
            pass
        else:
            return cached
        value: Any = build()
        if isinstance(value, np.ndarray):
            value = _ro(value)
        self._cache[key] = value
        made: R = value
        return made

    @staticmethod
    def _mask(mask: ArrayLike, length: int, what: str) -> NDArray[np.bool_]:
        arr = np.asarray(mask)
        if arr.dtype.kind != "b" or arr.shape != (length,):
            raise SchemaError(
                f"expected a boolean mask with one entry per {what[:-1]} ({length}), got dtype "
                f"{arr.dtype} and shape {arr.shape}"
            )
        return arr


class Trace:
    """A read-only view of one case of an :class:`EventLog`.

    Obtained by iterating a log or from :meth:`EventLog.trace`. Iterating a trace, taking
    its ``len`` or indexing it with an integer treats it as the sequence of its activity
    labels; indexing with a column name returns that column for the case's events.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc, ac", start="2024-01-01", step="30min")
    >>> trace = log.trace(0)
    >>> trace
    Trace(case_id=0, ⟨a, b, c⟩)
    >>> trace.case_id, trace.activities, len(trace), trace[-1], trace.duration
    (0, ('a', 'b', 'c'), 3, 'c', 3600.0)
    >>> next(trace.events())
    {'case_id': 0, 'activity': 'a', 'timestamp': datetime.datetime(2024, 1, 1, 0, 0)}
    """

    __slots__ = ("_index", "_log", "_slice")

    def __init__(self, log: EventLog, index: int, /) -> None:
        self._log = log
        self._index = index
        self._slice = slice(int(log.offsets[index]), int(log.offsets[index + 1]))

    @property
    def index(self) -> int:
        """Position of the case in the log's canonical order."""
        return self._index

    @property
    def case_id(self) -> Any:
        """Id of the case (``int`` or ``str``)."""
        return self._log.case_ids[self._index].item()

    @property
    def activities(self) -> tuple[str, ...]:
        """The activity labels of the case, in order."""
        return tuple(self._log.labels[self._slice].tolist())

    @property
    def activity_codes(self) -> NDArray[np.int32]:
        """Activity codes of the case's events."""
        return self._log.activity_codes[self._slice]

    @property
    def timestamps(self) -> NDArray[np.datetime64]:
        """Timestamps of the case's events (raises ``MissingRoleError`` if order-only)."""
        return self._log.timestamps[self._slice]

    @property
    def start_timestamps(self) -> NDArray[np.datetime64]:
        """Start timestamps of the case's events."""
        return self._log.start_timestamps[self._slice]

    @property
    def duration(self) -> float:
        """Duration of the case in seconds (see :meth:`EventLog.case_durations`)."""
        return float(self._log.case_durations()[self._index])

    @property
    def attrs(self) -> dict[str, Any]:
        """The case attributes as ``{name: value}``."""
        log = self._log
        return {name: _scalar(log.case_attr(name)[self._index]) for name in log.case_columns}

    def attr(self, name: str, /) -> Any:
        """Return one case attribute."""
        return _scalar(self._log.case_attr(name)[self._index])

    def events(self, *, raw: bool = False) -> Iterator[dict[str, Any]]:
        """Iterate over the events as dicts of all event columns.

        The same values as :meth:`EventLog.to_records` gives (without the case
        attributes, which are in :attr:`attrs`): plain Python values, a timestamp as a
        naive ``datetime.datetime`` in UTC, a missing one as ``None``. **A ``datetime``
        holds microseconds**, so digits below a microsecond are cut off.

        Parameters
        ----------
        raw
            Keep timestamps as ``numpy.datetime64[ns]`` values (``NaT`` for missing):
            what the log stores, and the exact form.

        Examples
        --------
        >>> import intarsia as ia
        >>> log = ia.EventLog.from_text("ab", start="2024-01-01", step="30min")
        >>> list(log.trace(0).events())[1]
        {'case_id': 0, 'activity': 'b', 'timestamp': datetime.datetime(2024, 1, 1, 0, 30)}
        >>> str(next(log.trace(0).events(raw=True))["timestamp"])
        '2024-01-01T00:00:00.000000000'
        """
        log = self._log
        names = log.columns
        lists = [_plain_values(log[name][self._slice], raw) for name in names]
        for row in zip(*lists, strict=True):
            yield dict(zip(names, row, strict=True))

    def __len__(self) -> int:
        return self._slice.stop - self._slice.start

    def __iter__(self) -> Iterator[str]:
        return iter(self.activities)

    @overload
    def __getitem__(self, key: int) -> str: ...
    @overload
    def __getitem__(self, key: str) -> NDArray[Any]: ...
    def __getitem__(self, key: int | str) -> Any:
        if isinstance(key, str):
            return self._log[key][self._slice]
        return self.activities[key]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Trace):
            return NotImplemented
        return self.case_id == other.case_id and list(self.events(raw=True)) == list(
            other.events(raw=True)
        )

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        labels = self.activities
        shown = ", ".join(labels[:12]) + (f", … +{len(labels) - 12}" if len(labels) > 12 else "")
        return f"Trace(case_id={self.case_id!r}, ⟨{shown}⟩)"


def _scalar(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) and value.dtype.kind not in "Mm" else value


def _stack(parts: list[NDArray[Any] | None], sizes: list[int]) -> NDArray[Any]:
    """Concatenate columns of several logs; ``None`` marks a log without the column."""
    kinds = {p.dtype.kind for p in parts if p is not None}
    absent = any(p is None for p in parts)
    if not absent and (len(kinds) == 1 or kinds <= set("iuf")):
        return np.concatenate([p for p in parts if p is not None])
    if absent and kinds <= set("iuf"):
        filled = [
            np.full(s, np.nan) if p is None else p.astype(np.float64)
            for p, s in zip(parts, sizes, strict=True)
        ]
        return np.concatenate(filled)
    if absent and kinds == {"M"}:
        nat = np.datetime64("NaT", "ns")
        return np.concatenate(
            [
                np.full(s, nat) if p is None else p.astype("datetime64[ns]")
                for p, s in zip(parts, sizes, strict=True)
            ]
        )
    out = np.empty(sum(sizes), dtype=object)
    at = 0
    for p, s in zip(parts, sizes, strict=True):
        if p is not None:
            out[at : at + s] = np.fromiter(_to_list(p), dtype=object, count=s)
        at += s
    return out


def concat(
    logs: Iterable[EventLog], /, *, keys: Sequence[Any] | None = None, key_name: str = "source"
) -> EventLog:
    """Concatenate event logs into one.

    The logs must use the same role columns. Other columns and case attributes are united;
    where a log lacks one, its cells are missing (``nan``, ``NaT`` or ``None``).

    Parameters
    ----------
    logs
        The logs to combine.
    keys
        One label per log. When given, every case id becomes ``"<key>/<case id>"``, so
        ids from different logs can never collide, and the key is stored in the case
        attribute ``key_name``. Without ``keys`` the case ids must be distinct across logs.
    key_name
        Name of the case attribute holding the keys.

    Raises
    ------
    SchemaError
        If roles differ, or case ids collide and no ``keys`` are given.

    Examples
    --------
    >>> import intarsia as ia
    >>> a = ia.EventLog.from_text("abc*2")
    >>> b = ia.EventLog.from_text("ac")
    >>> both = ia.concat([a, b], keys=["A", "B"])
    >>> both.case_ids, both.case_attr("source")
    (array(['A/0', 'A/1', 'B/0'], dtype='<U3'), array(['A', 'A', 'B'], dtype='<U1'))
    >>> {k: v.n_cases for k, v in both.split_by("source").items()}
    {'A': 2, 'B': 1}
    """
    items = list(logs)
    if not items:
        raise OptionError("concat needs at least one log")
    for item in items:
        if not isinstance(item, EventLog):
            raise PieceError(f"concat expects EventLog objects, got {type(item).__name__}")
    roles = items[0].roles
    for item in items[1:]:
        if item.roles != roles:
            raise SchemaError(
                f"cannot concatenate logs with different roles: {roles} vs {item.roles}. "
                "Rename columns or use with_roles() so that the role columns match."
            )
    if keys is not None:
        keys = list(keys)
        if len(keys) != len(items) or len(set(keys)) != len(keys):
            raise SchemaError("keys must hold one distinct label per log")
    names = tuple(dict.fromkeys(chain.from_iterable(item.columns for item in items)))
    attr_names = tuple(dict.fromkeys(chain.from_iterable(item.case_columns for item in items)))
    clash = set(names) & set(attr_names)
    if clash:
        raise SchemaError(
            f"{sorted(clash)} are event columns in some logs and case attributes in others"
        )
    if keys is not None and (key_name in names or key_name in attr_names):
        raise SchemaError(f"key_name={key_name!r} clashes with an existing column; pick another")

    # -- case ids -------------------------------------------------------------------
    if keys is not None:
        id_parts = [
            np.char.add(f"{key}/", item.case_ids.astype(str))
            for key, item in zip(keys, items, strict=True)
        ]
    else:
        id_parts = [item.case_ids for item in items]
        kinds = {p.dtype.kind for p in id_parts if p.shape[0]}
        if kinds == {"i", "u"}:
            # int64 and uint64 ids meet: concatenating would promote both to float64.
            # Decide the common type from the exact values (uint64, or decimal strings).
            merged = integer_ids([i for p in id_parts for i in p.tolist()])
            sizes = np.cumsum([p.shape[0] for p in id_parts])[:-1]
            id_parts = np.split(merged, sizes)
        elif len(kinds) > 1:
            id_parts = [p.astype(str) for p in id_parts]
    case_ids = np.concatenate(id_parts)
    if case_ids.dtype.kind == "U" and case_ids.shape[0]:
        case_ids = case_ids.astype(f"U{max(1, int(np.char.str_len(case_ids).max()))}")
    if case_ids.dtype.kind not in "iuU":  # e.g. only empty logs
        case_ids = case_ids.astype(np.int64)
    order = np.argsort(case_ids, kind="stable")
    sorted_ids = case_ids[order]
    if sorted_ids.shape[0] > 1 and bool((sorted_ids[1:] == sorted_ids[:-1]).any()):
        dup = sorted_ids[1:][sorted_ids[1:] == sorted_ids[:-1]][0]
        raise SchemaError(
            f"case id {dup.item()!r} occurs in more than one log. Pass keys=[...] to keep the "
            "logs apart (case ids become '<key>/<case id>')."
        )

    # -- shared vocabulary, stacked arrays -------------------------------------------
    activities = tuple(sorted(set(chain.from_iterable(item.activities for item in items))))
    position = {a: i for i, a in enumerate(activities)}
    code_parts = [
        np.array([position[a] for a in item.activities], dtype=np.int32)[item.activity_codes]
        if item.n_events
        else np.empty(0, dtype=np.int32)
        for item in items
    ]
    n_events = [item.n_events for item in items]
    n_cases = [item.n_cases for item in items]
    columns = {
        name: _stack([item._columns.get(name) for item in items], n_events)
        for name in names
        if name not in (roles.case, roles.activity)
    }
    attrs = {
        name: _stack([item._case_attrs.get(name) for item in items], n_cases) for name in attr_names
    }
    if keys is not None:
        attrs[key_name] = np.repeat(as_column(keys), n_cases)
    stacked = EventLog._assemble(
        case_ids=case_ids,
        lengths=np.concatenate([item.case_lengths for item in items]),
        activities=activities,
        codes=np.concatenate(code_parts),
        columns=columns,
        case_attrs=attrs,
        roles=roles,
        names=names,
    )
    return stacked._gather_cases(order, None)
