"""Encodings: from prefixes to matrices."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Self, TypeAlias

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    COUNT,
    SECONDS,
    ColumnNotFoundError,
    EventLog,
    OptionError,
    PieceError,
    Result,
    SchemaError,
    Table,
    check_choice,
    count_noun,
    factorize,
    is_missing,
    piece,
)
from intarsia.predict._contexts import activity_codes_in, learn_keys, look_up
from intarsia.predict._params import Configured, check_int
from intarsia.predict._prefixes import View, view_of
from intarsia.predict._running import (
    elapsed_seconds,
    layers,
    running,
    running_moments,
    since_previous_seconds,
)
from intarsia.stats.toolkit import ts_ns

__all__ = [
    "Aggregate",
    "Bag",
    "CaseAttributes",
    "Combined",
    "Encoder",
    "EncoderLike",
    "Features",
    "IndexBased",
    "LastState",
    "NGrams",
    "Sequence",
    "as_encoder",
    "encode",
]

Ints: TypeAlias = NDArray[np.int64]
Floats: TypeAlias = NDArray[np.float64]
Unknown: TypeAlias = Literal["ignore", "indicator", "error"]

UNKNOWN = "<unknown>"
_TIME_UNITS = {"elapsed": SECONDS, "since_previous": SECONDS}
STATISTICS = ("mean", "min", "max", "sum", "std", "last")


@dataclass(frozen=True, eq=False, repr=False)
class Features(Result):
    """A matrix with one row per prefix, and what its rows and columns mean.

    Attributes
    ----------
    X
        ``(n_prefixes, n_features)`` floats; for :class:`Sequence` a tensor
        ``(n_prefixes, length, n_channels)``. Read-only: use ``X.copy()`` for a library
        that wants to write to it.
    names
        Names of the features (of the channels for a tensor).
    case_ids
        The original case of each row.
    prefix_lengths
        How many events of the case each row has seen.
    encoder
        The fitted encoder. ``features.encoder.transform(test)`` gives the same columns for
        other data.

    Examples
    --------
    >>> import intarsia as ia
    >>> features = ia.predict.encode(ia.EventLog.from_text("ab, b"), method="bag")
    >>> features
    Features(3 prefixes × 2 features · Bag())
    >>> features.X.tolist(), features["count(b)"].tolist()
    ([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], [0.0, 1.0, 1.0])
    >>> features.case_ids.tolist(), features.prefix_lengths.tolist()
    ([0, 0, 1], [1, 2, 1])
    """

    X: NDArray[Any]
    names: tuple[str, ...]
    case_ids: NDArray[Any]
    prefix_lengths: Ints
    encoder: Encoder

    def __post_init__(self) -> None:
        for name in ("X", "case_ids", "prefix_lengths"):
            view = getattr(self, name).view()  # the caller's own array stays as it is
            view.flags.writeable = False
            object.__setattr__(self, name, view)

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of ``X``."""
        return self.X.shape

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, name: str) -> NDArray[Any]:
        """Return one feature (or channel) by name."""
        if name not in self.names:
            raise ColumnNotFoundError(f"no feature {name!r}; features are {list(self.names)}")
        column: NDArray[Any] = self.X[..., self.names.index(name)]
        return column

    def table(self) -> Table:
        """Return ``case_id``, ``prefix_length`` and one column per feature.

        A tensor gives one row per prefix and step, with the position in a ``step`` column.
        A feature whose name is taken by one of these columns gets the suffix ``_feature``.

        Examples
        --------
        >>> import intarsia as ia
        >>> ia.predict.encode(ia.EventLog.from_text("ab"), method="bag").table()
        case_id  prefix_length  count(a)  count(b)
              0              1         1         0
              0              2         1         1
        [2 rows × 4 columns]
        """
        data: dict[str, Any] = {"case_id": self.case_ids, "prefix_length": self.prefix_lengths}
        X = self.X
        if X.ndim == 3:
            n, steps, width = X.shape
            data = {name: np.repeat(column, steps) for name, column in data.items()}
            data["step"] = np.tile(np.arange(steps), n)
            X = X.reshape(n * steps, width)
        known = self.encoder.units if self.encoder.is_fitted else {}
        units = {"prefix_length": COUNT}
        for j, name in enumerate(self.names):
            unit = known.get(name)
            while name in data:
                name += "_feature"
            data[name] = X[:, j]
            if unit is not None:
                units[name] = unit
        return Table(data, units=units)

    def to_pandas(self) -> Any:
        """Return :meth:`table` as a ``pandas.DataFrame``."""
        return self.table().to_pandas()

    def to_polars(self) -> Any:
        """Return :meth:`table` as a ``polars.DataFrame``."""
        return self.table().to_polars()

    def __repr__(self) -> str:
        nouns = ("prefix", "feature") if self.X.ndim == 2 else ("prefix", "step", "channel")
        size = " × ".join(count_noun(n, noun) for n, noun in zip(self.X.shape, nouns, strict=True))
        return f"Features({size} · {self.encoder!r})"


# ---------------------------------------------------------------------- base


@dataclass(frozen=True, eq=False, repr=False)
class Encoder(Configured):
    """Base class of the encoders: ``fit``, ``transform``, ``fit_transform`` and ``+``.

    An encoder is an immutable value. ``fit(log)`` returns a fitted copy that knows the
    columns; ``transform(log)`` applies it to any log. Both take a plain log, which stands
    for all prefixes of all its cases, or a prefix log. ``a + b`` puts the columns of two
    encoders side by side.

    Row ``i`` depends only on the events of prefix ``i`` (and, if you ask for them, on case
    attributes).

    Examples
    --------
    >>> import intarsia as ia
    >>> encoder = ia.predict.LastState() + ia.predict.Bag(binary=True)
    >>> isinstance(encoder, ia.predict.Encoder), encoder.is_fitted
    (True, False)
    >>> fitted = encoder.fit(ia.EventLog.from_text("ab"))
    >>> fitted.names
    ('activity[-1]=a', 'activity[-1]=b', 'has(a)', 'has(b)')
    >>> fitted.transform(ia.EventLog.from_text("ba")).X.tolist()
    [[0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 1.0]]
    """

    def fit(self, log: EventLog, /) -> Self:
        """Return a copy fitted to a training log."""
        view_of(log)
        return self._fitted(**self._learn(log))

    def transform(self, log: EventLog, /) -> Features:
        """Encode the prefixes of a log with the columns learned by :meth:`fit`."""
        names = self.names
        view = view_of(log)
        X = self._apply(view)
        return Features(X, names, view.case_ids, view.lengths, self)

    def fit_transform(self, log: EventLog, /) -> Features:
        """Fit to a log and encode it."""
        return self.fit(log).transform(log)

    @property
    def names(self) -> tuple[str, ...]:
        """Names of the features (after ``fit``)."""
        names: tuple[str, ...] = self._need()["names"]
        return names

    @property
    def units(self) -> dict[str, str]:
        """Units of the features that have one (after ``fit``), as in :class:`intarsia.Table`."""
        return dict(self._need().get("units", {}))

    def __add__(self, other: Encoder) -> Combined:
        if not isinstance(other, Encoder):
            return NotImplemented
        return Combined((self, other))

    def _learn(self, log: EventLog) -> dict[str, Any]:
        raise NotImplementedError

    def _apply(self, view: View) -> NDArray[Any]:
        raise NotImplementedError


def _check_unknown(value: str) -> None:
    check_choice(value, ("ignore", "indicator", "error"), "unknown")


def _as_names(value: str | Iterable[str], option: str) -> tuple[str, ...]:
    names = (value,) if isinstance(value, str) else tuple(value)
    if not all(isinstance(n, str) for n in names):
        raise PieceError(f"{option} must be column names, got {value!r}")
    return tuple(dict.fromkeys(names))


# ---------------------------------------------------------------------- columns


def _numeric(values: NDArray[Any], name: str) -> Floats | None:
    """The column as floats with ``nan`` for missing, or ``None`` if it is categorical."""
    kind = values.dtype.kind
    if kind in "mM":
        raise SchemaError(
            f"{name!r} holds times, which are not a feature by themselves; turn it into a "
            "number first with log.with_column(...)"
        )
    if kind in "biuf":
        return values.astype(np.float64)
    if kind == "O":
        cells = values.tolist()
        known = [v for v in cells if not is_missing(v)]
        if known and all(isinstance(v, int | float | np.number | np.bool_) for v in known):
            return np.array([np.nan if is_missing(v) else float(v) for v in cells], np.float64)
    return None


def _categories(values: NDArray[Any], name: str) -> tuple[str, ...] | None:
    """Sorted categories of a column, or ``None`` for a numeric one."""
    if _numeric(values, name) is not None:
        return None
    return tuple(sorted({str(u) for u in factorize(values)[0]}))


def _codes(values: NDArray[Any], categories: tuple[str, ...], unknown: Unknown, name: str) -> Ints:
    """Category of each value; ``-1`` if missing or ignored, ``len(categories)`` if unknown."""
    uniques, codes = factorize(values)
    index = {c: i for i, c in enumerate(categories)}
    new = [str(u) for u in uniques if str(u) not in index]
    if new and unknown == "error":
        raise SchemaError(
            f"{name!r} has values that were not in the training log: {sorted(new)[:5]}. Pass "
            "unknown='ignore' or unknown='indicator' to accept them"
        )
    other = len(categories) if unknown == "indicator" else -1
    remap = np.array([*(index.get(str(u), other) for u in uniques), -1], dtype=np.int64)
    return remap[codes]


def _activity_codes(log: EventLog, vocabulary: tuple[str, ...], unknown: Unknown) -> Ints:
    codes = activity_codes_in(log, vocabulary)
    new = codes == len(vocabulary)
    if unknown == "error" and new.any():
        labels = sorted(set(log.activities) - set(vocabulary))
        raise SchemaError(
            f"activities that were not in the training log: {labels[:5]}. Pass "
            "unknown='ignore' or unknown='indicator' to accept them"
        )
    if unknown == "ignore":
        codes[new] = -1
    return codes


def _labels(categories: tuple[str, ...], unknown: Unknown) -> tuple[str, ...]:
    return (*categories, UNKNOWN) if unknown == "indicator" else categories


def _event_column(
    log: EventLog, name: str, categories: tuple[str, ...] | None, unknown: Unknown
) -> NDArray[Any]:
    """Codes of a categorical column, or floats of a numeric one, as it was in training."""
    values = log[name]
    if categories is not None:
        return _codes(values, categories, unknown, name)
    return _as_trained_numeric(values, name)


def _as_trained_numeric(values: NDArray[Any], name: str) -> Floats:
    numbers = _numeric(values, name)
    if numbers is None:
        if any(not is_missing(v) for v in values.tolist()):
            raise SchemaError(f"{name!r} was numeric in the training log and is not any more")
        numbers = np.full(values.shape[0], np.nan)
    return numbers


def _one_hot(codes: Ints, width: int) -> Floats:
    out = np.zeros((codes.shape[0], width))
    rows = np.flatnonzero(codes >= 0)
    out[rows, codes[rows]] = 1.0
    return out


def _running_counts(view: View, codes: Ints, width: int) -> Floats:
    """How often each code (``-1``: skip) occurred in each prefix."""
    log, marked = view.log, np.flatnonzero(codes >= 0)
    if view.whole:
        keys = log.case_index[marked] * width + codes[marked]
        return (
            np.bincount(keys, minlength=log.n_cases * width)[: log.n_cases * width]
            .reshape(log.n_cases, width)
            .astype(np.float64)
        )
    out = np.zeros((log.n_events, width))
    out[marked, codes[marked]] = 1.0
    for index in layers(log):
        out[index] += out[index - 1]
    return out


# ---------------------------------------------------------------------- encoders


@dataclass(frozen=True, eq=False, repr=False)
class LastState(Encoder):
    """The last ``k`` activities, one-hot.

    Features are named ``activity[-1]=pay`` (the latest), ``activity[-2]=pay`` and so on.
    All columns of a step are zero where the prefix is shorter.

    Parameters
    ----------
    k
        Number of activities to remember.
    unknown
        Activities that were not in the training log: ``"ignore"`` gives all zeros,
        ``"indicator"`` adds one ``<unknown>`` column per step, ``"error"`` raises.

    Examples
    --------
    >>> import intarsia as ia
    >>> f = ia.predict.LastState(k=2).fit_transform(ia.EventLog.from_text("ab"))
    >>> f.names
    ('activity[-1]=a', 'activity[-1]=b', 'activity[-2]=a', 'activity[-2]=b')
    >>> f.X
    array([[1., 0., 0., 0.],
           [0., 1., 1., 0.]])
    """

    k: int = 1
    unknown: Unknown = "ignore"

    def __post_init__(self) -> None:
        check_int(self.k, "k")
        _check_unknown(self.unknown)

    def _learn(self, log: EventLog) -> dict[str, Any]:
        labels = _labels(log.activities, self.unknown)
        names = tuple(f"activity[-{j}]={a}" for j in range(1, self.k + 1) for a in labels)
        return {"names": names, "activities": log.activities}

    def _apply(self, view: View) -> NDArray[Any]:
        state = self._need()
        width = len(_labels(state["activities"], self.unknown))
        codes = _activity_codes(view.log, state["activities"], self.unknown)
        return _spread(view.last(self.k), [(codes, width)])


def _spread(index: Ints, columns: list[tuple[NDArray[Any], int]], fill: float = 0.0) -> Floats:
    """Lay out the columns of the events in ``index`` step by step, side by side.

    ``columns`` holds ``(codes, width)`` for a one-hot column, ``(values, 0)`` for a number.
    """
    n, steps = index.shape
    out = np.zeros((n, steps * sum(max(width, int(c.dtype.kind == "f")) for c, width in columns)))
    at = 0
    for j in range(steps):
        rows = np.flatnonzero(index[:, j] >= 0)
        events = index[rows, j]
        for column, width in columns:
            here = column[events]
            if column.dtype.kind == "f":
                out[:, at] = fill
                out[rows, at] = np.where(np.isnan(here), fill, here)
                at += 1
            else:
                known = here >= 0
                out[rows[known], at + here[known]] = 1.0
                at += width
    return out


@dataclass(frozen=True, eq=False, repr=False)
class Bag(Encoder):
    """How often each activity occurred so far, whatever the order.

    Features are named ``count(pay)``, or ``has(pay)`` with ``binary=True``.

    Parameters
    ----------
    binary
        Only record whether the activity occurred.
    unknown
        As in :class:`LastState`.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.predict.Bag().fit_transform(ia.EventLog.from_text("aba")).X
    array([[1., 0.],
           [1., 1.],
           [2., 1.]])
    """

    binary: bool = False
    unknown: Unknown = "ignore"

    def __post_init__(self) -> None:
        _check_unknown(self.unknown)

    def _learn(self, log: EventLog) -> dict[str, Any]:
        word = "has" if self.binary else "count"
        names = tuple(f"{word}({a})" for a in _labels(log.activities, self.unknown))
        units = {} if self.binary else dict.fromkeys(names, COUNT)
        return {"names": names, "activities": log.activities, "units": units}

    def _apply(self, view: View) -> NDArray[Any]:
        codes = _activity_codes(view.log, self._need()["activities"], self.unknown)
        counts = _running_counts(view, codes, len(self.names))
        return np.minimum(counts, 1.0) if self.binary else counts


@dataclass(frozen=True, eq=False, repr=False)
class NGrams(Encoder):
    """How often each run of ``n`` consecutive activities occurred so far.

    Features are named ``ngram(view → pay)``. Runs that were not in the training log are
    always ignored: with a long ``n`` almost every test case has some.

    Parameters
    ----------
    n
        Length of the runs. ``Bag() + NGrams(n=2)`` combines lengths.
    min_count
        Leave out runs that occur less often in the training log.

    Examples
    --------
    >>> import intarsia as ia
    >>> f = ia.predict.NGrams(n=2).fit_transform(ia.EventLog.from_text("abab"))
    >>> f.names, f.X[-1]
    (('ngram(a → b)', 'ngram(b → a)'), array([2., 1.]))
    """

    n: int = 2
    min_count: int = 1

    def __post_init__(self) -> None:
        check_int(self.n, "n")
        check_int(self.min_count, "min_count")

    def _columns(self, log: EventLog, vocabulary: tuple[str, ...]) -> tuple[Ints, list[Ints]]:
        """The events at which a run ends, and the codes of the run (first activity first)."""
        ends = np.flatnonzero(log.positions >= self.n - 1)
        codes = activity_codes_in(log, vocabulary)
        return ends, [codes[ends - j] for j in range(self.n - 1, -1, -1)]

    def _learn(self, log: EventLog) -> dict[str, Any]:
        ends, columns = self._columns(log, log.activities)
        tables, ids = learn_keys(columns, log.n_activities + 1)
        counts = np.bincount(ids)
        examples = np.zeros(counts.shape[0], dtype=np.int64)
        examples[ids] = np.arange(ends.shape[0])
        kept = np.flatnonzero(counts >= self.min_count)
        column = np.full(counts.shape[0] + 1, -1, dtype=np.int64)  # last entry: unseen
        column[kept] = np.arange(kept.shape[0])
        runs = zip(*(c[examples[kept]].tolist() for c in columns), strict=True)
        names = tuple(f"ngram({' → '.join(log.activities[c] for c in run)})" for run in runs)
        return {
            "names": names,
            "units": dict.fromkeys(names, COUNT),
            "activities": log.activities,
            "tables": tables,
            "column": column,
        }

    def _apply(self, view: View) -> NDArray[Any]:
        state = self._need()
        ends, columns = self._columns(view.log, state["activities"])
        grams = np.full(view.log.n_events, -1, dtype=np.int64)
        found = look_up(columns, len(state["activities"]) + 1, state["tables"])
        grams[ends] = state["column"][found]
        return _running_counts(view, grams, len(self.names))


@dataclass(frozen=True, eq=False, repr=False)
class Aggregate(Encoder):
    """Summaries of the prefix: counts, times, and statistics of event attributes.

    Features, in this order:

    * ``length``, the number of events, and ``count(<activity>)`` per activity;
    * with timestamps ``elapsed`` (seconds since the case began), ``since_previous``
      (seconds since the previous event, 0 for the first), ``hour`` (0 to 23, UTC) and
      ``weekday`` (0 is Monday) of the latest event;
    * per numeric column ``mean(cost)``, ``min(cost)``, ``max(cost)``, ``sum(cost)``,
      ``std(cost)`` (population) and ``cost[-1]``, the value of the latest event;
    * per categorical column its latest value, one-hot: ``resource[-1]=Hana``.

    Parameters
    ----------
    activities
        Whether to count activities.
    time
        Whether to add the time features; ``None`` means "if the training log has
        timestamps".
    numeric, categorical
        Event columns to use. **None is used unless named**, because a column may hold
        something computed from the whole case, such as the ``remaining`` column of
        :func:`intarsia.prep.enrich`.
    statistics
        Which of ``"mean"``, ``"min"``, ``"max"``, ``"sum"``, ``"std"``, ``"last"`` to
        compute. Missing values are skipped.
    fill
        Value of a statistic when the prefix has no value yet.
    unknown
        As in :class:`LastState`, for activities and categorical columns.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("aab", start="2024-01-01 09:00", step="90min")
    >>> f = ia.predict.Aggregate().fit_transform(log)
    >>> f.names
    ('length', 'count(a)', 'count(b)', 'elapsed', 'since_previous', 'hour', 'weekday')
    >>> f.X[2]
    array([3.00e+00, 2.00e+00, 1.00e+00, 1.08e+04, 5.40e+03, 1.20e+01,
           0.00e+00])
    """

    activities: bool = True
    time: bool | None = None
    numeric: str | Iterable[str] = ()
    categorical: str | Iterable[str] = ()
    statistics: str | Iterable[str] = STATISTICS
    fill: float = 0.0
    unknown: Unknown = "ignore"

    def __post_init__(self) -> None:
        _check_unknown(self.unknown)
        for option in ("numeric", "categorical", "statistics"):
            object.__setattr__(self, option, _as_names(getattr(self, option), option))
        for statistic in self.statistics:
            check_choice(statistic, STATISTICS, "statistics")

    def _learn(self, log: EventLog) -> dict[str, Any]:
        timed = log.has_timestamps if self.time is None else self.time
        if timed:
            log.roles.require("timestamp", needed_for="Aggregate(time=True)")
        names = ["length"]
        if self.activities:
            names += [f"count({a})" for a in _labels(log.activities, self.unknown)]
        units = dict.fromkeys(names, COUNT)
        if timed:
            names += ["elapsed", "since_previous", "hour", "weekday"]
            units |= _TIME_UNITS
        for column in self.numeric:
            _numeric_or_raise(log, column)
            names += [f"{column}[-1]" if s == "last" else f"{s}({column})" for s in self.statistics]
        categories = []
        for column in self.categorical:
            _numeric(log[column], column)  # rejects times
            found = tuple(sorted({str(u) for u in factorize(log[column])[0]}))
            categories.append(found)
            names += [f"{column}[-1]={c}" for c in _labels(found, self.unknown)]
        return {
            "names": tuple(names),
            "units": units,
            "activities": log.activities,
            "timed": timed,
            "categories": tuple(categories),
        }

    def _apply(self, view: View) -> NDArray[Any]:
        state, log, ends = self._need(), view.log, view.ends
        blocks: list[Floats] = [view.lengths.astype(np.float64)[:, None]]
        if self.activities:
            codes = _activity_codes(log, state["activities"], self.unknown)
            width = len(_labels(state["activities"], self.unknown))
            blocks.append(_running_counts(view, codes, width))
        if state["timed"]:
            ns = ts_ns(log, "Aggregate(), which was fitted with timestamps,")
            hours = ns[ends] // 3_600_000_000_000
            times = (
                elapsed_seconds(log, "Aggregate()")[ends],
                since_previous_seconds(log, "Aggregate()")[ends],
                (hours % 24).astype(np.float64),
                ((hours // 24 + 3) % 7).astype(np.float64),  # 1970-01-01 was a Thursday
            )
            blocks.append(np.stack(times, axis=1))
        for column in self.numeric:
            values = _numeric_or_raise(log, column)
            blocks.append(self._summaries(log, values)[ends])
        for column, categories in zip(self.categorical, state["categories"], strict=True):
            codes = _codes(log[column], categories, self.unknown, column)
            blocks.append(_one_hot(codes[ends], len(_labels(categories, self.unknown))))
        return np.concatenate(blocks, axis=1)

    def _summaries(self, log: EventLog, values: Floats) -> Floats:
        count, mean, squares = running_moments(log, values)
        found = {}
        for statistic in self.statistics:
            if statistic == "mean":
                column = mean
            elif statistic == "std":
                column = np.sqrt(squares / np.maximum(count, 1))
            elif statistic == "sum":
                column = running(log, np.add, np.where(np.isnan(values), 0.0, values))
            elif statistic == "min":
                column = running(log, np.fmin, values)
            elif statistic == "max":
                column = running(log, np.fmax, values)
            else:
                column = np.where(np.isnan(values), self.fill, values)
            found[statistic] = (
                column if statistic == "last" else np.where(count > 0, column, self.fill)
            )
        if not found:
            return np.empty((values.shape[0], 0))
        return np.stack(list(found.values()), axis=1)


def _numeric_or_raise(log: EventLog, column: str) -> Floats:
    numbers = _numeric(log[column], column)
    if numbers is None:
        if any(not is_missing(v) for v in log[column].tolist()):
            raise SchemaError(
                f"column {column!r} is not numeric; list it under categorical=... instead"
            )
        numbers = np.full(log.n_events, np.nan)
    return numbers


@dataclass(frozen=True, eq=False, repr=False)
class IndexBased(Encoder):
    """What happened at each position: first event, second event, and so on.

    Features are named ``activity[0]=view``, ``activity[1]=view``, ... Positions the prefix
    has not reached are all zero. The number of columns is ``length`` times the number of
    activities, so set ``length`` for logs with long cases.

    Parameters
    ----------
    length
        Number of positions; later events are ignored. ``None`` takes the longest prefix of
        the training log.
    columns
        Further event columns: numeric ones as they are (``cost[0]``), others one-hot
        (``resource[0]=Hana``).
    fill
        Value of a numeric column where it is missing or not reached.
    unknown
        As in :class:`LastState`.

    Examples
    --------
    >>> import intarsia as ia
    >>> f = ia.predict.IndexBased(length=2).fit_transform(ia.EventLog.from_text("abb"))
    >>> f.names
    ('activity[0]=a', 'activity[0]=b', 'activity[1]=a', 'activity[1]=b')
    >>> f.X
    array([[1., 0., 0., 0.],
           [1., 0., 0., 1.],
           [1., 0., 0., 1.]])
    """

    length: int | None = None
    columns: str | Iterable[str] = ()
    fill: float = 0.0
    unknown: Unknown = "ignore"

    def __post_init__(self) -> None:
        check_int(self.length, "length", optional=True)
        _check_unknown(self.unknown)
        object.__setattr__(self, "columns", _as_names(self.columns, "columns"))

    def _learn(self, log: EventLog) -> dict[str, Any]:
        length = self.length or _longest(log)
        categories = tuple(_categories(log[c], c) for c in self.columns)
        names = []
        for p in range(length):
            names += [f"activity[{p}]={a}" for a in _labels(log.activities, self.unknown)]
            for column, found in zip(self.columns, categories, strict=True):
                if found is None:
                    names.append(f"{column}[{p}]")
                else:
                    names += [f"{column}[{p}]={c}" for c in _labels(found, self.unknown)]
        return {
            "names": tuple(names),
            "activities": log.activities,
            "categories": categories,
            "length": length,
        }

    def _apply(self, view: View) -> NDArray[Any]:
        state, log = self._need(), view.log
        activities = state["activities"]
        columns = [
            (
                _activity_codes(log, activities, self.unknown),
                len(_labels(activities, self.unknown)),
            )
        ]
        for column, found in zip(self.columns, state["categories"], strict=True):
            values = _event_column(log, column, found, self.unknown)
            columns.append((values, 0 if found is None else len(_labels(found, self.unknown))))
        return _spread(view.first(state["length"]), columns, self.fill)


def _longest(log: EventLog) -> int:
    return int(np.max(log.case_lengths)) if log.n_cases else 1


@dataclass(frozen=True, eq=False, repr=False)
class Sequence(Encoder):
    """A tensor ``(prefixes, steps, channels)`` for recurrent networks and transformers.

    The channel ``activity`` holds integer codes: 0 is padding, 1 is a label that was not
    in the training log, and 2, 3, ... are the entries of :attr:`vocabulary`. Prefixes
    longer than ``length`` keep their latest events.

    Parameters
    ----------
    length
        Number of steps; ``None`` takes the longest prefix of the training log.
    pad
        Side of the padding. ``"left"`` puts the latest event last for every prefix.
    time
        Add the channels ``elapsed`` and ``since_previous`` (seconds).
    columns
        Event columns to add as channels: numeric ones as they are, others as codes with
        the same convention (a missing value counts as unknown).

    Notes
    -----
    The tensor is ``int64`` if all channels are codes and ``float64`` otherwise. This
    encoder cannot be combined with others.

    Examples
    --------
    >>> import intarsia as ia
    >>> f = ia.predict.Sequence().fit_transform(ia.EventLog.from_text("abc"))
    >>> f.X[:, :, 0]
    array([[0, 0, 2],
           [0, 2, 3],
           [2, 3, 4]])
    >>> f.encoder.vocabulary
    {'activity': ('a', 'b', 'c')}
    """

    length: int | None = None
    pad: Literal["left", "right"] = "left"
    time: bool = False
    columns: str | Iterable[str] = ()

    def __post_init__(self) -> None:
        check_int(self.length, "length", optional=True)
        check_choice(self.pad, ("left", "right"), "pad")
        object.__setattr__(self, "columns", _as_names(self.columns, "columns"))
        if "activity" in self.columns or (self.time and _TIME_UNITS.keys() & set(self.columns)):
            raise OptionError(f"columns={self.columns!r} clashes with a built-in channel name")

    @property
    def vocabulary(self) -> dict[str, tuple[str, ...]]:
        """Labels per channel of codes; code ``i + 2`` stands for entry ``i``."""
        state = self._need()
        found = zip(self.columns, state["categories"], strict=True)
        return {"activity": state["activities"], **{c: v for c, v in found if v is not None}}

    def _learn(self, log: EventLog) -> dict[str, Any]:
        if self.time:
            log.roles.require("timestamp", needed_for="Sequence(time=True)")
        times = ("elapsed", "since_previous") if self.time else ()
        return {
            "names": ("activity", *times, *self.columns),
            "units": _TIME_UNITS if self.time else {},
            "activities": log.activities,
            "categories": tuple(_categories(log[c], c) for c in self.columns),
            "length": self.length or _longest(log),
        }

    def _apply(self, view: View) -> NDArray[Any]:
        state, log = self._need(), view.log
        channels: list[NDArray[Any]] = [
            _sequence_codes(
                _activity_codes(log, state["activities"], "indicator"), len(state["activities"])
            )
        ]
        if self.time:
            channels.append(elapsed_seconds(log, "Sequence(time=True)"))
            channels.append(since_previous_seconds(log, "Sequence(time=True)"))
        for column, found in zip(self.columns, state["categories"], strict=True):
            values = _event_column(log, column, found, "indicator")
            if found is None:
                channels.append(np.where(np.isnan(values), 0.0, values))
            else:
                channels.append(_sequence_codes(values, len(found)))
        length = state["length"]
        index = view.last(length)[:, ::-1]
        if self.pad == "right":
            shift = np.maximum(length - view.lengths, 0)[:, None]
            source = np.arange(length, dtype=np.int64) + shift
            index = np.where(
                source < length,
                np.take_along_axis(index, np.minimum(source, length - 1), axis=1),
                -1,
            )
        whole_numbers = all(c.dtype.kind == "i" for c in channels)
        out = np.zeros(
            (view.n, length, len(channels)), dtype=np.int64 if whole_numbers else np.float64
        )
        if view.n:
            for j, channel in enumerate(channels):
                out[:, :, j] = np.where(index >= 0, channel[index], 0)
        return out


def _sequence_codes(codes: Ints, n: int) -> Ints:
    known = (codes >= 0) & (codes < n)
    return np.where(known, codes + 2, 1)


@dataclass(frozen=True, eq=False, repr=False)
class CaseAttributes(Encoder):
    """Attributes of the case: numbers as they are (``amount``), others one-hot (``tier=gold``).

    Use only what is known **when the case starts**. An attribute filled in at the end, such
    as a final status, hands the model the answer, and nothing in the log can reveal that.

    Parameters
    ----------
    attributes
        Names of the case attributes.
    fill
        Value of a missing number.
    unknown
        As in :class:`LastState`.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_traces(["ab", "a"], case_attributes={"tier": ["gold", "free"]})
    >>> f = (ia.predict.LastState() + ia.predict.CaseAttributes("tier")).fit_transform(log)
    >>> f.names
    ('activity[-1]=a', 'activity[-1]=b', 'tier=free', 'tier=gold')
    """

    attributes: str | Iterable[str]
    fill: float = 0.0
    unknown: Unknown = "ignore"

    def __post_init__(self) -> None:
        _check_unknown(self.unknown)
        object.__setattr__(self, "attributes", _as_names(self.attributes, "attributes"))

    def _learn(self, log: EventLog) -> dict[str, Any]:
        names: list[str] = []
        categories = tuple(_categories(log.case_attr(a), a) for a in self.attributes)
        for attribute, found in zip(self.attributes, categories, strict=True):
            if found is None:
                names.append(attribute)
            else:
                names += [f"{attribute}={c}" for c in _labels(found, self.unknown)]
        return {"names": tuple(names), "categories": categories}

    def _apply(self, view: View) -> NDArray[Any]:
        blocks = [np.empty((view.n, 0))]
        owner = view.log.case_index[view.ends]
        for name, found in zip(self.attributes, self._need()["categories"], strict=True):
            values = view.log.case_attr(name)
            if found is None:
                numbers = _as_trained_numeric(values, name)
                numbers = np.where(np.isnan(numbers), self.fill, numbers)
                blocks.append(numbers[owner][:, None])
            else:
                codes = _codes(values, found, self.unknown, name)
                blocks.append(_one_hot(codes[owner], len(_labels(found, self.unknown))))
        return np.concatenate(blocks, axis=1)


@dataclass(frozen=True, eq=False, repr=False)
class Combined(Encoder):
    """Several encoders side by side; what ``a + b`` returns.

    A feature that two encoders share by name (``count(pay)`` of :class:`Bag` and
    :class:`Aggregate`) appears once, as the first of them computes it.

    Examples
    --------
    >>> import intarsia as ia
    >>> both = ia.predict.LastState() + ia.predict.Bag()
    >>> both
    LastState() + Bag()
    >>> both.fit(ia.EventLog.from_text("ab")).names
    ('activity[-1]=a', 'activity[-1]=b', 'count(a)', 'count(b)')
    """

    encoders: Iterable[Encoder]
    _separator: ClassVar[str] = " + "

    def __post_init__(self) -> None:
        flat: list[Encoder] = []
        for encoder in self.encoders:
            if not isinstance(encoder, Encoder):
                raise PieceError(f"Combined needs encoders, got {encoder!r}")
            if isinstance(encoder, Sequence):
                raise OptionError("Sequence makes a tensor and cannot be combined with others")
            flat += encoder.encoders if isinstance(encoder, Combined) else [encoder]
        if not flat:
            raise OptionError("Combined needs at least one encoder")
        object.__setattr__(self, "encoders", tuple(flat))

    def _learn(self, log: EventLog) -> dict[str, Any]:
        parts = tuple(encoder.fit(log) for encoder in self.encoders)
        names = [name for part in parts for name in part.names]
        first = {name: i for i, name in reversed(list(enumerate(names)))}
        kept = np.array(sorted(first.values()), dtype=np.int64)
        units: dict[str, str] = {}
        seen: set[str] = set()
        for part in parts:
            units |= {name: unit for name, unit in part.units.items() if name not in seen}
            seen.update(part.names)
        return {
            "names": tuple(names[i] for i in kept),
            "units": units,
            "parts": parts,
            "kept": kept,
        }

    def _apply(self, view: View) -> NDArray[Any]:
        state = self._need()
        X = np.concatenate([part._apply(view) for part in state["parts"]], axis=1)
        return X if len(state["kept"]) == X.shape[1] else X[:, state["kept"]]

    def __repr__(self) -> str:
        return self._separator.join(map(repr, self.encoders))


# ---------------------------------------------------------------------- encode()

METHODS: dict[str, type[Encoder]] = {
    "last_state": LastState,
    "bag": Bag,
    "ngrams": NGrams,
    "aggregate": Aggregate,
    "index": IndexBased,
    "sequence": Sequence,
}

EncoderLike: TypeAlias = str | Encoder | Iterable[str | Encoder]
"""A method name, an encoder, or several of either to put side by side."""


def as_encoder(spec: EncoderLike, /, **options: Any) -> Encoder:
    """Turn a method name, an encoder or a list of them into one encoder."""
    if isinstance(spec, str):
        check_choice(spec, METHODS, "method")
        try:
            return METHODS[spec](**options)
        except TypeError as exc:
            raise PieceError(f"encoding {spec!r}: {exc}") from None
    if options:
        raise OptionError(
            f"the options {list(options)} need a single method name; configure encoder objects "
            "directly, e.g. LastState(k=3) + Bag()"
        )
    if isinstance(spec, Encoder):
        return spec
    if not isinstance(spec, Iterable):
        raise PieceError(f"an encoding is a name, an encoder or a list of them, got {spec!r}")
    parts = [as_encoder(part) for part in spec]
    return parts[0] if len(parts) == 1 else Combined(parts)


@piece
def encode(
    log: EventLog,
    /,
    *,
    method: EncoderLike = "aggregate",
    encoder: Encoder | None = None,
    case_attributes: str | Iterable[str] = (),
    **options: Any,
) -> Features:
    """Turn prefixes into a numeric matrix.

    Parameters
    ----------
    method
        ``"last_state"`` (:class:`LastState`), ``"bag"`` (:class:`Bag`), ``"ngrams"``
        (:class:`NGrams`), ``"aggregate"`` (:class:`Aggregate`), ``"index"``
        (:class:`IndexBased`) or ``"sequence"`` (:class:`Sequence`); an encoder object; or
        a list of these, placed side by side. It is fitted to ``log``.
    encoder
        A *fitted* encoder to apply instead: ``encode(test, encoder=train.encoder)`` gives
        the test data the columns of the training data.
    case_attributes
        Case attributes to add (see :class:`CaseAttributes`).
    **options
        Options of the chosen method, e.g. ``method="last_state", k=3``.

    Returns
    -------
    Features
        One row per event of a plain log, for the prefix that ends with it, or one row per
        case of a prefix log. The label functions follow the same order.

    Examples
    --------
    >>> import intarsia as ia
    >>> train = ia.EventLog.from_text("abc, ac")
    >>> features = ia.predict.encode(train, method="last_state", k=2)
    >>> features
    Features(5 prefixes × 6 features · LastState(k=2))
    >>> test = ia.EventLog.from_text("axc")
    >>> ia.predict.encode(test, encoder=features.encoder).names == features.names
    True
    """
    if encoder is not None:
        if options or case_attributes or method != "aggregate":
            raise OptionError("encoder= brings its own options; do not combine it with others")
        if not isinstance(encoder, Encoder) or not encoder.is_fitted:
            raise PieceError(
                f"encoder= takes a fitted encoder such as features.encoder, got {encoder!r}. "
                "To fit one to this log, pass it as method="
            )
        return encoder.transform(log)
    chosen = as_encoder(method, **options)
    extra = _as_names(case_attributes, "case_attributes")
    if extra:
        chosen = chosen + CaseAttributes(extra)
    return chosen.fit_transform(log)
