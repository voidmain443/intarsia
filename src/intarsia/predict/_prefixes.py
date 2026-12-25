"""Prefix logs, and the view of a log as a set of prefixes that everything else uses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    EmptyLogError,
    EventLog,
    PieceError,
    SchemaError,
    check_choice,
    check_range,
    piece,
)
from intarsia.predict._params import check_int

__all__ = [
    "CENSORED",
    "ORIGINAL_CASE",
    "PREFIX_LENGTH",
    "View",
    "is_prefix_log",
    "prefixes",
    "temporal_folds",
    "temporal_split",
    "view_of",
]

Ints: TypeAlias = NDArray[np.int64]
Floats: TypeAlias = NDArray[np.float64]

ORIGINAL_CASE = "original_case"
"""Case attribute of a prefix log: the id of the case a prefix was taken from."""
PREFIX_LENGTH = "prefix_length"
"""Case attribute of a prefix log: the number of events in the prefix."""
CENSORED = "case_censored"
"""Case attribute set by :func:`temporal_split`: the end of the case was cut off."""

Overlap: TypeAlias = Literal["cut", "drop", "keep"]


@piece
def prefixes(
    log: EventLog, /, *, min_length: int = 1, max_length: int | None = None, every: int = 1
) -> EventLog:
    """Build the prefix log: one case for every moment of every case.

    A case with events ``a, b, c`` becomes the three cases ``a``, ``a, b`` and ``a, b, c``:
    what an observer had seen after each event.

    Parameters
    ----------
    min_length, max_length
        Shortest and longest prefix to make; ``max_length=None`` goes up to the whole case.
    every
        Keep only the lengths ``min_length``, ``min_length + every``, ...

    Returns
    -------
    EventLog
        Cases are numbered ``0, 1, 2, ...``, ordered by original case and then by length.
        The case attributes ``original_case`` and ``prefix_length`` say where each comes
        from; all other columns and case attributes are kept.

    Raises
    ------
    SchemaError
        If the log is already a prefix log or uses one of the two names.

    Notes
    -----
    The size grows with the *square* of the case length. Encoders and models do not need
    a prefix log: given a plain log they treat every event as the end of a prefix, with
    the same result and without the copies. Build one to look at prefixes, or to choose
    which ones to use.

    Case attributes are copied as they are. One that was only known at the end of the case
    (a final status, a total) tells the future.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc, xy")
    >>> made = ia.predict.prefixes(log)
    >>> made.to_traces()
    [('a',), ('a', 'b'), ('a', 'b', 'c'), ('x',), ('x', 'y')]
    >>> made.case_attr("original_case"), made.case_attr("prefix_length")
    (array([0, 0, 0, 1, 1]), array([1, 2, 3, 1, 2]))
    >>> ia.predict.prefixes(log, min_length=2, max_length=2).to_traces()
    [('a', 'b'), ('x', 'y')]
    """
    check_int(min_length, "min_length")
    check_int(max_length, "max_length", optional=True)
    check_int(every, "every")
    for name in (ORIGINAL_CASE, PREFIX_LENGTH):
        if name in log.columns or name in log.case_columns:
            raise SchemaError(
                f"the log already has a column {name!r}. If it is a prefix log, start from the "
                f"original log; otherwise drop it first with log.drop_columns({name!r})"
            )
    lengths = log.positions + 1
    keep = (lengths >= min_length) & ((lengths - min_length) % every == 0)
    if max_length is not None:
        keep &= lengths <= max_length
    owner, lengths = log.case_index[keep], lengths[keep]
    ids = log.case_ids[owner]
    if max_length is not None and log.n_events:
        # Every case keeps its first event, so case ordinals stay valid.
        log = log.filter_events(log.positions < max_length)
    out = log.take_cases(owner, reindex=True)
    if out.n_events:
        out = out.filter_events(out.positions < lengths[out.case_index])
    return out.with_case_attr(ORIGINAL_CASE, ids).with_case_attr(PREFIX_LENGTH, lengths)


def is_prefix_log(log: EventLog) -> bool:
    """Whether the log came out of :func:`prefixes`."""
    return ORIGINAL_CASE in log.case_columns and PREFIX_LENGTH in log.case_columns


@dataclass(frozen=True)
class View:
    """The prefixes a log stands for, without materializing them.

    Prefix ``i`` consists of the events ``starts[i] .. ends[i]`` of ``log``. A plain log
    stands for all its prefixes, a prefix log for its cases.
    """

    log: EventLog
    starts: Ints
    ends: Ints
    case_ids: NDArray[Any]
    whole: bool  # the prefixes are exactly the cases of the log

    @property
    def n(self) -> int:
        return int(self.ends.shape[0])

    @property
    def lengths(self) -> Ints:
        return self.ends - self.starts + 1

    def last(self, k: int) -> Ints:
        """Event indices of the last ``k`` events, latest first; ``-1`` where there is none."""
        index = self.ends[:, None] - np.arange(k, dtype=np.int64)
        index[index < self.starts[:, None]] = -1
        return index

    def first(self, k: int) -> Ints:
        """Event indices of the first ``k`` events; ``-1`` where there is none."""
        index = self.starts[:, None] + np.arange(k, dtype=np.int64)
        index[index > self.ends[:, None]] = -1
        return index


def view_of(log: EventLog) -> View:
    if not isinstance(log, EventLog):
        raise PieceError(f"expected an EventLog, got {type(log).__name__}")
    if is_prefix_log(log):
        if not np.array_equal(log.case_attr(PREFIX_LENGTH), log.case_lengths):
            raise SchemaError(
                "the events of this prefix log were changed after prefixes(): its "
                f"{PREFIX_LENGTH!r} no longer matches. Transform the log first, then call "
                "prefixes()"
            )
        starts, ends = log.offsets[:-1], log.offsets[1:] - 1
        return View(log, starts, ends, log.case_attr(ORIGINAL_CASE), True)
    starts = log.offsets[:-1][log.case_index]
    ends = np.arange(log.n_events, dtype=np.int64)
    return View(log, starts, ends, log.case_ids[log.case_index], False)


# ---------------------------------------------------------------------- splits


def _starts(log: EventLog, needed_for: str) -> NDArray[np.datetime64]:
    column = log.roles.require("timestamp", needed_for=needed_for)
    if is_prefix_log(log):
        raise SchemaError(
            f"{needed_for} got a prefix log, and prefixes of one case could land on both "
            "sides. Split the original log first, then call prefixes() on each part"
        )
    started: NDArray[np.datetime64] = log[column][log.offsets[:-1]]
    return started


def _divide(
    log: EventLog, train: NDArray[np.intp], test: NDArray[np.intp], overlap: Overlap
) -> tuple[EventLog, EventLog]:
    begins = np.min(log.timestamps[log.offsets[:-1]][test])
    held_out, past = log.take_cases(test), log.take_cases(train)
    if overlap == "keep":
        return past, held_out
    late = past.timestamps[past.offsets[1:] - 1] > begins
    if overlap == "drop":
        return past.filter_cases(~late), held_out
    past = past.with_case_attr(CENSORED, late)
    return past.filter_events(past.timestamps <= begins), held_out


def _check_overlap(overlap: str) -> None:
    check_choice(overlap, ("cut", "drop", "keep"), "overlap")


@piece
def temporal_split(
    log: EventLog, /, *, test: float = 0.2, overlap: Overlap = "cut"
) -> tuple[EventLog, EventLog]:
    """Split a log so that the training part knows nothing of the test period.

    The cases that started last form the test log. Training cases that were still running
    when the first test case started would carry information from the test period, so they
    are cut at that moment.

    Parameters
    ----------
    test
        Share of the cases that go to the test log. Both logs get at least one case.
    overlap
        What to do with training cases that are still running when the test period begins:

        * ``"cut"``: remove their later events and mark them with the case attribute
          ``case_censored``. The label functions of this package then give no label
          (``None`` or ``nan``) where the answer lies beyond the cut, instead of taking
          the cut for the end of the case.
        * ``"drop"``: remove these cases. The training log may become empty.
        * ``"keep"``: leave them whole. This leaks the test period into training.

    Returns
    -------
    tuple of EventLog
        ``(train, test)``.

    Raises
    ------
    MissingRoleError
        If the log is order-only.

    Notes
    -----
    Long cases are the ones most likely to be cut or dropped, so remaining times learned
    just before the split lean towards short cases. With ``"keep"`` they do not, but the
    evaluation is too optimistic. For splits by case without regard to overlap see
    ``intarsia.experiment.train_test_split`` and ``intarsia.experiment.kfold``.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abcd, ab, ab", start="2024-01-01", step="1d", case_step="1d")
    >>> train, test = ia.predict.temporal_split(log, test=0.3)
    >>> train.to_traces(), test.to_traces()
    ([('a', 'b', 'c'), ('a', 'b')], [('a', 'b')])
    >>> ia.predict.next_activity(train, end="END")
    array(['b', 'c', None, 'b', 'END'], dtype=object)
    """
    _check_overlap(overlap)
    check_range(test, "test", low=0, high=1, low_open=True, high_open=True)
    order = np.argsort(_starts(log, "temporal_split()"), kind="stable")
    if log.n_cases < 2:
        raise EmptyLogError(f"splitting needs at least two cases, the log has {log.n_cases}")
    n_test = min(max(round(test * log.n_cases), 1), log.n_cases - 1)
    return _divide(log, order[:-n_test], order[-n_test:], overlap)


@piece
def temporal_folds(
    log: EventLog, /, *, k: int = 5, overlap: Overlap = "cut"
) -> list[tuple[EventLog, EventLog]]:
    """Split a log into ``k`` folds that always train on the past and test on the future.

    The cases, ordered by start, are divided into ``k + 1`` blocks of (almost) equal size.
    Fold ``i`` trains on the first ``i`` blocks and tests on the next one.

    Parameters
    ----------
    k
        Number of folds.
    overlap
        As in :func:`temporal_split`.

    Returns
    -------
    list of tuple
        ``k`` pairs ``(train, test)`` with growing training logs.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("ab*8", start="2024-01-01")
    >>> [(train.n_cases, test.n_cases) for train, test in ia.predict.temporal_folds(log, k=3)]
    [(2, 2), (4, 2), (6, 2)]
    """
    _check_overlap(overlap)
    check_int(k, "k")
    order = np.argsort(_starts(log, "temporal_folds()"), kind="stable")
    if log.n_cases < k + 1:
        raise EmptyLogError(f"{k} folds need at least {k + 1} cases, the log has {log.n_cases}")
    blocks = np.array_split(order, k + 1)
    return [_divide(log, np.concatenate(blocks[:i]), blocks[i], overlap) for i in range(1, k + 1)]
