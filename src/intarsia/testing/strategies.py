"""Hypothesis strategies for property-based tests of code built on intarsia.

Needs the ``hypothesis`` package (a development dependency, not a runtime one)::

    from hypothesis import given
    from intarsia.testing import strategies as ist


    @given(ist.event_logs())
    def test_something(log): ...
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from intarsia.core._optional import import_optional
from intarsia.core.log import EventLog
from intarsia.core.options import check_range
from intarsia.models.tree import ProcessTree, loop, par, seq, tau, xor

if TYPE_CHECKING:
    from hypothesis.strategies import SearchStrategy

__all__ = ["DEFAULT_ACTIVITIES", "event_logs", "process_trees", "traces"]

DEFAULT_ACTIVITIES: tuple[str, ...] = ("a", "b", "c", "d", "e")
"""Activity alphabet used by the strategies unless told otherwise."""


def _st() -> Any:
    return import_optional(
        "hypothesis.strategies", purpose="intarsia.testing.strategies (property-based testing)"
    )


def traces(
    *,
    activities: Sequence[str] = DEFAULT_ACTIVITIES,
    min_length: int = 1,
    max_length: int = 8,
) -> SearchStrategy[tuple[str, ...]]:
    """Strategy for one trace: a tuple of activity labels drawn from ``activities``."""
    st = _st()
    strategy: SearchStrategy[tuple[str, ...]] = st.lists(
        st.sampled_from(list(activities)), min_size=min_length, max_size=max_length
    ).map(tuple)
    return strategy


def event_logs(
    *,
    activities: Sequence[str] = DEFAULT_ACTIVITIES,
    min_cases: int = 0,
    max_cases: int = 8,
    min_length: int = 1,
    max_length: int = 8,
    timestamps: bool | None = None,
    attributes: bool = False,
) -> SearchStrategy[EventLog]:
    """Strategy for small event logs.

    Parameters
    ----------
    activities
        Alphabet to draw activity labels from.
    min_cases, max_cases
        Bounds on the number of cases (``min_cases=0`` includes the empty log).
    min_length, max_length
        Bounds on the number of events per case (at least 1).
    timestamps
        ``True``: logs have timestamps (non-decreasing inside a case, ties possible);
        ``False``: order-only logs; ``None``: either.
    attributes
        Also generate an integer event column ``"amount"`` and a case attribute
        ``"segment"``.

    Returns
    -------
    SearchStrategy[EventLog]
        Logs with integer case ids ``0..n-1`` and columns ``case_id``, ``activity`` and,
        when present, ``timestamp``.
    """
    st = _st()
    # every case has at least one event; the other sizes are checked by Hypothesis itself
    check_range(min_length, "min_length", low=1, integer=True, where="event_logs()")

    @st.composite  # type: ignore[untyped-decorator]
    def build(draw: Any) -> EventLog:
        drawn = draw(
            st.lists(
                traces(activities=activities, min_length=min_length, max_length=max_length),
                min_size=min_cases,
                max_size=max_cases,
            )
        )
        with_time = draw(st.booleans()) if timestamps is None else timestamps
        lengths = [len(t) for t in drawn]
        total = sum(lengths)
        data: dict[str, Any] = {
            "case_id": np.repeat(np.arange(len(drawn), dtype=np.int64), lengths),
            "activity": [label for trace in drawn for label in trace],
        }
        if with_time:
            base = np.datetime64("2024-01-01T00:00:00", "ns")
            gaps = draw(
                st.lists(st.integers(min_value=0, max_value=86_400), min_size=total, max_size=total)
            )
            starts = draw(
                st.lists(
                    st.integers(min_value=0, max_value=30 * 86_400),
                    min_size=len(drawn),
                    max_size=len(drawn),
                )
            )
            seconds = np.empty(total, dtype=np.int64)
            at = 0
            for start, length in zip(starts, lengths, strict=True):
                seconds[at : at + length] = start + np.cumsum(gaps[at : at + length])
                at += length
            data["timestamp"] = base + seconds.astype("timedelta64[s]")
        lifted: list[str] = []
        if attributes:
            data["amount"] = np.array(
                draw(
                    st.lists(
                        st.integers(min_value=0, max_value=1000), min_size=total, max_size=total
                    )
                ),
                dtype=np.int64,
            )
            segments = draw(
                st.lists(st.sampled_from(["x", "y"]), min_size=len(drawn), max_size=len(drawn))
            )
            data["segment"] = np.repeat(np.array(segments, dtype="<U1"), lengths)
            lifted = ["segment"]
        return EventLog.from_columns(
            data,
            case="case_id",
            activity="activity",
            timestamp="timestamp" if with_time else None,
            start_timestamp=None,
            resource=None,
            case_attributes=lifted,
        )

    strategy: SearchStrategy[EventLog] = build()
    return strategy


def process_trees(
    *,
    activities: Sequence[str] = DEFAULT_ACTIVITIES,
    max_leaves: int = 6,
    allow_tau: bool = True,
    allow_loops: bool = True,
) -> SearchStrategy[ProcessTree]:
    """Strategy for small process trees over ``activities``.

    Parameters
    ----------
    activities
        Alphabet for the leaves (labels may repeat inside a tree).
    max_leaves
        Upper bound on the number of leaves.
    allow_tau, allow_loops
        Whether silent leaves and loop operators may appear.
    """
    st = _st()
    leaf = st.sampled_from(list(activities)).map(ProcessTree.leaf)
    if allow_tau:
        leaf = st.one_of(leaf, leaf, leaf, st.just(tau()))

    def extend(children: Any) -> Any:
        groups = st.lists(children, min_size=2, max_size=3)
        options = [
            groups.map(lambda c: seq(*c)),
            groups.map(lambda c: xor(*c)),
            groups.map(lambda c: par(*c)),
        ]
        if allow_loops:
            options.append(st.tuples(children, children).map(lambda c: loop(c[0], c[1])))
        return st.one_of(*options)

    strategy: SearchStrategy[ProcessTree] = st.recursive(leaf, extend, max_leaves=max_leaves)
    return strategy
