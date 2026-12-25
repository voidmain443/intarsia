"""Declarative rules: one-line checks an analyst states about every case.

A rule is a small immutable value. ``rule.holds(log)`` gives one boolean per case, and
:func:`check` evaluates several rules at once. Rules combine with ``&``, ``|`` and ``~``.

Examples
--------
>>> import intarsia as ia
>>> from intarsia.conform import rules as r
>>> log = ia.EventLog.from_text("abcd*3, acbd, abd, abcbd")
>>> result = r.check(log, rules=[r.always_before("d", "c"), r.exactly("b", 1), r.ends_with("d")])
>>> result.table()
rule                 cases  violations  share_violating
always_before(d, c)      6           1            16.7%
exactly(b, 1)            6           1            16.7%
ends_with(d)             6           0             0.0%
[3 rows × 4 columns]
>>> result.satisfied.tolist()
[True, True, True, True, False, False]
>>> (r.at_least("c", 1) | r.never_together("a", "d")).holds(log).tolist()
[True, True, True, True, False, True]
"""

from __future__ import annotations

import functools
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core._text import count_noun
from intarsia.core.checks import ignore_missing_activities, warn_missing_activities
from intarsia.core.errors import PieceError
from intarsia.core.log import EventLog
from intarsia.core.options import option_error
from intarsia.core.piece import piece
from intarsia.core.result import Result
from intarsia.core.table import COUNT, SHARE, Table
from intarsia.core.time import DurationLike, humanize_duration, parse_duration

__all__ = [
    "Rule",
    "RuleCheck",
    "all_of",
    "always_after",
    "always_before",
    "any_of",
    "at_least",
    "at_most",
    "check",
    "directly_follows",
    "ends_with",
    "eventually_follows",
    "exactly",
    "four_eyes",
    "never_follows",
    "never_together",
    "starts_with",
    "within",
]

Mask = NDArray[np.bool_]


def _positions(log: EventLog, activity: str) -> NDArray[np.int64]:
    """Indices of the events with ``activity`` (empty if the log has no such activity)."""
    if activity not in log.activities:
        return np.zeros(0, dtype=np.int64)
    found: NDArray[np.int64] = np.nonzero(log.activity_codes == log.code_of(activity))[0]
    return found.astype(np.int64)


def _first_last(log: EventLog, activity: str) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Per case the first and last event index of ``activity``; ``n_events`` / ``-1`` if absent."""
    at = _positions(log, activity)
    first = np.full(log.n_cases, log.n_events, dtype=np.int64)
    last = np.full(log.n_cases, -1, dtype=np.int64)
    if at.shape[0]:
        cases = log.case_index[at]
        last[cases] = at  # ascending indices: the last write wins
        first[cases[::-1]] = at[::-1]
    return first, last


def _count(log: EventLog, activity: str) -> NDArray[np.int64]:
    at = _positions(log, activity)
    return np.bincount(log.case_index[at], minlength=log.n_cases).astype(np.int64)


def _checked(holds: Any) -> Any:
    """Wrap a ``holds`` method: warn once about unknown activities, then evaluate."""
    if getattr(holds, "_checks_activities", False):
        return holds

    @functools.wraps(holds)
    def wrapper(self: Rule, log: EventLog, /) -> Mask:
        if log.n_cases:  # an empty log knows no activity at all: nothing to point out
            warn_missing_activities(log, self.expected_activities(), where=repr(self))
        with ignore_missing_activities():  # the parts of a combined rule stay quiet
            result: Mask = holds(self, log)
        return result

    wrapper._checks_activities = True  # type: ignore[attr-defined]
    return wrapper


class Rule:
    """Base class of all rules: a statement that holds or fails for each case.

    Rules are built with the functions of this module (:func:`always_before`,
    :func:`exactly`, ...) and combined with ``&``, ``|`` and ``~``. Subclass it (as a
    frozen dataclass) and implement :meth:`holds` to add a rule of your own.

    An activity named by a rule that does not occur in the log is treated as "never
    happens". Where that makes the rule fail, or hold for a reason the author most
    likely did not intend (a misspelled name), :class:`~intarsia.core.MissingActivityWarning`
    says so once per evaluation. Where the absence is what the rule asks for
    (``never_follows``, ``never_together``, ``at_most(x, 0)``, ``~starts_with(x)``, ...)
    nothing is said: a log that complies is not worth a warning. Each rule documents
    which of its names it expects to occur; :meth:`expected_activities` lists them.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.conform import rules as r
    >>> log = ia.EventLog.from_text("abc, acb, ab")
    >>> rule = r.starts_with("a") & ~r.directly_follows("c", "b")
    >>> rule
    (starts_with(a) & ~directly_follows(c, b))
    >>> rule.holds(log).tolist()
    [True, False, True]
    >>> rule.violations(log).tolist()
    [1]
    >>> rule.activity_names()
    ('a', 'c', 'b')
    >>> rule.expected_activities()  # the negated pattern may well be absent
    ('a',)
    """

    __slots__ = ()
    __array_ufunc__ = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        own = cls.__dict__.get("holds")
        if own is not None:
            cls.holds = _checked(own)  # type: ignore[method-assign]

    def holds(self, log: EventLog, /) -> Mask:
        """Return one boolean per case: ``True`` where the rule is satisfied."""
        raise NotImplementedError

    def activity_names(self) -> tuple[str, ...]:
        """The activities the rule names, in order of first mention."""
        found: dict[str, None] = {}

        def collect(value: Any) -> None:
            if isinstance(value, str):
                found.setdefault(value)
            elif isinstance(value, Rule):
                for name in value.activity_names():
                    found.setdefault(name)
            elif isinstance(value, tuple):
                for item in value:
                    collect(item)

        for name in getattr(self, "__dataclass_fields__", ()):
            collect(getattr(self, name))
        return tuple(found)

    def expected_activities(self, *, negated: bool = False) -> tuple[str, ...]:
        """The activities the rule expects to occur in the log, in order of first mention.

        These are the names whose absence from the whole log is reported with a
        :class:`~intarsia.core.MissingActivityWarning`: without them the rule fails, or
        holds for every case only because nothing triggers it. Names whose absence is
        what the rule demands are left out. ``negated=True`` answers for ``~rule``,
        where the two kinds change places; ``&`` and ``|`` collect what their parts
        expect. A rule of your own expects every activity it names unless it overrides
        this method.
        """
        return self.activity_names()

    def violations(self, log: EventLog, /) -> NDArray[Any]:
        """Return the ids of the cases that violate the rule."""
        ids: NDArray[Any] = log.case_ids[~self.holds(log)]
        return ids

    def __and__(self, other: object) -> Rule:
        if not isinstance(other, Rule):
            return NotImplemented
        return AllOf((*_flat(self, AllOf), *_flat(other, AllOf)))

    def __or__(self, other: object) -> Rule:
        if not isinstance(other, Rule):
            return NotImplemented
        return AnyOf((*_flat(self, AnyOf), *_flat(other, AnyOf)))

    def __invert__(self) -> Rule:
        return self.rule if isinstance(self, Not) else Not(self)

    def _args(self) -> tuple[Any, ...]:
        return tuple(getattr(self, name) for name in getattr(self, "__dataclass_fields__", ()))

    def __repr__(self) -> str:
        name = _NAMES.get(type(self), type(self).__name__)
        return f"{name}({', '.join(_show(a) for a in self._args())})"


def _show(value: Any) -> str:
    if isinstance(value, tuple):
        return ", ".join(map(_show, value))
    return str(value)


def _flat(rule: Rule, kind: type) -> tuple[Rule, ...]:
    return rule.rules if isinstance(rule, kind) else (rule,)  # type: ignore[attr-defined]


def _collect(groups: Iterable[tuple[str, ...]]) -> tuple[str, ...]:
    """Join groups of names, keeping the first mention of each."""
    return tuple(dict.fromkeys(name for group in groups for name in group))


def _label(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise PieceError(f"{name} must be an activity label (str), got {value!r}")
    return value


def _number(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise PieceError(f"{name} must be a non-negative integer, got {value!r}")
    if value < 0:
        raise option_error(name, value, "a non-negative integer")
    return int(value)


# ---------------------------------------------------------------------- combinators


@dataclass(frozen=True, repr=False, slots=True)
class AllOf(Rule):
    """Every one of ``rules`` holds."""

    rules: tuple[Rule, ...]

    def holds(self, log: EventLog, /) -> Mask:
        out = np.ones(log.n_cases, dtype=bool)
        for rule in self.rules:
            out &= rule.holds(log)
        return out

    def expected_activities(self, *, negated: bool = False) -> tuple[str, ...]:
        return _collect(rule.expected_activities(negated=negated) for rule in self.rules)

    def __repr__(self) -> str:
        return "(" + " & ".join(map(repr, self.rules)) + ")"


@dataclass(frozen=True, repr=False, slots=True)
class AnyOf(Rule):
    """At least one of ``rules`` holds."""

    rules: tuple[Rule, ...]

    def holds(self, log: EventLog, /) -> Mask:
        out = np.zeros(log.n_cases, dtype=bool)
        for rule in self.rules:
            out |= rule.holds(log)
        return out

    def expected_activities(self, *, negated: bool = False) -> tuple[str, ...]:
        return _collect(rule.expected_activities(negated=negated) for rule in self.rules)

    def __repr__(self) -> str:
        return "(" + " | ".join(map(repr, self.rules)) + ")"


@dataclass(frozen=True, repr=False, slots=True)
class Not(Rule):
    """``rule`` does not hold."""

    rule: Rule

    def holds(self, log: EventLog, /) -> Mask:
        return ~self.rule.holds(log)

    def expected_activities(self, *, negated: bool = False) -> tuple[str, ...]:
        return self.rule.expected_activities(negated=not negated)

    def __repr__(self) -> str:
        return f"~{self.rule!r}"


# ---------------------------------------------------------------------- ordering


@dataclass(frozen=True, repr=False, slots=True)
class AlwaysBefore(Rule):
    """Every ``a`` has a ``b`` somewhere before it."""

    a: str
    b: str

    def holds(self, log: EventLog, /) -> Mask:
        first_a, _ = _first_last(log, self.a)
        first_b, _ = _first_last(log, self.b)
        out: Mask = (first_a == log.n_events) | (first_b < first_a)
        return out

    def expected_activities(self, *, negated: bool = False) -> tuple[str, ...]:
        return _collect([(self.a,)] if negated else [(self.a, self.b)])


@dataclass(frozen=True, repr=False, slots=True)
class AlwaysAfter(Rule):
    """Every ``a`` has a ``b`` somewhere after it."""

    a: str
    b: str

    def holds(self, log: EventLog, /) -> Mask:
        _, last_a = _first_last(log, self.a)
        _, last_b = _first_last(log, self.b)
        return (last_a < 0) | (last_b > last_a)

    def expected_activities(self, *, negated: bool = False) -> tuple[str, ...]:
        return _collect([(self.a,)] if negated else [(self.a, self.b)])


@dataclass(frozen=True, repr=False, slots=True)
class EventuallyFollows(Rule):
    """The case contains an ``a`` and, somewhere after it, a ``b``."""

    a: str
    b: str

    def holds(self, log: EventLog, /) -> Mask:
        first_a, _ = _first_last(log, self.a)
        _, last_b = _first_last(log, self.b)
        return first_a < last_b

    def expected_activities(self, *, negated: bool = False) -> tuple[str, ...]:
        return () if negated else _collect([(self.a, self.b)])


@dataclass(frozen=True, repr=False, slots=True)
class NeverFollows(Rule):
    """No ``b`` occurs anywhere after an ``a``."""

    a: str
    b: str

    def holds(self, log: EventLog, /) -> Mask:
        return ~EventuallyFollows(self.a, self.b).holds(log)

    def expected_activities(self, *, negated: bool = False) -> tuple[str, ...]:
        return _collect([(self.a, self.b)]) if negated else ()


@dataclass(frozen=True, repr=False, slots=True)
class DirectlyFollows(Rule):
    """The case contains an ``a`` immediately followed by a ``b``."""

    a: str
    b: str

    def holds(self, log: EventLog, /) -> Mask:
        out = np.zeros(log.n_cases, dtype=bool)
        if self.a in log.activities and self.b in log.activities and log.n_events > 1:
            codes, cases = log.activity_codes, log.case_index
            hit = (
                (codes[:-1] == log.code_of(self.a))
                & (codes[1:] == log.code_of(self.b))
                & (cases[:-1] == cases[1:])
            )
            out[cases[:-1][hit]] = True
        return out

    def expected_activities(self, *, negated: bool = False) -> tuple[str, ...]:
        return () if negated else _collect([(self.a, self.b)])


# ---------------------------------------------------------------------- occurrence


@dataclass(frozen=True, repr=False, slots=True)
class NeverTogether(Rule):
    """``a`` and ``b`` do not both occur in the case."""

    a: str
    b: str

    def holds(self, log: EventLog, /) -> Mask:
        return ~((_count(log, self.a) > 0) & (_count(log, self.b) > 0))

    def expected_activities(self, *, negated: bool = False) -> tuple[str, ...]:
        return _collect([(self.a, self.b)]) if negated else ()


@dataclass(frozen=True, repr=False, slots=True)
class Exactly(Rule):
    """``activity`` occurs exactly ``n`` times."""

    activity: str
    n: int

    def holds(self, log: EventLog, /) -> Mask:
        out: Mask = _count(log, self.activity) == self.n
        return out

    def expected_activities(self, *, negated: bool = False) -> tuple[str, ...]:
        # exactly(x, 0) forbids x; its negation, and every other count, needs x
        return () if self.n == 0 and not negated else (self.activity,)


@dataclass(frozen=True, repr=False, slots=True)
class AtMost(Rule):
    """``activity`` occurs at most ``n`` times."""

    activity: str
    n: int

    def holds(self, log: EventLog, /) -> Mask:
        return _count(log, self.activity) <= self.n

    def expected_activities(self, *, negated: bool = False) -> tuple[str, ...]:
        # at_most(x, 0) forbids x; ~at_most(x, n) is at_least(x, n + 1)
        return () if self.n == 0 and not negated else (self.activity,)


@dataclass(frozen=True, repr=False, slots=True)
class AtLeast(Rule):
    """``activity`` occurs at least ``n`` times."""

    activity: str
    n: int

    def holds(self, log: EventLog, /) -> Mask:
        return _count(log, self.activity) >= self.n

    def expected_activities(self, *, negated: bool = False) -> tuple[str, ...]:
        # at_least(x, 0) asks for nothing; ~at_least(x, 1) forbids x
        if negated:
            return (self.activity,) if self.n > 1 else ()
        return (self.activity,) if self.n > 0 else ()


def _edge_rule(log: EventLog, activities: tuple[str, ...], events: NDArray[np.int64]) -> Mask:
    known = [log.code_of(a) for a in activities if a in log.activities]
    return np.isin(log.activity_codes[events], known)


@dataclass(frozen=True, repr=False, slots=True)
class StartsWith(Rule):
    """The first event of the case is one of ``activities``."""

    activities: tuple[str, ...]

    def holds(self, log: EventLog, /) -> Mask:
        return _edge_rule(log, self.activities, log.offsets[:-1])

    def expected_activities(self, *, negated: bool = False) -> tuple[str, ...]:
        return () if negated else _collect([self.activities])


@dataclass(frozen=True, repr=False, slots=True)
class EndsWith(Rule):
    """The last event of the case is one of ``activities``."""

    activities: tuple[str, ...]

    def holds(self, log: EventLog, /) -> Mask:
        return _edge_rule(log, self.activities, log.offsets[1:] - 1)

    def expected_activities(self, *, negated: bool = False) -> tuple[str, ...]:
        return () if negated else _collect([self.activities])


# ---------------------------------------------------------------------- time and people


@dataclass(frozen=True, repr=False, slots=True)
class Within(Rule):
    """Every ``a`` is followed by a ``b`` at most ``max_time`` seconds later."""

    a: str
    b: str
    max_time: float

    def holds(self, log: EventLog, /) -> Mask:
        log.roles.require("timestamp", needed_for=f"The rule {self!r}")
        out = np.ones(log.n_cases, dtype=bool)
        at_a, at_b = _positions(log, self.a), _positions(log, self.b)
        if not at_a.shape[0]:
            return out
        cases, stamps = log.case_index, log.timestamps
        late = np.ones(at_a.shape[0], dtype=bool)
        if at_b.shape[0]:
            slot = np.searchsorted(at_b, at_a, side="right")
            has = slot < at_b.shape[0]
            nxt = at_b[np.minimum(slot, at_b.shape[0] - 1)]
            same = has & (cases[nxt] == cases[at_a])
            waited = (stamps[nxt] - stamps[at_a]) / np.timedelta64(1, "s")
            late = ~(same & (waited <= self.max_time))
        out[cases[at_a[late]]] = False
        return out

    def expected_activities(self, *, negated: bool = False) -> tuple[str, ...]:
        return _collect([(self.a,)] if negated else [(self.a, self.b)])

    def __repr__(self) -> str:
        return f"within({self.a}, {self.b}, {humanize_duration(self.max_time)})"


@dataclass(frozen=True, repr=False, slots=True)
class FourEyes(Rule):
    """``a`` and ``b`` are never performed by the same resource within a case."""

    a: str
    b: str

    def holds(self, log: EventLog, /) -> Mask:
        log.roles.require("resource", needed_for=f"The rule {self!r}")
        out = np.ones(log.n_cases, dtype=bool)
        at_a, at_b = _positions(log, self.a), _positions(log, self.b)
        if not at_a.shape[0] or not at_b.shape[0]:
            return out
        _, who = np.unique(log.resources, return_inverse=True)
        who = who.astype(np.int64)
        n_who = int(np.max(who)) + 1
        cases = log.case_index
        if self.a == self.b:  # one activity: it must not be done twice by the same person
            keys = cases[at_a] * n_who + who[at_a]
            values, counts = np.unique(keys, return_counts=True)
            shared = values[counts > 1]
        else:
            shared = np.intersect1d(
                cases[at_a] * n_who + who[at_a], cases[at_b] * n_who + who[at_b]
            )
        out[shared // n_who] = False
        return out

    def expected_activities(self, *, negated: bool = False) -> tuple[str, ...]:
        return _collect([(self.a, self.b)])


_NAMES: dict[type, str] = {
    AlwaysBefore: "always_before",
    AlwaysAfter: "always_after",
    EventuallyFollows: "eventually_follows",
    NeverFollows: "never_follows",
    DirectlyFollows: "directly_follows",
    NeverTogether: "never_together",
    Exactly: "exactly",
    AtMost: "at_most",
    AtLeast: "at_least",
    StartsWith: "starts_with",
    EndsWith: "ends_with",
    Within: "within",
    FourEyes: "four_eyes",
}


# ---------------------------------------------------------------------- constructors


def always_before(a: str, b: str, /) -> Rule:
    """Every ``a`` has a ``b`` somewhere before it in the case (cases without ``a`` pass).

    Both names are expected to occur in the log: without ``a`` the rule holds for every
    case only because nothing triggers it, without ``b`` every ``a`` violates it. A
    missing one is reported with a ``MissingActivityWarning``. Negated (``~``), only
    ``a`` is expected.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.conform import rules as r
    >>> log = ia.EventLog.from_text("pay, check pay, pay check")
    >>> r.always_before("pay", "check").holds(log).tolist()
    [False, True, False]
    """
    return AlwaysBefore(_label(a, "a"), _label(b, "b"))


def always_after(a: str, b: str, /) -> Rule:
    """Every ``a`` has a ``b`` somewhere after it in the case (cases without ``a`` pass).

    Both names are expected to occur in the log: without ``a`` the rule holds for every
    case only because nothing triggers it, without ``b`` every ``a`` violates it. A
    missing one is reported with a ``MissingActivityWarning``. Negated (``~``), only
    ``a`` is expected.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.conform import rules as r
    >>> log = ia.EventLog.from_text("order, order ship, ship order")
    >>> r.always_after("order", "ship").holds(log).tolist()
    [False, True, False]
    """
    return AlwaysAfter(_label(a, "a"), _label(b, "b"))


def eventually_follows(a: str, b: str, /) -> Rule:
    """The case contains an ``a`` and a later ``b`` (not necessarily right after it).

    Unlike :func:`always_after` this is an existence rule: a case without ``a`` fails.
    Both names are therefore expected to occur in the log, and a missing one is reported
    with a ``MissingActivityWarning``. Negated (``~``) the rule forbids the pattern and
    says nothing about a missing name.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.conform import rules as r
    >>> r.eventually_follows("a", "c").holds(ia.EventLog.from_text("abc, cba, b")).tolist()
    [True, False, False]
    """
    return EventuallyFollows(_label(a, "a"), _label(b, "b"))


def never_follows(a: str, b: str, /) -> Rule:
    """No ``b`` occurs anywhere after an ``a``: the opposite of :func:`eventually_follows`.

    The rule forbids something, so a log in which ``a`` or ``b`` does not occur at all
    complies and no warning is given: mind the spelling. Negated (``~``) it demands the
    pattern, and a missing name is reported with a ``MissingActivityWarning``.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.conform import rules as r
    >>> r.never_follows("a", "c").holds(ia.EventLog.from_text("abc, cba, b")).tolist()
    [False, True, True]
    """
    return NeverFollows(_label(a, "a"), _label(b, "b"))


def directly_follows(a: str, b: str, /) -> Rule:
    """The case contains an ``a`` immediately followed by a ``b``.

    Both names are expected to occur in the log, and a missing one is reported with a
    ``MissingActivityWarning``. Negated (``~``) the rule forbids the step and says
    nothing about a missing name.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.conform import rules as r
    >>> r.directly_follows("a", "b").holds(ia.EventLog.from_text("abc, acb, b")).tolist()
    [True, False, False]
    >>> (~r.directly_follows("a", "b")).holds(ia.EventLog.from_text("abc, acb, b")).tolist()
    [False, True, True]
    """
    return DirectlyFollows(_label(a, "a"), _label(b, "b"))


def never_together(a: str, b: str, /) -> Rule:
    """``a`` and ``b`` do not both occur in the same case.

    The rule forbids something, so a log in which ``a`` or ``b`` does not occur at all
    complies and no warning is given: mind the spelling. Negated (``~``) it demands
    both, and a missing name is reported with a ``MissingActivityWarning``.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.conform import rules as r
    >>> r.never_together("pay", "reject").holds(ia.EventLog.from_text("pay, pay reject")).tolist()
    [True, False]
    """
    return NeverTogether(_label(a, "a"), _label(b, "b"))


def exactly(activity: str, n: int, /) -> Rule:
    """``activity`` occurs exactly ``n`` times in the case.

    With ``n >= 1`` the activity is expected to occur in the log, and a
    ``MissingActivityWarning`` reports it when it does not. ``exactly(x, 0)`` forbids
    ``x``: its absence is what the rule asks for and gives no warning. Negated (``~``),
    the activity is expected for every ``n``.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.conform import rules as r
    >>> r.exactly("a", 1).holds(ia.EventLog.from_text("ab, aab, b")).tolist()
    [True, False, False]
    """
    return Exactly(_label(activity, "activity"), _number(n, "n"))


def at_most(activity: str, n: int, /) -> Rule:
    """``activity`` occurs at most ``n`` times in the case.

    ``at_most(x, 0)`` forbids ``x``: its absence is what the rule asks for and gives no
    warning. With ``n >= 1`` the activity is expected to occur somewhere in the log
    (the rule would otherwise hold only because nothing is counted), and a
    ``MissingActivityWarning`` reports it when it does not. Negated (``~``) the rule
    demands more than ``n`` occurrences, so the activity is expected for every ``n``.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.conform import rules as r
    >>> r.at_most("a", 1).holds(ia.EventLog.from_text("ab, aab, b")).tolist()
    [True, False, True]
    """
    return AtMost(_label(activity, "activity"), _number(n, "n"))


def at_least(activity: str, n: int, /) -> Rule:
    """``activity`` occurs at least ``n`` times in the case.

    With ``n >= 1`` the activity is expected to occur in the log, and a
    ``MissingActivityWarning`` reports it when it does not. Negated, ``~at_least(x, 1)``
    forbids ``x`` and gives no warning; ``~at_least(x, n)`` with ``n >= 2`` is an upper
    bound like ``at_most(x, n - 1)`` and expects the activity.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.conform import rules as r
    >>> r.at_least("a", 1).holds(ia.EventLog.from_text("ab, aab, b")).tolist()
    [True, True, False]
    """
    return AtLeast(_label(activity, "activity"), _number(n, "n"))


def _several(activities: Sequence[str], name: str) -> tuple[str, ...]:
    if not activities:
        raise PieceError(f"{name}() needs at least one activity, e.g. {name}('register')")
    return tuple(_label(a, "activity") for a in activities)


def starts_with(*activities: str) -> Rule:
    """The case starts with ``activity`` (with several: with one of them).

    Every name is expected to occur in the log, and a missing one is reported with a
    ``MissingActivityWarning``. Negated (``~``) the rule forbids these starts and says
    nothing about a missing name.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.conform import rules as r
    >>> r.starts_with("a", "b").holds(ia.EventLog.from_text("ac, bc, ca")).tolist()
    [True, True, False]
    """
    return StartsWith(_several(activities, "starts_with"))


def ends_with(*activities: str) -> Rule:
    """The case ends with ``activity`` (with several: with one of them).

    Every name is expected to occur in the log, and a missing one is reported with a
    ``MissingActivityWarning``. Negated (``~``) the rule forbids these ends and says
    nothing about a missing name.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.conform import rules as r
    >>> r.ends_with("c").holds(ia.EventLog.from_text("ac, bc, ca")).tolist()
    [True, True, False]
    """
    return EndsWith(_several(activities, "ends_with"))


def within(a: str, b: str, max_time: DurationLike, /) -> Rule:
    """Every ``a`` is followed by a ``b`` no later than ``max_time`` after it.

    The time runs from each ``a`` to the next ``b`` in the case; an ``a`` with no later
    ``b`` violates the rule, and a case without ``a`` passes. Needs the ``timestamp``
    role (:class:`~intarsia.core.MissingRoleError` on an order-only log).

    Both names are expected to occur in the log: without ``a`` the rule holds only
    because nothing triggers it, without ``b`` every ``a`` violates it. A missing one is
    reported with a ``MissingActivityWarning``. Negated (``~``), only ``a`` is expected.

    Parameters
    ----------
    a, b
        Activity labels.
    max_time
        A duration: seconds, a ``timedelta``, or text such as ``"30min"`` or ``"2d"``.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.conform import rules as r
    >>> log = ia.datasets.request_handling()
    >>> rule = r.within("decide", "pay compensation", "1d")
    >>> rule
    within(decide, pay compensation, 1d)
    >>> rule.violations(log).tolist()
    [2, 3, 4, 5]
    """
    seconds = parse_duration(max_time)
    if not math.isfinite(seconds) or seconds < 0:
        raise option_error(
            "max_time", max_time, "a finite, non-negative duration", where="within()"
        )
    return Within(_label(a, "a"), _label(b, "b"), seconds)


def four_eyes(a: str, b: str, /) -> Rule:
    """``a`` and ``b`` are done by different resources in every case (segregation of duties).

    The rule fails when one resource performs both an ``a`` and a ``b`` in the same case.
    With ``a == b`` it demands that the activity is not repeated by the same resource.
    Needs the ``resource`` role (:class:`~intarsia.core.MissingRoleError` otherwise).

    The rule restricts who does the work, not whether it is done: both names are
    expected to occur in the log, negated or not, and a missing one is reported with a
    ``MissingActivityWarning`` (the rule would hold only because nothing is compared).

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.conform import rules as r
    >>> log = ia.datasets.request_handling()
    >>> r.four_eyes("decide", "reinitiate request").violations(log).tolist()
    [3, 5]
    """
    return FourEyes(_label(a, "a"), _label(b, "b"))


def all_of(rules: Iterable[Rule], /) -> Rule:
    """Combine rules: all must hold. Same as ``r1 & r2 & ...``.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.conform import rules as r
    >>> rule = r.all_of([r.starts_with("a"), r.ends_with("c"), r.at_most("b", 1)])
    >>> rule
    (starts_with(a) & ends_with(c) & at_most(b, 1))
    >>> rule.holds(ia.EventLog.from_text("abc, abbc, ab")).tolist()
    [True, False, False]
    """
    return AllOf(_rules(rules, "all_of"))


def any_of(rules: Iterable[Rule], /) -> Rule:
    """Combine rules: at least one must hold. Same as ``r1 | r2 | ...``.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.conform import rules as r
    >>> rule = r.any_of([r.ends_with("c"), r.exactly("b", 2)])
    >>> rule
    (ends_with(c) | exactly(b, 2))
    >>> rule.holds(ia.EventLog.from_text("abc, abba, ab")).tolist()
    [True, True, False]
    """
    return AnyOf(_rules(rules, "any_of"))


def _rules(rules: Iterable[Rule] | Rule, name: str) -> tuple[Rule, ...]:
    if isinstance(rules, Rule):
        rules = [rules]
    found = tuple(rules)
    for rule in found:
        if not isinstance(rule, Rule):
            raise PieceError(
                f"{name} expects rules such as rules.always_before('a', 'b'), got {rule!r}"
            )
    return found


# ---------------------------------------------------------------------- checking


@dataclass(frozen=True, eq=False, repr=False)
class RuleCheck(Result):
    """Result of :func:`check`; see there for a runnable example.

    Attributes
    ----------
    rules
        The rules, in the order given.
    case_ids
        The cases of the log.
    mask
        ``mask[i, j]`` is ``True`` when case ``i`` satisfies rule ``j``.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.conform import rules as r
    >>> result = r.check(ia.EventLog.from_text("ab, ba"), rules=r.starts_with("a"))
    >>> result
    RuleCheck(1 rule · 2 cases · 1 satisfy all (50.0%))
    >>> result.mask.tolist(), result.violating(0).tolist()
    ([[True], [False]], [1])
    """

    rules: tuple[Rule, ...]
    case_ids: NDArray[Any]
    mask: NDArray[np.bool_]

    __array_ufunc__ = None

    @property
    def n_cases(self) -> int:
        """Number of cases."""
        return int(self.case_ids.shape[0])

    @property
    def satisfied(self) -> NDArray[np.bool_]:
        """Per case: every rule holds."""
        out: NDArray[np.bool_] = self.mask.all(axis=1)
        out.flags.writeable = False
        return out

    @property
    def share_satisfied(self) -> float:
        """Fraction of cases that satisfy every rule (``nan`` for no cases)."""
        return float(self.satisfied.mean()) if self.n_cases else math.nan

    def table(self) -> Table:
        """One row per rule: ``rule`` (its text), ``cases``, ``violations``, ``share_violating``."""
        violations = (~self.mask).sum(axis=0).astype(np.int64)
        return Table(
            {
                "rule": np.array([repr(rule) for rule in self.rules], dtype=str),
                "cases": np.full(len(self.rules), self.n_cases, dtype=np.int64),
                "violations": violations,
                "share_violating": violations / max(self.n_cases, 1),
            },
            units={"cases": COUNT, "violations": COUNT, "share_violating": SHARE},
        )

    def case_table(self) -> Table:
        """One row per case: ``case_id``, ``satisfied``, ``violations`` and one column per rule.

        Rule columns are named by the rule's text (numbered if two rules read the same).
        """
        data: dict[str, Any] = {
            "case_id": self.case_ids,
            "satisfied": self.satisfied,
            "violations": (~self.mask).sum(axis=1).astype(np.int64),
        }
        for j, rule in enumerate(self.rules):
            name = base = repr(rule)
            k = 2
            while name in data:
                name = f"{base} #{k}"
                k += 1
            data[name] = self.mask[:, j]
        return Table(data, units={"violations": COUNT})

    def violating(self, rule: int | Rule, /) -> NDArray[Any]:
        """Return the ids of the cases that violate one rule (by position or by value)."""
        index = self.rules.index(rule) if isinstance(rule, Rule) else rule
        ids: NDArray[Any] = self.case_ids[~self.mask[:, index]]
        return ids

    def __repr__(self) -> str:
        rules = count_noun(len(self.rules), "rule")
        if not self.n_cases:
            return f"RuleCheck({rules} · 0 cases)"
        return (
            f"RuleCheck({rules} · {count_noun(self.n_cases, 'case')} · "
            f"{int(self.satisfied.sum()):,} satisfy all ({self.share_satisfied:.1%}))"
        )


@piece
def check(log: EventLog, /, *, rules: Iterable[Rule] | Rule) -> RuleCheck:
    """Evaluate declarative rules on every case of a log.

    Parameters
    ----------
    log
        The event log.
    rules
        One rule or several, built with the functions of this module.

    Returns
    -------
    RuleCheck
        ``table()`` (per rule: violating cases and their share), ``mask`` (cases x
        rules), ``satisfied`` (per case), ``case_table()``.

    Raises
    ------
    MissingRoleError
        If a rule needs timestamps (:func:`within`) or resources (:func:`four_eyes`)
        and the log has none.

    Warns
    -----
    MissingActivityWarning
        Once, if a rule expects an activity that does not occur in the log (it is
        treated as "never happens"). Rules that forbid an activity do not expect it:
        ``never_follows``, ``never_together``, ``at_most(x, 0)``, ``exactly(x, 0)`` and
        negated existence rules stay quiet when the log complies. See
        :meth:`Rule.expected_activities` and the docstring of each rule.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.conform import rules as r
    >>> log = ia.datasets.request_handling()
    >>> result = log | r.check(
    ...     rules=[
    ...         r.starts_with("register request"),
    ...         r.never_together("pay compensation", "reject request"),
    ...         r.at_most("decide", 2),
    ...         r.four_eyes("decide", "reinitiate request"),
    ...     ]
    ... )
    >>> result
    RuleCheck(4 rules · 6 cases · 4 satisfy all (66.7%))
    >>> result.table().select("rule", "violations")
    rule                                             violations
    starts_with(register request)                             0
    never_together(pay compensation, reject request)          0
    at_most(decide, 2)                                        1
    four_eyes(decide, reinitiate request)                     2
    [4 rows × 2 columns]
    """
    found = _rules(rules, "check(rules=...)")
    if log.n_cases:
        named = [name for rule in found for name in rule.expected_activities()]
        warn_missing_activities(log, named, where="check()")
    mask = np.ones((log.n_cases, len(found)), dtype=bool)
    with ignore_missing_activities():  # said once, for all rules together
        for j, rule in enumerate(found):
            mask[:, j] = rule.holds(log)
    mask.flags.writeable = False
    ids = np.array(log.case_ids)
    ids.flags.writeable = False
    return RuleCheck(found, ids, mask)
