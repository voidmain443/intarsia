"""Token-based replay (Rozinat and van der Aalst).

A trace is pushed through the net event by event. Four counters are kept: tokens
*produced* and *consumed* by firing, tokens that were *missing* when a transition had to
fire without being enabled, and tokens *remaining* when the case is over. Fitness is
``0.5 * (1 - missing / consumed) + 0.5 * (1 - remaining / produced)``.

Replay is a fast, local diagnosis, not an exact one: it never backtracks. Silent
transitions and duplicate labels are handled with bounded look-around:

* when no transition with the event's label is enabled, the shortest sequence of silent
  transitions that enables one is fired first (breadth-first over silent steps);
* when several transitions carry the label, an enabled one is preferred, and among
  several enabled ones the first after which the *next* event can also be replayed;
* when nothing helps, the candidate missing the fewest tokens fires anyway and the
  shortfall is booked as missing.
"""

from __future__ import annotations

import math
import sys
import warnings
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.conform._net import CompiledNet, Model, compile_model, variant_codes
from intarsia.core._text import count_noun
from intarsia.core.errors import PieceError
from intarsia.core.log import EventLog
from intarsia.core.options import option_error
from intarsia.core.piece import piece
from intarsia.core.result import Result
from intarsia.core.table import COUNT, Table
from intarsia.models.petri import PetriNet

__all__ = ["InexactReplayWarning", "TokenReplay", "token_replay"]

_PACKAGE_DIR = __file__.rsplit("conform", 1)[0]


def _user_stacklevel() -> int:
    """Stack level of the first frame outside intarsia, for warnings."""
    level = 1
    frame = sys._getframe(1)
    while frame is not None and frame.f_code.co_filename.startswith(_PACKAGE_DIR):
        frame = frame.f_back  # type: ignore[assignment]
        level += 1
    return level


class InexactReplayWarning(UserWarning):
    """Token replay was asked to judge a model on which it can be wrong.

    Raised once per call when several transitions of the model carry the same label:
    replay has to guess which one an event means and never takes a guess back, so it can
    report missing tokens for a case the model accepts. Use :func:`alignments` for an
    exact answer, or silence the class with
    ``warnings.simplefilter("ignore", ia.conform.InexactReplayWarning)``.

    Examples
    --------
    >>> import warnings
    >>> import intarsia as ia
    >>> twice = ia.seq("a", ia.xor(ia.seq("b", "c"), ia.seq("b", "d")))
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     result = ia.conform.token_replay(ia.EventLog.from_text("abd"), model=twice)
    >>> caught[0].category.__name__, "'b' (2 transitions)" in str(caught[0].message)
    ('InexactReplayWarning', True)
    """


@dataclass(frozen=True, eq=False, repr=False)
class TokenReplay(Result):
    """Result of :func:`token_replay`; see there for a runnable example.

    Attributes
    ----------
    variants, counts
        The distinct traces of the log (most frequent first) and their case counts.
    produced, consumed, missing, remaining
        Token counters per variant (``int64``).
    trace_fitness
        Fitness per variant.
    case_ids, variant_index
        The cases of the log and the variant each one follows.
    place_names, place_counts
        ``place_counts[i]`` holds produced, consumed, missing and remaining tokens of
        place ``place_names[i]`` summed over all cases.
    transition_names, transition_labels, transition_counts
        ``transition_counts[i]`` holds how often transition ``i`` fired and how often it
        fired without being enabled (forced), summed over all cases.
    unknown
        Events whose activity the model does not contain, per activity, over all cases.
        Such an event fires nothing; each one counts as one missing and one consumed
        token so that it lowers fitness.
    net
        The Petri net that was replayed on.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc*2, ac")
    >>> result = ia.conform.token_replay(log, model=ia.seq("a", "b", "c"))
    >>> result
    TokenReplay(3 cases · fitness 0.9091 · 2 fitting · produced 11 · consumed 11 · missing 1 ·
    remaining 1)
    >>> result.totals["missing"], result.fitting.tolist()
    (1, [True, True, False])
    """

    variants: tuple[tuple[str, ...], ...]
    counts: NDArray[np.int64]
    produced: NDArray[np.int64]
    consumed: NDArray[np.int64]
    missing: NDArray[np.int64]
    remaining: NDArray[np.int64]
    trace_fitness: NDArray[np.float64]
    case_ids: NDArray[Any]
    variant_index: NDArray[np.int64]
    place_names: tuple[str, ...]
    place_counts: NDArray[np.int64]
    transition_names: tuple[str, ...]
    transition_labels: tuple[str | None, ...]
    transition_counts: NDArray[np.int64]
    unknown: dict[str, int]
    net: PetriNet = field(repr=False)

    __array_ufunc__ = None

    @property
    def n_cases(self) -> int:
        """Number of cases."""
        return int(self.case_ids.shape[0])

    @property
    def n_variants(self) -> int:
        """Number of variants."""
        return len(self.variants)

    def _total(self, values: NDArray[np.int64]) -> int:
        return int((values * self.counts).sum())

    @property
    def totals(self) -> dict[str, int]:
        """Produced, consumed, missing and remaining tokens over the whole log."""
        return {
            "produced": self._total(self.produced),
            "consumed": self._total(self.consumed),
            "missing": self._total(self.missing),
            "remaining": self._total(self.remaining),
        }

    @property
    def fitness(self) -> float:
        """Log fitness from the token totals of all cases (``nan`` for no cases)."""
        if not self.n_cases:
            return math.nan
        t = self.totals
        return _fitness(t["produced"], t["consumed"], t["missing"], t["remaining"])

    @property
    def mean_trace_fitness(self) -> float:
        """Average of the per-case fitness values (``nan`` for no cases)."""
        if not self.n_cases:
            return math.nan
        return float((self.trace_fitness * self.counts).sum() / self.n_cases)

    @property
    def fitting(self) -> NDArray[np.bool_]:
        """Per case: replayed without missing or remaining tokens."""
        mask: NDArray[np.bool_] = ((self.missing == 0) & (self.remaining == 0))[self.variant_index]
        mask.flags.writeable = False
        return mask

    @property
    def share_fitting(self) -> float:
        """Fraction of perfectly replayed cases (``nan`` for no cases)."""
        return float(self.fitting.mean()) if self.n_cases else math.nan

    def variant_table(self) -> Table:
        """One row per variant: cases, the four token counters and fitness."""
        return Table(
            {
                "variant": list(self.variants),
                "cases": self.counts,
                "produced": self.produced,
                "consumed": self.consumed,
                "missing": self.missing,
                "remaining": self.remaining,
                "fitness": self.trace_fitness,
            },
            units={"cases": COUNT, **_TOKEN_UNITS},
        )

    def table(self) -> Table:
        """One row per case: ``case_id``, the four token counters, ``fitness``, ``fitting``."""
        at = self.variant_index
        return Table(
            {
                "case_id": self.case_ids,
                "produced": self.produced[at],
                "consumed": self.consumed[at],
                "missing": self.missing[at],
                "remaining": self.remaining[at],
                "fitness": self.trace_fitness[at],
                "fitting": ((self.missing == 0) & (self.remaining == 0))[at],
            },
            units=_TOKEN_UNITS,
        )

    def places(self) -> Table:
        """Per place: tokens produced, consumed, missing and remaining over all cases.

        Missing tokens point at a place whose precondition the log violates; remaining
        tokens at work the model expects and the log never does. Sorted with the most
        problematic places first.
        """
        counts = self.place_counts
        order = sorted(
            range(len(self.place_names)),
            key=lambda i: (-int(counts[i, 2] + counts[i, 3]), self.place_names[i]),
        )
        return Table(
            {
                "place": np.array([self.place_names[i] for i in order], dtype=str),
                "produced": counts[order, 0],
                "consumed": counts[order, 1],
                "missing": counts[order, 2],
                "remaining": counts[order, 3],
            },
            units=_TOKEN_UNITS,
        )

    def transitions(self) -> Table:
        """Per transition: how often it fired, and how often without being enabled.

        Columns: ``transition``, ``label`` (``None`` for a silent one), ``fired``,
        ``forced``. Sorted by ``forced``, then by name.
        """
        counts = self.transition_counts
        order = sorted(
            range(len(self.transition_names)),
            key=lambda i: (-int(counts[i, 1]), self.transition_names[i]),
        )
        labels = np.empty(len(order), dtype=object)
        for row, i in enumerate(order):
            labels[row] = self.transition_labels[i]
        return Table(
            {
                "transition": np.array([self.transition_names[i] for i in order], dtype=str),
                "label": labels,
                "fired": counts[order, 0],
                "forced": counts[order, 1],
            },
            units={"fired": COUNT, "forced": COUNT},
        )

    def __repr__(self) -> str:
        if not self.n_cases:
            return "TokenReplay(0 cases)"
        t = self.totals
        return (
            f"TokenReplay({count_noun(self.n_cases, 'case')} · fitness {self.fitness:.4f} · "
            f"{int(self.fitting.sum()):,} fitting · produced {t['produced']:,} · consumed "
            f"{t['consumed']:,} · missing {t['missing']:,} · remaining {t['remaining']:,})"
        )


_TOKEN_UNITS = {"produced": COUNT, "consumed": COUNT, "missing": COUNT, "remaining": COUNT}


def _fitness(produced: int, consumed: int, missing: int, remaining: int) -> float:
    left = 1.0 - missing / consumed if consumed else 1.0
    right = 1.0 - remaining / produced if produced else 1.0
    return 0.5 * left + 0.5 * right


class _Record:
    """What replaying one event (or the end of a case) did; shared by all its repetitions."""

    __slots__ = ("consumed", "fired", "forced", "missing", "missing_at", "produced", "target")

    def __init__(self) -> None:
        self.target = 0
        self.produced = 0
        self.consumed = 0
        self.missing = 0
        self.fired: list[int] = []
        self.forced: list[int] = []
        self.missing_at: list[tuple[int, int]] = []


class Replayer:
    """Replays traces on a compiled net, remembering every (marking, event) it has seen."""

    def __init__(self, net: CompiledNet, max_silent_states: int) -> None:
        self.net = net
        self.limit = max_silent_states
        self.records: list[_Record] = []
        self._event: dict[tuple[int, int, int], int] = {}
        self._end: dict[int, tuple[int, int]] = {}
        self._settled: dict[tuple[tuple[int, ...], tuple[int, ...]], tuple[int, ...]] = {}
        self._reach: dict[tuple[int, int], tuple[tuple[int, ...], int, int] | None] = {}
        self._duplicated = [len(group) > 1 for group in net.by_label]

    # -- silent look-around -------------------------------------------------

    def _enable(self, mid: int, label: int) -> tuple[tuple[int, ...], int, int] | None:
        """Shortest silent path from ``mid`` to a marking enabling ``label``.

        Returns ``(silent transitions, marking reached, first enabled transition)``.
        """
        key = (mid, label)
        if key in self._reach:
            return self._reach[key]
        net = self.net
        parents: dict[int, tuple[int, int]] = {}
        seen = {mid}
        queue = deque([mid])
        found: tuple[tuple[int, ...], int, int] | None = None
        while queue:
            current = queue.popleft()
            ready = net.enabled_with_label(current, label)
            if ready:
                path = []
                at = current
                while at != mid:
                    at, t = parents[at]
                    path.append(t)
                found = (tuple(reversed(path)), current, ready[0])
                break
            if len(seen) > self.limit:
                break
            for t, nxt in net.silent_steps(current):
                if nxt not in seen:
                    seen.add(nxt)
                    parents[nxt] = (current, t)
                    queue.append(nxt)
        self._reach[key] = found
        return found

    def _fire_into(self, record: _Record, vector: tuple[int, ...], t: int) -> tuple[int, ...]:
        """Fire ``t`` from ``vector``, booking missing tokens when it is not enabled."""
        net = self.net
        tokens = list(vector)
        forced = False
        for p, w in net.pre[t]:
            if tokens[p] < w:
                lack = w - tokens[p]
                record.missing += lack
                record.missing_at.append((p, lack))
                tokens[p] = w
                forced = True
            tokens[p] -= w
        for p, w in net.post[t]:
            tokens[p] += w
        record.consumed += net.consumed[t]
        record.produced += net.produced[t]
        record.fired.append(t)
        if forced:
            record.forced.append(t)
        return tuple(tokens)

    # -- one event -----------------------------------------------------------

    def event(self, mid: int, label: int, following: int) -> int:
        """Replay an event with ``label`` from marking ``mid``; returns the record id."""
        if following < 0 or not self._duplicated[label]:
            following = -1
        key = (mid, label, following)
        rid = self._event.get(key)
        if rid is not None:
            return rid
        net = self.net
        record = _Record()
        vector = net.markings[mid]
        enabled = net.enabled_with_label(mid, label)
        if enabled:
            choice = enabled[0]
            if len(enabled) > 1 and following >= 0:
                for t in enabled:
                    target = net.intern(net.fire(vector, t))
                    if self._enable(target, following) is not None:
                        choice = t
                        break
            vector = self._fire_into(record, vector, choice)
        else:
            reach = self._enable(mid, label)
            if reach is not None:
                silent, _, choice = reach
                for t in silent:
                    vector = self._fire_into(record, vector, t)
                vector = self._fire_into(record, vector, choice)
            else:

                def shortfall(t: int) -> int:
                    return sum(max(w - vector[p], 0) for p, w in net.pre[t])

                choice = min(net.by_label[label], key=lambda t: (shortfall(t), t))
                vector = self._fire_into(record, vector, choice)
        record.target = net.intern(vector)
        rid = self._event[key] = len(self.records)
        self.records.append(record)
        return rid

    # -- end of a case ---------------------------------------------------------

    def _parts(self, vector: tuple[int, ...]) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
        """Split the silent moves possible from ``vector`` into independent parts.

        A silent transition can only ever fire if all its input places can get a token
        through silent moves. Two such transitions belong to one part when they share a
        place. Returns ``(transitions, places)`` per part, each sorted; transitions of
        different parts touch different places, so they neither enable nor disable one
        another and each part can be searched on its own.
        """
        net = self.net
        pre, post, silent = net.pre, net.post, net.silent
        reach = [k > 0 for k in vector]
        live: list[int] = []
        waiting = list(silent)
        changed = True
        while changed and waiting:
            changed = False
            still: list[int] = []
            for t in waiting:
                if all(reach[p] for p, _ in pre[t]):
                    live.append(t)
                    changed = True
                    for q, _ in post[t]:
                        reach[q] = True
                else:
                    still.append(t)
            waiting = still
        if not live:
            return []
        root: dict[int, int] = {}

        def find(p: int) -> int:
            while root.setdefault(p, p) != p:
                root[p] = root[root[p]]
                p = root[p]
            return p

        for t in live:
            touched = [p for p, _ in pre[t]] + [q for q, _ in post[t]]
            first = find(touched[0])
            for p in touched[1:]:
                root[find(p)] = first
        groups: dict[int, tuple[list[int], set[int]]] = {}
        for t in sorted(live):
            touched = [p for p, _ in pre[t]] + [q for q, _ in post[t]]
            transitions, places = groups.setdefault(find(touched[0]), ([], set()))
            transitions.append(t)
            places.update(touched)
        parts = [(tuple(ts), tuple(sorted(ps))) for ts, ps in groups.values()]
        parts.sort(key=lambda part: part[1])
        return parts

    def _settle(
        self, transitions: tuple[int, ...], places: tuple[int, ...], start: tuple[int, ...]
    ) -> tuple[int, ...]:
        """Silent transitions of one part that bring its places closest to the final marking.

        Breadth-first over the markings of the part (``start`` holds the tokens of
        ``places``): the first marking with the smallest distance to the final marking
        wins, so the path is a shortest one.
        """
        key = (transitions, start)
        found = self._settled.get(key)
        if found is not None:
            return found
        net = self.net
        local = {p: i for i, p in enumerate(places)}
        final = net.markings[net.final]
        goal = tuple(final[p] for p in places)
        moves = [
            (
                t,
                [(local[p], w) for p, w in net.pre[t]],
                [(local[q], w) for q, w in net.post[t]],
            )
            for t in transitions
        ]

        def badness(vector: tuple[int, ...]) -> int:
            return sum(abs(a - b) for a, b in zip(vector, goal, strict=True))

        parents: dict[tuple[int, ...], tuple[tuple[int, ...], int]] = {}
        seen = {start}
        queue = deque([start])
        best, best_bad = start, badness(start)
        while queue and best_bad:
            current = queue.popleft()
            bad = badness(current)
            if bad < best_bad:
                best, best_bad = current, bad
                if not bad:
                    break
            if len(seen) > self.limit:
                break
            for t, takes, gives in moves:
                for p, w in takes:
                    if current[p] < w:
                        break
                else:
                    tokens = list(current)
                    for p, w in takes:
                        tokens[p] -= w
                    for p, w in gives:
                        tokens[p] += w
                    nxt = tuple(tokens)
                    if nxt not in seen:
                        seen.add(nxt)
                        parents[nxt] = (current, t)
                        queue.append(nxt)
        path: list[int] = []
        at = best
        while at != start:
            at, t = parents[at]
            path.append(t)
        result = self._settled[key] = tuple(reversed(path))
        return result

    def end(self, mid: int) -> tuple[int, int]:
        """Finish a case in marking ``mid``: returns ``(record id, remaining marking id)``.

        Silent transitions are fired to get as close to the final marking as possible;
        the final marking is then consumed (missing tokens are booked) and whatever is
        left counts as remaining. Tokens that cannot influence each other through silent
        transitions are settled separately (see ``_parts``), and each such part is
        searched once for all cases that end with it: without this, every distinct end
        marking would search the product of its parts.
        """
        found = self._end.get(mid)
        if found is not None:
            return found
        net = self.net
        final = net.markings[net.final]
        record = _Record()
        vector = net.markings[mid]
        if vector != final:
            start = vector
            for transitions, places in self._parts(start):
                for t in self._settle(transitions, places, tuple(start[p] for p in places)):
                    vector = self._fire_into(record, vector, t)
        left = list(vector)
        for p, want in enumerate(final):
            if want:
                have = left[p]
                if have < want:
                    record.missing += want - have
                    record.missing_at.append((p, want - have))
                    have = want
                left[p] = have - want
                record.consumed += want
        record.target = net.intern(tuple(left))
        rid = len(self.records)
        self.records.append(record)
        result = self._end[mid] = (rid, record.target)
        return result


def replay_variants(
    net: CompiledNet, codes: list[list[int]], counts: list[int], max_silent_states: int
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], Counter[int]]:
    """Replay each variant.

    Returns the per-variant counters ``(n, 4)`` (produced, consumed, missing, remaining),
    the per-place totals ``(n_places, 4)``, the per-transition totals ``(n_transitions,
    2)`` (fired, forced) and the weighted number of events with an unknown label, by code.
    """
    replayer = Replayer(net, max_silent_states)
    records = replayer.records
    initial_tokens = sum(net.markings[net.initial])
    per_variant = np.zeros((len(codes), 4), dtype=np.int64)
    usage: Counter[int] = Counter()  # record id -> weighted uses
    left: Counter[int] = Counter()  # remaining marking id -> weighted cases
    unknown: Counter[int] = Counter()
    event, end = replayer.event, replayer.end
    for row, (trace, count) in enumerate(zip(codes, counts, strict=True)):
        mid = net.initial
        produced, consumed, missing = initial_tokens, 0, 0
        used: list[int] = []
        last = len(trace) - 1
        for i, label in enumerate(trace):
            if label < 0:  # the model has no such activity: nothing can fire
                unknown[label] += count
                missing += 1
                consumed += 1
                continue
            rid = event(mid, label, trace[i + 1] if i < last else -1)
            record = records[rid]
            used.append(rid)
            mid = record.target
            produced += record.produced
            consumed += record.consumed
            missing += record.missing
        rid, rest = end(mid)
        record = records[rid]
        used.append(rid)
        produced += record.produced
        consumed += record.consumed
        missing += record.missing
        remaining = sum(net.markings[rest])
        per_variant[row] = (produced, consumed, missing, remaining)
        for rid in used:
            usage[rid] += count
        left[rest] += count

    places = np.zeros((net.n_places, 4), dtype=np.int64)
    transitions = np.zeros((net.n_transitions, 2), dtype=np.int64)
    total_cases = sum(counts)
    for p, tokens in enumerate(net.markings[net.initial]):
        places[p, 0] += tokens * total_cases
    for p, tokens in enumerate(net.markings[net.final]):
        places[p, 1] += tokens * total_cases
    for rid, weight in usage.items():
        record = records[rid]
        for t in record.fired:
            transitions[t, 0] += weight
            for p, w in net.pre[t]:
                places[p, 1] += w * weight
            for p, w in net.post[t]:
                places[p, 0] += w * weight
        for t in record.forced:
            transitions[t, 1] += weight
        for p, lack in record.missing_at:
            places[p, 2] += lack * weight
    for rest, weight in left.items():
        for p, tokens in enumerate(net.markings[rest]):
            if tokens:
                places[p, 3] += tokens * weight
    return per_variant, places, transitions, unknown


def compute_replay(log: EventLog, net: CompiledNet, max_silent_states: int) -> TokenReplay:
    """Token replay of ``log`` on an already compiled net."""
    if isinstance(max_silent_states, bool) or not isinstance(max_silent_states, int | np.integer):
        raise PieceError(f"max_silent_states must be an integer, got {max_silent_states!r}")
    if max_silent_states < 1:
        raise option_error(
            "max_silent_states", max_silent_states, "an integer >= 1", where="token_replay()"
        )
    repeated = [
        f"{net.labels[k]!r} ({len(group)} transitions)"
        for k, group in enumerate(net.by_label)
        if len(group) > 1
    ]
    if repeated and log.n_cases:
        more = f" and {len(repeated) - 3} more" if len(repeated) > 3 else ""
        shown = ", ".join(repeated[:3]) + more
        warnings.warn(
            f"token replay is not exact on this model: {shown} share a label, so replay has "
            "to guess which transition an event means and can report missing tokens for a "
            "case the model accepts. ia.conform.alignments(log, model=...) is exact (and "
            'fitness(..., method="alignments") is the default). Silence this with '
            'warnings.simplefilter("ignore", ia.conform.InexactReplayWarning).',
            InexactReplayWarning,
            stacklevel=_user_stacklevel(),
        )
    variants, counts, codes = variant_codes(log, net)
    per_variant, places, transitions, unknown = replay_variants(
        net, codes, counts.tolist(), max_silent_states
    )
    produced, consumed = per_variant[:, 0], per_variant[:, 1]
    missing, remaining = per_variant[:, 2], per_variant[:, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        left = np.where(consumed > 0, 1.0 - missing / np.maximum(consumed, 1), 1.0)
        right = np.where(produced > 0, 1.0 - remaining / np.maximum(produced, 1), 1.0)
    fit = 0.5 * left + 0.5 * right
    arrays: list[NDArray[Any]] = [
        counts.copy(),
        produced.copy(),
        consumed.copy(),
        missing.copy(),
        remaining.copy(),
        fit.astype(np.float64),
        np.array(log.case_ids),
        np.array(log.variant_index, dtype=np.int64),
        places,
        transitions,
    ]
    for arr in arrays:
        arr.flags.writeable = False
    return TokenReplay(
        variants=tuple(variants),
        counts=arrays[0],
        produced=arrays[1],
        consumed=arrays[2],
        missing=arrays[3],
        remaining=arrays[4],
        trace_fitness=arrays[5],
        case_ids=arrays[6],
        variant_index=arrays[7],
        place_names=net.place_names,
        place_counts=arrays[8],
        transition_names=net.transition_names,
        transition_labels=net.transition_labels,
        transition_counts=arrays[9],
        unknown={log.activities[-1 - code]: n for code, n in sorted(unknown.items(), reverse=True)},
        net=net.net.copy(),
    )


@piece
def token_replay(log: EventLog, /, *, model: Model, max_silent_states: int = 10_000) -> TokenReplay:
    """Replay every case on a process model, counting tokens.

    Each distinct variant is replayed once; a (marking, activity) pair that was seen
    before costs one dictionary lookup, so even logs with millions of events replay in
    seconds.

    Parameters
    ----------
    log
        The event log.
    model
        A :class:`~intarsia.models.PetriNet`, or a :class:`~intarsia.models.ProcessTree`,
        :class:`~intarsia.models.DFG`, :class:`~intarsia.models.HeuristicsNet` or
        :class:`~intarsia.models.BPMN`, which is converted once with
        :func:`intarsia.convert.to_petri`.
    max_silent_states
        How many markings the search through silent transitions may visit before an
        event is declared not replayable (and fired with missing tokens).

    Returns
    -------
    TokenReplay
        Token counters and fitness per variant and per case, diagnostics per place and
        per transition, and the log-level ``fitness``.

    Notes
    -----
    An event whose activity the model does not contain cannot fire anything. It is booked
    as one missing and one consumed token (reported in ``unknown``), so a log full of
    foreign activities does not look fitting.

    Token replay is a heuristic: it never takes a decision back. It is reliable on models
    in which every activity labels one transition. When several transitions share a
    label it has to guess: in a test on random process trees with duplicate labels it
    called 387 of 480 traces fitting that the model accepts (it never called a deviating
    trace fitting), and :class:`InexactReplayWarning` is raised once per call on such a
    model. Silent transitions that compete for a token, as in the nets that
    :func:`intarsia.discover.heuristics` yields, can mislead it in the same way.
    :func:`alignments` is exact.

    Warns
    -----
    InexactReplayWarning
        If several transitions of the model carry the same label.

    Examples
    --------
    >>> import intarsia as ia
    >>> model = ia.seq("a", ia.par("b", "c"), "d")
    >>> log = ia.EventLog.from_text("abcd*3, acbd, abd, abcbd")
    >>> result = ia.conform.token_replay(log, model=model)
    >>> result
    TokenReplay(6 cases · fitness 0.9444 · 4 fitting · produced 36 · consumed 36 · missing 2 ·
    remaining 2)
    >>> result.variant_table().select("variant", "produced", "consumed", "missing", "remaining")
    variant          produced  consumed  missing  remaining
    ⟨a, b, c, d⟩            6         6        0          0
    ⟨a, b, c, b, d⟩         7         7        1          1
    ⟨a, b, d⟩               5         5        1          1
    ⟨a, c, b, d⟩            6         6        0          0
    [4 rows × 5 columns]
    >>> result.places().head(2)
    place  produced  consumed  missing  remaining
    p3            6         7        1          0
    p4            6         5        0          1
    [2 rows × 5 columns]
    """
    net = compile_model(model, "token_replay()")
    return compute_replay(log, net, max_silent_states)
