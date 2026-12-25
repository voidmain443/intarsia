"""Optimal alignments of traces and a Petri net (Adriansyah, van Dongen, van der Aalst).

An alignment pairs the events of a trace with the transitions of a run of the model. Each
pair is a *move*: synchronous (event and transition agree), log-only (the event has no
counterpart), or model-only (the model does something the trace lacks; free when the
transition is silent). The alignment is optimal when no other run of the model explains
the trace more cheaply.

The search is A* on the synchronous product of the trace and the net. There is no LP
solver in intarsia, so the heuristic is structural (see :meth:`CompiledNet.bounds`): for a
marking ``m`` and a label ``a`` it knows the fewest (``least``) and the most (``most``)
``a``-firings any completion from ``m`` can contain. With ``rest[a]`` occurrences of ``a``
left in the trace, at least ``rest[a] - most[a]`` of them must be log moves and at least
``least[a] - rest[a]`` firings must be model moves. Summed over labels this is an
admissible and consistent bound, so the first time the goal is taken from the queue its
cost is optimal.

Three more things keep the search small without giving up exactness. Among states of
equal cost the queue prefers the one with the fewest steps left, so plateaus of free
silent moves are crossed straight towards the end instead of being flooded. The heuristic
of a marking is evaluated lazily, when one of its states is about to be expanded, because
most generated states never are. And a silent
transition that is the only consumer of its input places is fired at once, alone (see
:meth:`CompiledNet.forced_step`), which removes the interleavings of the AND-splits and
AND-joins that model conversions introduce.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple, TypeAlias

import numpy as np
from numpy.typing import NDArray

from intarsia.conform._net import (
    DEFAULT_MAX_STATES,
    CompiledNet,
    Model,
    compile_model,
    variant_codes,
)
from intarsia.core._text import count_noun, format_grid
from intarsia.core.errors import ModelError, PieceError, SearchBudgetError
from intarsia.core.log import EventLog
from intarsia.core.options import option_error
from intarsia.core.piece import piece
from intarsia.core.result import Result
from intarsia.core.table import COUNT, SHARE, Table
from intarsia.models.petri import PetriNet

__all__ = ["SKIP", "Alignments", "Move", "MoveCosts", "alignments"]

SKIP = ">>"
"""Shown on the side of a move that does not advance."""

Number: TypeAlias = int | float
CostSpec: TypeAlias = Number | Mapping[str | None, Number]


class Move(NamedTuple):
    """One step of an alignment.

    Attributes
    ----------
    log
        Activity of the event, or ``None`` when the log does not move.
    model
        Label of the fired transition; ``None`` when the model does not move or the
        transition is silent.
    transition
        Name of the fired transition, or ``None`` when the model does not move.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("axb")
    >>> result = ia.conform.alignments(log, model=ia.seq("a", "b", "c"))
    >>> [(str(move), move.kind) for move in result.alignments[0]]
    [('(a, a)', 'sync'), ('(x, >>)', 'log'), ('(b, b)', 'sync'), ('(>>, c)', 'model')]
    >>> result.alignments[0][3]
    Move(log=None, model='c', transition='c')
    """

    log: str | None
    model: str | None
    transition: str | None

    @property
    def kind(self) -> str:
        """``"sync"``, ``"log"`` (log-only), ``"model"`` (model-only) or ``"silent"``."""
        if self.transition is None:
            return "log"
        if self.log is not None:
            return "sync"
        return "silent" if self.model is None else "model"

    def __str__(self) -> str:
        left = SKIP if self.log is None else self.log
        if self.transition is None:
            right = SKIP
        else:
            right = "τ" if self.model is None else self.model
        return f"({left}, {right})"


@dataclass(frozen=True)
class MoveCosts:
    """What each kind of move costs.

    ``log``, ``model`` and ``sync`` are either one number for every activity or a mapping
    ``{activity: cost}``; in a mapping the key ``None`` sets the cost of the activities it
    does not mention (otherwise 1 for ``log`` and ``model``, 0 for ``sync``). Costs must
    be finite and not negative. When all of them are integers, alignment costs are exact
    integers.

    Parameters
    ----------
    log
        Cost of a log-only move: an event the model cannot explain.
    model
        Cost of a model-only move on a visible transition: an activity the model demands
        and the trace lacks.
    sync
        Cost of a synchronous move.
    silent
        Cost of firing a silent transition.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.conform.MoveCosts(model={"pay": 10}, log=2)
    MoveCosts(log=2, model={'pay': 10}, sync=0, silent=0)
    """

    log: CostSpec = 1
    model: CostSpec = 1
    sync: CostSpec = 0
    silent: Number = 0

    def __post_init__(self) -> None:
        for name in ("log", "model", "sync"):
            spec = getattr(self, name)
            if isinstance(spec, Mapping):
                object.__setattr__(self, name, dict(spec))
                values = list(spec.values())
            else:
                values = [spec]
            for value in values:
                _check_cost(value, name)
        _check_cost(self.silent, "silent")

    def _of(self, name: str, activity: str) -> Number:
        spec: CostSpec = getattr(self, name)
        if isinstance(spec, Mapping):
            fallback = spec.get(None, 0 if name == "sync" else 1)
            return spec.get(activity, fallback)
        return spec

    def log_cost(self, activity: str, /) -> Number:
        """Cost of a log-only move on ``activity``."""
        return self._of("log", activity)

    def model_cost(self, activity: str, /) -> Number:
        """Cost of a model-only move on a transition labelled ``activity``."""
        return self._of("model", activity)

    def sync_cost(self, activity: str, /) -> Number:
        """Cost of a synchronous move on ``activity``."""
        return self._of("sync", activity)

    @property
    def integral(self) -> bool:
        """Whether every cost is an integer."""
        values: list[Any] = [self.silent]
        for name in ("log", "model", "sync"):
            spec = getattr(self, name)
            values.extend(spec.values() if isinstance(spec, Mapping) else [spec])
        return all(isinstance(v, int | np.integer) or float(v).is_integer() for v in values)


def _check_cost(value: object, name: str) -> None:
    ok = isinstance(value, int | float | np.integer | np.floating) and not isinstance(value, bool)
    if not ok or not math.isfinite(float(value)) or float(value) < 0:  # type: ignore[arg-type]
        raise PieceError(
            f"move costs must be finite numbers >= 0, got {name}={value!r}; for example "
            "MoveCosts(log=1, model={'pay': 5})"
        )


def as_costs(costs: MoveCosts | Mapping[str, Any] | None) -> MoveCosts:
    """Accept ``None``, a :class:`MoveCosts` or a ``{"log": ..., "model": ...}`` mapping."""
    if costs is None:
        return MoveCosts()
    if isinstance(costs, MoveCosts):
        return costs
    if isinstance(costs, Mapping):
        unknown = set(costs) - {"log", "model", "sync", "silent"}
        if unknown:
            raise PieceError(
                f"costs has no entry {sorted(map(str, unknown))[0]!r}; the kinds of moves are "
                "'log', 'model', 'sync' and 'silent', e.g. costs={'model': {'pay': 5}}"
            )
        return MoveCosts(**costs)
    raise PieceError(f"costs must be a MoveCosts or a mapping, got {type(costs).__name__}")


class _Costs:
    """Move costs resolved against one compiled net."""

    def __init__(self, net: CompiledNet, costs: MoveCosts) -> None:
        self.spec = costs
        self.integral = costs.integral

        def number(value: Number) -> Number:
            return int(value) if self.integral else float(value)

        self.number = number
        labels = net.transition_labels
        self.model: list[Number] = [
            number(costs.silent if label is None else costs.model_cost(label)) for label in labels
        ]
        self.sync: list[Number] = [
            number(0 if label is None else costs.sync_cost(label)) for label in labels
        ]
        self.log_by_label = np.array([float(costs.log_cost(a)) for a in net.labels], dtype=float)
        self.model_by_label = np.array(
            [float(costs.model_cost(a)) for a in net.labels], dtype=float
        )

    def log(self, variant: tuple[str, ...]) -> list[Number]:
        return [self.number(self.spec.log_cost(activity)) for activity in variant]


_MISSING: Any = object()
_INF = math.inf
# a hair below 1 keeps a floating-point heuristic admissible despite rounding
_SLACK = 1.0 - 1e-9


def search(
    net: CompiledNet,
    codes: list[int],
    log_costs: list[Number],
    costs: _Costs,
    max_states: int,
) -> tuple[Number, list[tuple[int, int]], int] | None:
    """A* over the synchronous product of one trace and the net.

    Returns ``(cost, path, expanded)`` where ``path`` lists ``(transition, position)``
    pairs: ``transition`` is ``-1`` for a log move and ``position`` is the index of the
    consumed event or ``-1`` for a model move. ``None`` means the final marking cannot be
    reached at all. Raises :class:`SearchBudgetError` beyond ``max_states`` expansions.
    """
    n = len(codes)
    width = n + 1
    n_labels = len(net.labels)

    # rest[i, a]: occurrences of label a at positions >= i; unknown[i]: cost of the events
    # at positions >= i whose label the model does not know (always log moves)
    rest = np.zeros((width, n_labels), dtype=np.float64)
    unknown = np.zeros(width, dtype=np.float64)
    if n:
        code_arr = np.array(codes, dtype=np.int64)
        known = code_arr >= 0
        hits = np.zeros((n, n_labels), dtype=np.float64)
        hits[np.nonzero(known)[0], code_arr[known]] = 1.0
        rest[:n] = hits[::-1].cumsum(axis=0)[::-1]
        outside = np.where(known, 0.0, np.array(log_costs, dtype=np.float64))
        unknown[:n] = outside[::-1].cumsum()[::-1]
    log_vec, model_vec, integral = costs.log_by_label, costs.model_by_label, costs.integral
    rows: dict[int, list[Number] | None] = {}
    shared: dict[bytes, list[Number]] = {}  # markings with equal bounds share a row

    def row(mid: int) -> list[Number] | None:
        bounds = net.marking_bounds(mid)
        if bounds is None:
            rows[mid] = None
            return None
        low, high, _, key, _ = bounds
        out = shared.get(key)
        if out is None:
            values = (
                np.maximum(rest - high, 0.0) @ log_vec
                + np.maximum(low - rest, 0.0) @ model_vec
                + unknown
            )
            if integral:
                out = np.rint(values).astype(np.int64).tolist()
            else:
                out = (values * _SLACK).tolist()
            shared[key] = out
        rows[mid] = out
        return out

    start = net.initial * width
    goal = net.final * width + n
    first = row(net.initial)
    if first is None:
        return None
    origin = net.marking_bounds(net.initial)
    assert origin is not None
    best: dict[int, Number] = {start: 0}
    parent: dict[int, tuple[int, int]] = {}
    # queue entries: (f, tie, state, g). ``f`` may be provisional (see below). ``tie`` is
    # (rough step distance of the marking) - (events consumed): among states of equal
    # cost the one with the fewest steps to go comes first.
    heap: list[tuple[Number, int, int, Number]] = [(first[0], int(origin[2]), start, 0)]
    push, pop = heapq.heappush, heapq.heappop
    steps, visible, forced_step = net.steps, net.visible_steps, net.forced_step
    model_cost, sync_cost, step_change = costs.model, costs.sync, net.step_change
    get_row, get_best = rows.get, best.get
    # A cheap bound for a marking whose heuristic has not been computed yet: firing ``t``
    # lowers the ``most`` potential of the labels in ``drops[t]`` by a known amount, and
    # the events of those labels that no longer fit must become log moves. This is a part
    # of the full heuristic, so it never overestimates; it keeps the many "skip" branches
    # of an optional activity that the trace still contains out of the queue's front.
    drops, known_bounds = net.drops, net._marking_bounds
    rest_rows: list[list[float]] = rest.tolist()
    log_list: list[float] = log_vec.tolist()
    unknown_list: list[float] = unknown.tolist()

    def partial(lowered: tuple[tuple[int, float], ...], high: list[float], at: int) -> Number:
        left = rest_rows[at]
        extra = unknown_list[at]
        for label, change in lowered:
            lack = left[label] - (high[label] + change)
            if lack > 0:
                extra += lack * log_list[label]
        return int(extra) if integral else extra * _SLACK

    expanded = 0
    found = False
    while heap:
        f, tie, state, g = pop(heap)
        if g > best[state]:
            continue
        mid, i = divmod(state, width)
        # The heuristic of a marking is computed only when one of its states reaches the
        # top of the queue. Until then the state waits with the f of its parent, which is
        # a lower bound because the heuristic is consistent.
        hrow = get_row(mid, _MISSING)
        if hrow is _MISSING:
            hrow = row(mid)
        if hrow is None:
            continue  # the marking can never reach the final marking
        exact = g + hrow[i]
        if exact > f:
            push(heap, (exact, tie, state, g))
            continue
        if state == goal:
            found = True
            break
        expanded += 1
        if expanded > max_states:
            raise SearchBudgetError(str(expanded - 1))
        entry = known_bounds[mid]
        assert entry is not None
        high_here = entry[4]
        forced = forced_step(mid)
        if forced is not None:
            moves: tuple[tuple[int, int], ...] = (forced,)
        else:
            moves = steps(mid)
            if i < n:
                # log move
                target = state + 1
                cost = g + log_costs[i]
                if cost < get_best(target, _INF):
                    best[target] = cost
                    parent[target] = (state, -1)
                    push(heap, (cost + hrow[i + 1], tie - 1, target, cost))
                code = codes[i]
                if code >= 0:
                    for t, m2 in visible(mid).get(code, ()):
                        target = m2 * width + i + 1
                        cost = g + sync_cost[t]
                        if cost < get_best(target, _INF):
                            other = get_row(m2, _MISSING)
                            if other is None:
                                continue
                            best[target] = cost
                            parent[target] = (state, t)
                            if other is _MISSING:
                                bound = exact if exact > cost else cost
                                lowered = drops[t]
                                if lowered:
                                    rough = cost + partial(lowered, high_here, i + 1)
                                    if rough > bound:
                                        bound = rough
                            else:
                                bound = cost + other[i + 1]
                            push(heap, (bound, tie + step_change[t] - 1, target, cost))
        for t, m2 in moves:
            target = m2 * width + i
            cost = g + model_cost[t]
            if cost < get_best(target, _INF):
                other = get_row(m2, _MISSING)
                if other is None:
                    continue
                best[target] = cost
                parent[target] = (state, t)
                if other is _MISSING:
                    bound = exact if exact > cost else cost
                    lowered = drops[t]
                    if lowered:
                        rough = cost + partial(lowered, high_here, i)
                        if rough > bound:
                            bound = rough
                else:
                    bound = cost + other[i]
                push(heap, (bound, tie + step_change[t], target, cost))
    if not found:
        return None
    path: list[tuple[int, int]] = []
    state = goal
    while state != start:
        previous, t = parent[state]
        moved = state % width != previous % width
        path.append((t, previous % width if moved else -1))
        state = previous
    path.reverse()
    return best[goal], path, expanded


def _moves(
    net: CompiledNet, variant: tuple[str, ...], path: list[tuple[int, int]]
) -> tuple[Move, ...]:
    names, labels = net.transition_names, net.transition_labels
    return tuple(
        Move(
            None if position < 0 else variant[position],
            None if t < 0 else labels[t],
            None if t < 0 else names[t],
        )
        for t, position in path
    )


def _show_variant(variant: tuple[str, ...], limit: int = 8) -> str:
    shown = ", ".join(variant[:limit])
    return f"⟨{shown}{', …' if len(variant) > limit else ''}⟩ ({len(variant)} events)"


@dataclass(frozen=True, eq=False, repr=False)
class Alignments(Result):
    """Optimal alignments of the variants of a log, broadcast to its cases.

    Created by :func:`alignments`; see there for a runnable example.

    Attributes
    ----------
    variants
        The distinct traces of the log, most frequent first (as in
        :meth:`EventLog.variants`).
    counts
        Cases per variant.
    alignments
        One optimal alignment per variant: a tuple of :class:`Move`.
    costs
        Cost of each alignment (``int64`` when all move costs are integers).
    worst_costs
        Cost of the trivial alignment of each variant: every event a log move, plus the
        cheapest run of the model on its own (``model_cost``).
    trace_fitness
        ``1 - cost / worst_cost`` per variant (1 when the worst cost is 0).
    states
        Search states expanded per variant: the price of the answer.
    case_ids, variant_index
        The cases of the log and the variant each one follows.
    model_cost
        Cost of aligning the empty trace: the cheapest complete run of the model.
    move_costs
        The :class:`MoveCosts` used.
    net
        The Petri net that was aligned against (a converted copy for other model types).

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc*2, ac")
    >>> result = ia.conform.alignments(log, model=ia.seq("a", "b", "c"))
    >>> result
    Alignments(3 cases · 2 variants · fitness 0.9412 · 2 fitting · cost 1)
    >>> result.fitness == 1 - 1 / 17, result.costs.tolist(), result.fitting.tolist()
    (True, [0, 1], [True, True, False])
    """

    variants: tuple[tuple[str, ...], ...]
    counts: NDArray[np.int64]
    alignments: tuple[tuple[Move, ...], ...]
    costs: NDArray[Any]
    worst_costs: NDArray[Any]
    trace_fitness: NDArray[np.float64]
    states: NDArray[np.int64]
    case_ids: NDArray[Any]
    variant_index: NDArray[np.int64]
    model_cost: Number
    move_costs: MoveCosts
    net: PetriNet = field(repr=False)

    __array_ufunc__ = None

    # ------------------------------------------------------------------ summary

    @property
    def n_cases(self) -> int:
        """Number of cases."""
        return int(self.case_ids.shape[0])

    @property
    def n_variants(self) -> int:
        """Number of variants."""
        return len(self.variants)

    @property
    def cost(self) -> Number:
        """Total alignment cost over all cases."""
        total = (self.costs * self.counts).sum() if self.n_variants else 0
        return total.item() if isinstance(total, np.generic) else total

    @property
    def fitness(self) -> float:
        """Log fitness: ``1 - total cost / total worst-case cost`` (``nan`` for no cases)."""
        if not self.n_cases:
            return math.nan
        worst = float((self.worst_costs * self.counts).sum())
        return 1.0 if worst == 0 else 1.0 - float(self.cost) / worst

    @property
    def mean_trace_fitness(self) -> float:
        """Average of the per-case fitness values (``nan`` for no cases)."""
        if not self.n_cases:
            return math.nan
        return float((self.trace_fitness * self.counts).sum() / self.n_cases)

    @property
    def fitting(self) -> NDArray[np.bool_]:
        """Per case: whether its alignment has cost 0."""
        mask: NDArray[np.bool_] = (self.costs == 0)[self.variant_index]
        mask.flags.writeable = False
        return mask

    @property
    def share_fitting(self) -> float:
        """Fraction of cases the model replays perfectly (``nan`` for no cases)."""
        return float(self.fitting.mean()) if self.n_cases else math.nan

    # ------------------------------------------------------------------ tables

    def _move_counts(self) -> NDArray[np.int64]:
        out = np.zeros((self.n_variants, 4), dtype=np.int64)
        column = {"sync": 0, "log": 1, "model": 2, "silent": 3}
        for row, alignment in enumerate(self.alignments):
            for move in alignment:
                out[row, column[move.kind]] += 1
        return out

    def variant_table(self) -> Table:
        """One row per variant: cases, cost, fitness, move counts and the alignment."""
        kinds = self._move_counts()
        return Table(
            {
                "variant": list(self.variants),
                "cases": self.counts,
                "cost": self.costs,
                "fitness": self.trace_fitness,
                "sync_moves": kinds[:, 0],
                "log_moves": kinds[:, 1],
                "model_moves": kinds[:, 2],
                "states": self.states,
                "alignment": [" ".join(map(str, a)) for a in self.alignments],
            },
            units={
                "cases": COUNT,
                "sync_moves": COUNT,
                "log_moves": COUNT,
                "model_moves": COUNT,
                "states": COUNT,
            },
        )

    def table(self) -> Table:
        """One row per case.

        Columns: ``case_id``, ``cost``, ``fitness``, ``fitting``, ``sync_moves``,
        ``log_moves``, ``model_moves`` (visible model-only moves) and ``variant`` (row of
        :meth:`variant_table`).
        """
        kinds, at = self._move_counts(), self.variant_index
        return Table(
            {
                "case_id": self.case_ids,
                "cost": self.costs[at],
                "fitness": self.trace_fitness[at],
                "fitting": (self.costs == 0)[at],
                "sync_moves": kinds[at, 0],
                "log_moves": kinds[at, 1],
                "model_moves": kinds[at, 2],
                "variant": at,
            },
            units={"sync_moves": COUNT, "log_moves": COUNT, "model_moves": COUNT},
        )

    def moves(self) -> Table:
        """Move statistics per activity, counted over cases.

        Columns: ``activity``; ``synchronous`` (log and model agreed); ``skipped``
        (model-only moves: the model required the activity and the case lacks it);
        ``inserted`` (log-only moves: the case did it where the model had no room for
        it); ``deviation_share``, the deviating moves among all moves on the activity.
        Sorted by deviating moves, then by name.
        """
        tally: dict[str, list[int]] = {}
        for alignment, count in zip(self.alignments, self.counts.tolist(), strict=True):
            for move in alignment:
                kind = move.kind
                if kind == "silent":
                    continue
                activity = move.log if kind != "model" else move.model
                assert activity is not None
                entry = tally.setdefault(activity, [0, 0, 0])
                entry[("sync", "model", "log").index(kind)] += count
        order = sorted(tally, key=lambda a: (-(tally[a][1] + tally[a][2]), a))
        rows = np.array([tally[a] for a in order], dtype=np.int64).reshape(len(order), 3)
        total = rows.sum(axis=1)
        return Table(
            {
                "activity": np.array(order, dtype=str),
                "synchronous": rows[:, 0],
                "skipped": rows[:, 1],
                "inserted": rows[:, 2],
                "deviation_share": (rows[:, 1] + rows[:, 2]) / np.maximum(total, 1),
            },
            units={
                "synchronous": COUNT,
                "skipped": COUNT,
                "inserted": COUNT,
                "deviation_share": SHARE,
            },
        )

    def deviations(self) -> Table:
        """The deviation patterns, most common first.

        A pattern is a kind of deviation on an activity: ``"skipped"`` (model-only move)
        or ``"inserted"`` (log-only move). Columns: ``deviation``, ``activity``, ``cases``
        (cases showing the pattern at least once), ``share`` (of all cases),
        ``occurrences`` (moves). Sorted by cases, occurrences, then name.
        """
        cases: Counter[tuple[str, str]] = Counter()
        occurrences: Counter[tuple[str, str]] = Counter()
        for alignment, count in zip(self.alignments, self.counts.tolist(), strict=True):
            here: Counter[tuple[str, str]] = Counter()
            for move in alignment:
                kind = move.kind
                if kind == "log":
                    assert move.log is not None
                    here["inserted", move.log] += 1
                elif kind == "model":
                    assert move.model is not None
                    here["skipped", move.model] += 1
            for key, times in here.items():
                cases[key] += count
                occurrences[key] += times * count
        order = sorted(cases, key=lambda k: (-cases[k], -occurrences[k], k[1], k[0]))
        n = max(self.n_cases, 1)
        return Table(
            {
                "deviation": np.array([k[0] for k in order], dtype=str),
                "activity": np.array([k[1] for k in order], dtype=str),
                "cases": np.array([cases[k] for k in order], dtype=np.int64),
                "share": np.array([cases[k] / n for k in order], dtype=np.float64),
                "occurrences": np.array([occurrences[k] for k in order], dtype=np.int64),
            },
            units={"cases": COUNT, "share": SHARE, "occurrences": COUNT},
        )

    def alignment_of(self, case_id: Any, /) -> tuple[Move, ...]:
        """Return the alignment of the case with id ``case_id``."""
        hits = np.nonzero(self.case_ids == case_id)[0]
        if not hits.shape[0]:
            raise option_error(
                "case_id", case_id, "the id of a case of the aligned log", where="alignment_of()"
            )
        return self.alignments[int(self.variant_index[hits[0]])]

    def show(self, variant: int = 0, /) -> str:
        """Render the alignment of a variant as two aligned rows (log above model)."""
        if not 0 <= variant < self.n_variants:
            raise option_error(
                "variant",
                variant,
                f"a row of variant_table(), 0 to {self.n_variants - 1}",
                where="show()",
            )
        moves = self.alignments[variant]
        top = ["log", *(SKIP if m.log is None else m.log for m in moves)]
        bottom = ["model"]
        for m in moves:
            bottom.append(SKIP if m.transition is None else ("τ" if m.model is None else m.model))
        lines = format_grid(top, [bottom], [False] * len(top))
        return "\n".join(lines)

    def model_trace(self, variant: int, /) -> tuple[str, ...]:
        """The visible activities of the model run a variant was aligned to."""
        return tuple(m.model for m in self.alignments[variant] if m.model is not None)

    def __repr__(self) -> str:
        if not self.n_cases:
            return "Alignments(0 cases)"
        return (
            f"Alignments({count_noun(self.n_cases, 'case')} · "
            f"{count_noun(self.n_variants, 'variant')} · fitness {self.fitness:.4f} · "
            f"{int(self.fitting.sum()):,} fitting · cost {self.cost:,})"
        )


def _budget_message(
    net: CompiledNet,
    variant: tuple[str, ...],
    done: int,
    counts: list[int],
    max_states: int,
) -> str:
    """What happened, how far the work got and what to do, most useful advice first."""
    from intarsia.conform._checks import _unbounded_witness

    total = len(counts)
    progress = (
        f"{count_noun(done, 'variant')} of {total:,} "
        f"({sum(counts[:done]):,} of {count_noun(sum(counts), 'case')}) were aligned before it"
    )
    raise_it = (
        f"raise the budget: alignments(log, model=..., max_states={max_states * 10:_}) "
        "(time and memory grow with it)"
    )
    replay = (
        "if you only need a fitness number, ia.conform.fitness(log, model=..., "
        'method="token_replay") is approximate and always fast'
    )
    filter_it = (
        "align the frequent behaviour only: log | ia.filters.top_variants(k=...) | "
        "ia.conform.alignments(model=...)"
    )
    if _unbounded_witness(net.net, 5_000) is not None:
        reason = (
            "The model is not bounded: some run keeps adding tokens, so the search has no "
            "end to reach (ia.conform.soundness(model) shows the run)"
        )
        advice = [
            "repair or replace the model; ia.discover.inductive(log) always gives a sound one",
            replay,
            raise_it,
            filter_it,
        ]
    else:
        reason = (
            "The trace deviates a lot from the model, or the model has many optional or "
            "concurrent parts"
        )
        advice = [
            raise_it,
            replay,
            "simplify the model, e.g. discover it with a noise threshold "
            "(ia.discover.inductive(log, noise=0.2)), or check it with ia.conform.soundness",
            filter_it,
        ]
    steps = "; ".join(f"({k}) {text}" for k, text in enumerate(advice, start=1))
    return (
        f"aligning variant {done + 1:,} of {total:,}, {_show_variant(variant)}, needed more "
        f"than max_states={max_states:,} search states; {progress}. {reason}. What to do, "
        f"most useful first: {steps}."
    )


def align_variants(
    net: CompiledNet,
    variants: list[tuple[str, ...]],
    codes: list[list[int]],
    costs: MoveCosts,
    max_states: int,
    counts: list[int] | None = None,
) -> tuple[Number, list[Number], list[list[tuple[int, int]]], list[int], list[Number]]:
    """Align every variant; returns model cost, costs, paths, expansions, worst costs."""
    if isinstance(max_states, bool) or not isinstance(max_states, int | np.integer):
        raise PieceError(f"max_states must be an integer, got {max_states!r}")
    if max_states < 1:
        raise option_error("max_states", max_states, "an integer >= 1", where="alignments()")
    resolved = _Costs(net, costs)
    try:
        empty = search(net, [], [], resolved, max_states)
    except SearchBudgetError:
        raise SearchBudgetError(
            f"no complete run of the model was found within max_states={max_states:,}: the "
            "final marking may be unreachable in an unbounded net. Check the model with "
            "ia.conform.soundness(net), or raise the budget with alignments(log, model=..., "
            "max_states=...)"
        ) from None
    if empty is None:
        raise ModelError(
            "the final marking of the model cannot be reached from its initial marking, so "
            "no trace can be aligned with it. Set net.initial_marking / net.final_marking, "
            "or inspect the net with ia.conform.soundness(net)"
        )
    model_cost = empty[0]
    out_costs: list[Number] = []
    paths: list[list[tuple[int, int]]] = []
    expansions: list[int] = []
    worst: list[Number] = []
    for variant, code in zip(variants, codes, strict=True):
        log_costs = resolved.log(variant)
        trivial = model_cost + sum(log_costs)
        try:
            result = search(net, code, log_costs, resolved, max_states)
        except SearchBudgetError:
            raise SearchBudgetError(
                _budget_message(
                    net, variant, len(out_costs), counts or [1] * len(variants), max_states
                )
            ) from None
        assert result is not None  # the trivial alignment always exists
        out_costs.append(result[0])
        paths.append(result[1])
        expansions.append(result[2])
        worst.append(trivial)
    return model_cost, out_costs, paths, expansions, worst


def compute_alignments(
    log: EventLog, net: CompiledNet, costs: MoveCosts, max_states: int
) -> Alignments:
    """Alignments of ``log`` against an already compiled net."""
    variants, counts, codes = variant_codes(log, net)
    model_cost, raw_costs, paths, expansions, worst = align_variants(
        net, variants, codes, costs, max_states, counts.tolist()
    )
    dtype: Any = np.int64 if costs.integral else np.float64
    cost_arr = np.array(raw_costs, dtype=dtype)
    worst_arr = np.array(worst, dtype=dtype)
    with np.errstate(divide="ignore", invalid="ignore"):
        fit = np.where(worst_arr > 0, 1.0 - cost_arr / np.where(worst_arr > 0, worst_arr, 1), 1.0)
    arrays: list[NDArray[Any]] = [
        counts.copy(),
        cost_arr,
        worst_arr,
        fit.astype(np.float64),
        np.array(expansions, dtype=np.int64),
        np.array(log.case_ids),
        np.array(log.variant_index, dtype=np.int64),
    ]
    for arr in arrays:
        arr.flags.writeable = False
    return Alignments(
        variants=tuple(variants),
        counts=arrays[0],
        alignments=tuple(_moves(net, v, p) for v, p in zip(variants, paths, strict=True)),
        costs=arrays[1],
        worst_costs=arrays[2],
        trace_fitness=arrays[3],
        states=arrays[4],
        case_ids=arrays[5],
        variant_index=arrays[6],
        model_cost=model_cost,
        move_costs=costs,
        net=net.net.copy(),
    )


@piece
def alignments(
    log: EventLog,
    /,
    *,
    model: Model,
    costs: MoveCosts | Mapping[str, Any] | None = None,
    max_states: int = DEFAULT_MAX_STATES,
) -> Alignments:
    """Compute an optimal alignment of every case with a process model.

    Each distinct variant is aligned once and the result is shared by its cases. The
    search is exact: the returned cost is the minimum over all complete runs of the model
    (from its initial to its final marking).

    Parameters
    ----------
    log
        The event log.
    model
        A :class:`~intarsia.models.PetriNet`, or a :class:`~intarsia.models.ProcessTree`,
        :class:`~intarsia.models.DFG`, :class:`~intarsia.models.HeuristicsNet` or
        :class:`~intarsia.models.BPMN`, which is converted once with
        :func:`intarsia.convert.to_petri`.
    costs
        A :class:`MoveCosts`, or a mapping with any of the keys ``"log"``, ``"model"``,
        ``"sync"``, ``"silent"``. Default: log and model moves cost 1, synchronous and
        silent moves cost 0.
    max_states
        Budget of search states expanded *per variant* (default 50,000). Exceeding it
        raises :class:`~intarsia.core.SearchBudgetError`, which names the variant, says how
        many variants were done and what to do, instead of running on. The default lets
        a search that is going nowhere stop after a few seconds; a variant of a sound
        model usually needs a few hundred states, so needing more mostly means that the
        model is unbounded or has very many optional parts.

    Returns
    -------
    Alignments
        Per-variant alignments, costs and fitness, with ``table()`` (per case),
        ``moves()``, ``deviations()`` and ``fitness``.

    Raises
    ------
    ModelError
        If the model has no complete run at all.
    SearchBudgetError
        If a variant needs more than ``max_states`` search states.

    Examples
    --------
    >>> import intarsia as ia
    >>> model = ia.seq("a", ia.xor("b", "c"), "d")
    >>> log = ia.EventLog.from_text("abd*3, acd, ad, abxd")
    >>> result = ia.conform.alignments(log, model=model)
    >>> result
    Alignments(6 cases · 4 variants · fitness 0.9444 · 4 fitting · cost 2)
    >>> print(result.show(3))
    log    a  >>  d
    model  a  b   d
    >>> result.deviations()
    deviation  activity  cases  share  occurrences
    skipped    b             1  16.7%            1
    inserted   x             1  16.7%            1
    [2 rows × 5 columns]
    >>> (log | ia.conform.alignments(model=model, costs={"log": {"x": 3}})).cost
    4
    """
    net = compile_model(model, "alignments()")
    return compute_alignments(log, net, as_costs(costs), max_states)
