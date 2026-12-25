"""Checks that need no search: footprint comparison, DFG conformance and soundness."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.convert import reachability_graph, to_petri
from intarsia.core._text import count_noun
from intarsia.core.errors import ModelError, PieceError
from intarsia.core.log import EventLog
from intarsia.core.options import option_error
from intarsia.core.piece import piece
from intarsia.core.result import Result
from intarsia.core.table import COUNT, Table
from intarsia.discover import CHOICE, Footprints, footprints
from intarsia.models.bpmn import BPMN
from intarsia.models.dfg import DFG
from intarsia.models.heuristics import HeuristicsNet
from intarsia.models.petri import Marking, PetriNet
from intarsia.models.tree import ProcessTree

__all__ = [
    "DFGConformance",
    "FootprintConformance",
    "Soundness",
    "dfg_conformance",
    "footprint_conformance",
    "soundness",
]


# ---------------------------------------------------------------------- footprints


@dataclass(frozen=True, eq=False, repr=False)
class FootprintConformance(Result):
    """Result of :func:`footprint_conformance`; see there for a runnable example.

    Attributes
    ----------
    fitness
        ``1 - differing cells / all cells`` of the two footprint matrices (1 when there
        are no activities at all). Also ``float(result)``.
    activities
        The activities of the log and the model together, sorted.
    log, model
        The two :class:`~intarsia.discover.Footprints`.
    n_differences
        Number of cells (ordered pairs of activities) on which they disagree.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc, acb")
    >>> result = ia.conform.footprint_conformance(log, model=ia.seq("a", "b", "c"))
    >>> result
    FootprintConformance(0.5556 · 4 of 9 cells differ)
    >>> result.fitness == 1 - 4 / 9, result.n_differences
    (True, 4)
    """

    fitness: float
    activities: tuple[str, ...]
    log: Footprints = field(repr=False)
    model: Footprints = field(repr=False)
    n_differences: int = 0

    __array_ufunc__ = None

    def __float__(self) -> float:
        return self.fitness

    def _relation(self, side: Footprints, a: str, b: str) -> str:
        known = side.activities
        return side.relation(a, b) if a in known and b in known else CHOICE

    def table(self) -> Table:
        """The differing cells: ``a``, ``b``, and the relation of ``a`` to ``b`` on each side.

        An activity one side does not know is in the ``#`` relation with everything there.
        """
        rows = [
            (a, b, left, right)
            for a in self.activities
            for b in self.activities
            if (left := self._relation(self.log, a, b))
            != (right := self._relation(self.model, a, b))
        ]
        return Table(
            {
                "a": np.array([r[0] for r in rows], dtype=str),
                "b": np.array([r[1] for r in rows], dtype=str),
                "log": np.array([r[2] for r in rows], dtype=str),
                "model": np.array([r[3] for r in rows], dtype=str),
            }
        )

    def __repr__(self) -> str:
        cells = len(self.activities) ** 2
        return (
            f"FootprintConformance({self.fitness:.4f} · {self.n_differences:,} of "
            f"{count_noun(cells, 'cell')} differ)"
        )


@piece
def footprint_conformance(
    log: EventLog,
    /,
    *,
    model: PetriNet | ProcessTree | DFG | HeuristicsNet | BPMN | EventLog | Footprints,
) -> FootprintConformance:
    """Compare the footprint matrix of a log with that of a model.

    Footprints record, for every ordered pair of activities, whether one directly
    follows the other (``→``, ``←``), both (``∥``) or neither (``#``). The conformance
    is the share of cells on which log and model agree. It looks only at
    directly-follows pairs, so it is quick and coarse, and symmetric: it penalizes
    behaviour the model lacks as much as behaviour the log lacks.

    Parameters
    ----------
    log
        The event log.
    model
        A model, another event log, or ready-made
        :class:`~intarsia.discover.Footprints`.

    Returns
    -------
    FootprintConformance
        ``fitness`` and, through ``table()``, the differing cells.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abcd*3, acbd*2, aed")
    >>> result = ia.conform.footprint_conformance(
    ...     log, model=ia.seq("a", ia.xor("b", "e"), "c", "d")
    ... )
    >>> result
    FootprintConformance(0.6000 · 10 of 25 cells differ)
    >>> result.table().head(3)
    a  b  log  model
    a  c  →    #
    b  c  ∥    →
    b  d  →    #
    [3 rows × 4 columns]
    """
    left = footprints(log)
    if isinstance(model, BPMN):
        model = to_petri(model)
    right = model if isinstance(model, Footprints) else footprints(model)
    activities = tuple(sorted(set(left.activities) | set(right.activities)))
    result = FootprintConformance(1.0, activities, left, right, 0)
    differing = result.table().n_rows
    cells = len(activities) ** 2
    share = 1.0 if not cells else 1.0 - differing / cells
    return FootprintConformance(share, activities, left, right, differing)


# ---------------------------------------------------------------------- DFG conformance


@dataclass(frozen=True, eq=False, repr=False)
class DFGConformance(Result):
    """Result of :func:`dfg_conformance`; see there for a runnable example.

    Attributes
    ----------
    case_ids
        The cases of the log.
    bad_start, bad_end
        Per case: it starts (ends) with an activity that is not a start (end) activity
        of the graph.
    bad_edges
        Per case: number of directly-follows steps that are not edges of the graph.

    Examples
    --------
    >>> import intarsia as ia
    >>> allowed = ia.discover.dfg(ia.EventLog.from_text("abc"))
    >>> result = ia.conform.dfg_conformance(ia.EventLog.from_text("abc, acb"), model=allowed)
    >>> result
    DFGConformance(2 cases · 1 fitting (50.0%) · 3 kinds of violation)
    >>> result.fitness, result.bad_edges.tolist()
    (0.5, [0, 2])
    """

    case_ids: NDArray[Any]
    bad_start: NDArray[np.bool_]
    bad_end: NDArray[np.bool_]
    bad_edges: NDArray[np.int64]
    _violations: Table = field(repr=False)

    __array_ufunc__ = None

    @property
    def n_cases(self) -> int:
        """Number of cases."""
        return int(self.case_ids.shape[0])

    @property
    def fitting(self) -> NDArray[np.bool_]:
        """Per case: allowed start, allowed end and only allowed steps."""
        mask: NDArray[np.bool_] = ~self.bad_start & ~self.bad_end & (self.bad_edges == 0)
        mask.flags.writeable = False
        return mask

    @property
    def fitness(self) -> float:
        """Fraction of fitting cases (``nan`` for no cases)."""
        return float(self.fitting.mean()) if self.n_cases else math.nan

    def table(self) -> Table:
        """One row per case: ``case_id``, ``fitting``, ``bad_start``, ``bad_end``, ``bad_edges``."""
        return Table(
            {
                "case_id": self.case_ids,
                "fitting": self.fitting,
                "bad_start": self.bad_start,
                "bad_end": self.bad_end,
                "bad_edges": self.bad_edges,
            },
            units={"bad_edges": COUNT},
        )

    def violations(self) -> Table:
        """What the graph does not allow, most frequent first.

        Columns: ``kind`` (``"edge"``, ``"start"`` or ``"end"``), ``source``, ``target``
        (``None`` where it does not apply: a start has no source, an end no target),
        ``occurrences`` and ``cases`` (cases with at least one).
        """
        return self._violations

    def __repr__(self) -> str:
        if not self.n_cases:
            return "DFGConformance(0 cases)"
        return (
            f"DFGConformance({count_noun(self.n_cases, 'case')} · "
            f"{int(self.fitting.sum()):,} fitting ({self.fitness:.1%}) · "
            f"{count_noun(self._violations.n_rows, 'kind')} of violation)"
        )


@piece
def dfg_conformance(log: EventLog, /, *, model: DFG) -> DFGConformance:
    """Check every case against a directly-follows graph, fully vectorized.

    A case fits when it starts with a start activity of the graph, ends with an end
    activity, and each of its steps is an edge. No search is involved, so this is the
    check to run first on a huge log.

    Parameters
    ----------
    log
        The event log.
    model
        The :class:`~intarsia.models.DFG` that says what is allowed. Frequencies are
        ignored: an edge is allowed if it exists.

    Returns
    -------
    DFGConformance
        A per-case verdict (``table()``, ``fitting``), the fraction of fitting cases
        (``fitness``) and the offending steps (``violations()``).

    Examples
    --------
    >>> import intarsia as ia
    >>> reference = ia.discover.dfg(ia.EventLog.from_text("abcd*3, acbd*2"))
    >>> log = ia.EventLog.from_text("abcd*5, acbd, abd, bcd, abcda")
    >>> result = ia.conform.dfg_conformance(log, model=reference)
    >>> result
    DFGConformance(9 cases · 7 fitting (77.8%) · 3 kinds of violation)
    >>> result.violations()
    kind   source  target  occurrences  cases
    edge   d       a           1      1
    end    a                   1      1
    start          b           1      1
    [3 rows × 5 columns]
    """
    if not isinstance(model, DFG):
        raise PieceError(
            f"dfg_conformance needs model= to be a DFG, got {type(model).__name__}; for other "
            "models use ia.conform.alignments or ia.conform.token_replay"
        )
    n_cases, n = log.n_cases, log.n_activities
    activities = log.activities
    ok_start = np.array([a in model.start_activities for a in activities], dtype=bool)
    ok_end = np.array([a in model.end_activities for a in activities], dtype=bool)
    ok_edge = np.zeros((n, n), dtype=bool)
    index = {a: i for i, a in enumerate(activities)}
    for a, b in model.edges:
        if a in index and b in index:
            ok_edge[index[a], index[b]] = True
    if n_cases == 0:
        empty = Table(
            {
                "kind": np.zeros(0, dtype=str),
                "source": np.zeros(0, dtype=object),
                "target": np.zeros(0, dtype=object),
                "occurrences": np.zeros(0, dtype=np.int64),
                "cases": np.zeros(0, dtype=np.int64),
            },
            units={"occurrences": COUNT, "cases": COUNT},
        )
        zero = np.zeros(0, dtype=bool)
        return DFGConformance(
            np.array(log.case_ids), zero, zero.copy(), np.zeros(0, dtype=np.int64), empty
        )
    codes, case_index = log.activity_codes.astype(np.int64), log.case_index
    first, last = codes[log.offsets[:-1]], codes[log.offsets[1:] - 1]
    bad_start, bad_end = ~ok_start[first], ~ok_end[last]
    inside = case_index[1:] == case_index[:-1]
    bad_step = inside & ~ok_edge[codes[:-1], codes[1:]]
    step_case = case_index[:-1][bad_step]
    bad_edges = np.bincount(step_case, minlength=n_cases).astype(np.int64)

    rows: list[tuple[str, str | None, str | None, int, int]] = []
    keys = (codes[:-1] * n + codes[1:])[bad_step]
    if keys.shape[0]:
        pairs, counts = np.unique(keys, return_counts=True)
        per_case = np.unique(keys * n_cases + step_case) // n_cases
        case_pairs, case_counts = np.unique(per_case, return_counts=True)
        assert np.array_equal(pairs, case_pairs)
        for key, count, cases in zip(
            pairs.tolist(), counts.tolist(), case_counts.tolist(), strict=True
        ):
            rows.append(("edge", activities[key // n], activities[key % n], count, cases))
    for code, count in zip(*np.unique(first[bad_start], return_counts=True), strict=True):
        rows.append(("start", None, activities[int(code)], int(count), int(count)))
    for code, count in zip(*np.unique(last[bad_end], return_counts=True), strict=True):
        rows.append(("end", activities[int(code)], None, int(count), int(count)))
    rows.sort(key=lambda r: (-r[3], r[0], r[1] or "", r[2] or ""))
    source = np.empty(len(rows), dtype=object)
    target = np.empty(len(rows), dtype=object)
    for i, row in enumerate(rows):
        source[i], target[i] = row[1], row[2]
    violations = Table(
        {
            "kind": np.array([r[0] for r in rows], dtype=str),
            "source": source,
            "target": target,
            "occurrences": np.array([r[3] for r in rows], dtype=np.int64),
            "cases": np.array([r[4] for r in rows], dtype=np.int64),
        },
        units={"occurrences": COUNT, "cases": COUNT},
    )
    arrays: list[NDArray[Any]] = [np.array(log.case_ids), bad_start, bad_end, bad_edges]
    for arr in arrays:
        arr.flags.writeable = False
    return DFGConformance(arrays[0], arrays[1], arrays[2], arrays[3], violations)


# ---------------------------------------------------------------------- soundness


@dataclass(frozen=True, eq=False, repr=False)
class Soundness(Result):
    """Result of :func:`soundness`: the verdict, each property, and a witness when one fails.

    See :func:`soundness` for a runnable example.

    Attributes
    ----------
    sound
        ``True`` only when every property below was established.
    workflow_net
        One source place, one sink place, every node on a path between them.
    bounded
        The net has finitely many reachable markings. ``None`` when exploration stopped
        at ``max_states`` without proof either way.
    option_to_complete
        From every reachable marking the final marking can still be reached.
    proper_completion
        No reachable marking contains the final marking plus leftover tokens.
    no_dead_transitions
        Every transition can fire in some reachable marking.
    n_states
        Reachable markings found (the number explored when exploration stopped early).
    unbounded_witness
        ``(smaller, larger)``: a marking and a strictly larger one reachable from it,
        which proves the net unbounded.
    stuck_marking
        A reachable marking from which the final marking cannot be reached; a deadlock
        when one exists.
    deadlocks
        Reachable non-final markings without any enabled transition.
    improper_marking
        A reachable marking that covers the final marking without being equal to it.
    dead_transitions
        Names of the transitions that can never fire.

    Examples
    --------
    >>> import intarsia as ia
    >>> result = ia.conform.soundness(ia.seq("a", ia.xor("b", "c")))
    >>> result
    Soundness(sound · 3 states)
    >>> bool(result), result.bounded, result.dead_transitions
    (True, True, ())
    """

    sound: bool
    workflow_net: bool
    bounded: bool | None
    option_to_complete: bool | None
    proper_completion: bool | None
    no_dead_transitions: bool | None
    n_states: int
    unbounded_witness: tuple[Marking, Marking] | None = None
    stuck_marking: Marking | None = None
    deadlocks: tuple[Marking, ...] = ()
    improper_marking: Marking | None = None
    dead_transitions: tuple[str, ...] = ()

    __array_ufunc__ = None

    def __bool__(self) -> bool:
        return self.sound

    def table(self) -> Table:
        """One row per property: ``property``, ``holds`` (``None`` if unknown), ``witness``."""
        unbounded = ""
        if self.unbounded_witness is not None:
            unbounded = f"{self.unbounded_witness[0]} < {self.unbounded_witness[1]}"
        rows: list[tuple[str, bool | None, str]] = [
            ("workflow net", self.workflow_net, ""),
            ("bounded", self.bounded, unbounded),
            (
                "option to complete",
                self.option_to_complete,
                "" if self.stuck_marking is None else str(self.stuck_marking),
            ),
            (
                "proper completion",
                self.proper_completion,
                "" if self.improper_marking is None else str(self.improper_marking),
            ),
            ("no dead transitions", self.no_dead_transitions, ", ".join(self.dead_transitions)),
        ]
        holds = np.empty(len(rows), dtype=object)
        for i, row in enumerate(rows):
            holds[i] = row[1]
        return Table(
            {
                "property": np.array([r[0] for r in rows], dtype=str),
                "holds": holds,
                "witness": np.array([r[2] for r in rows], dtype=str),
            }
        )

    def __repr__(self) -> str:
        if self.sound:
            return f"Soundness(sound · {count_noun(self.n_states, 'state')})"
        table = self.table()
        failed = [
            ("not " if holds is False else "unknown: ") + name
            for name, holds in zip(table["property"], table["holds"], strict=True)
            if holds is not True
        ]
        return f"Soundness(not sound · {' · '.join(failed)})"


def _unbounded_witness(net: PetriNet, max_states: int) -> tuple[Marking, Marking] | None:
    """Look for a marking that strictly covers one of its ancestors (breadth-first)."""
    places = net.places
    position = {p: i for i, p in enumerate(places)}
    pre = [[(position[p], w) for p, w in net.preset(t).items()] for t in net.transitions]
    post = [[(position[p], w) for p, w in net.postset(t).items()] for t in net.transitions]
    first = [0] * len(places)
    for place, held in net.initial_marking.items():
        first[position[place]] = held
    vectors = [tuple(first)]
    parents = [-1]
    seen = {vectors[0]}

    def decode(vector: tuple[int, ...]) -> Marking:
        return Marking({places[i]: k for i, k in enumerate(vector) if k})

    at = 0
    while at < len(vectors) and len(vectors) <= max_states:
        current = vectors[at]
        for k in range(len(pre)):
            if any(current[i] < w for i, w in pre[k]):
                continue
            tokens = list(current)
            for i, w in pre[k]:
                tokens[i] -= w
            for i, w in post[k]:
                tokens[i] += w
            following = tuple(tokens)
            if following in seen:
                continue
            ancestor = at
            while ancestor >= 0:
                old = vectors[ancestor]
                if all(a <= b for a, b in zip(old, following, strict=True)):
                    return decode(old), decode(following)
                ancestor = parents[ancestor]
            seen.add(following)
            vectors.append(following)
            parents.append(at)
        at += 1
    return None


@piece
def soundness(
    net: PetriNet | ProcessTree | DFG | HeuristicsNet | BPMN, /, *, max_states: int = 100_000
) -> Soundness:
    """Check the soundness of a workflow net, with a witness for every failed property.

    A workflow net is *sound* when, starting with one token in its source place,

    * it can always still finish (**option to complete**),
    * when a token reaches the sink nothing else is left (**proper completion**),
    * and every transition can fire in some run (**no dead transitions**).

    A sound net is necessarily bounded. The check explores the reachability graph
    (:func:`intarsia.convert.reachability_graph`), so it is exact for bounded nets up to
    ``max_states`` markings.

    Parameters
    ----------
    net
        The net to check. Its initial and final markings are used; when both are empty
        and the net is a workflow net, one token in the source place and one in the sink
        place are assumed. Other model types are converted with
        :func:`intarsia.convert.to_petri`.
    max_states
        Bound on the number of reachable markings explored.

    Returns
    -------
    Soundness
        Truthy when sound. If exploration hits ``max_states``, ``sound`` is ``False``,
        the net is reported unbounded when a marking strictly covering one of its
        ancestors is found, and the remaining properties are ``None`` (unknown).

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.conform.soundness(ia.convert.to_petri(ia.seq("a", ia.par("b", "c"))))
    Soundness(sound · 6 states)
    >>> net = ia.PetriNet(
    ...     ["i", "p", "q", "o"],
    ...     ["a", "b", "c"],
    ...     [("i", "a"), ("a", "p"), ("i", "b"), ("b", "q"), ("p", "c"), ("q", "c"), ("c", "o")],
    ...     initial_marking=["i"],
    ...     final_marking=["o"],
    ... )
    >>> result = ia.conform.soundness(net)
    >>> result
    Soundness(not sound · not option to complete · not no dead transitions)
    >>> result.stuck_marking, result.dead_transitions
    (Marking({p: 1}), ('c',))
    """
    if not isinstance(net, PetriNet):
        if not isinstance(net, ProcessTree | DFG | HeuristicsNet | BPMN):
            raise ModelError(
                "soundness expects a PetriNet (or a model convertible to one), got "
                f"{type(net).__name__}"
            )
        net = to_petri(net)
    if isinstance(max_states, bool) or not isinstance(max_states, int | np.integer):
        raise PieceError(f"max_states must be an integer, got {max_states!r}")
    if max_states < 1:
        raise option_error("max_states", max_states, "an integer >= 1", where="soundness()")
    workflow = net.is_workflow_net()
    if workflow and not net.initial_marking and not net.final_marking:
        net = net.copy()
        net.initial_marking = [p for p in net.places if not net.preset(p)]
        net.final_marking = [p for p in net.places if not net.postset(p)]
    try:
        system = reachability_graph(net, max_states=max_states)
    except ModelError:
        witness = _unbounded_witness(net, max_states)
        return Soundness(
            sound=False,
            workflow_net=workflow,
            bounded=False if witness is not None else None,
            option_to_complete=None,
            proper_completion=None,
            no_dead_transitions=None,
            n_states=max_states,
            unbounded_witness=witness,
        )
    alive = system.can_finish()
    final = net.final_marking
    states = system.states
    stuck = [s for s in range(system.n_states) if s not in alive]
    deadlocks = tuple(states[s] for s in system.deadlocks if s not in system.final_states)
    stuck_marking: Marking | None = None
    if stuck:
        dead_ends = [s for s in stuck if not system.successors(s)]
        stuck_marking = states[dead_ends[0] if dead_ends else stuck[0]]
    improper = next((m for m in states if final <= m and m != final), None) if final else None
    fired = {transition.name for _, transition, _ in system.edges}
    dead = tuple(t.name for t in net.transitions if t.name not in fired)
    option, proper, lively = not stuck, improper is None, not dead
    return Soundness(
        sound=workflow and option and proper and lively,
        workflow_net=workflow,
        bounded=True,
        option_to_complete=option,
        proper_completion=proper,
        no_dead_transitions=lively,
        n_states=system.n_states,
        stuck_marking=stuck_marking,
        deadlocks=deadlocks,
        improper_marking=improper,
        dead_transitions=dead,
    )
