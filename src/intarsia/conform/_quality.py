"""The four quality dimensions of a model with respect to a log.

*Fitness*: the model can replay the log. *Precision*: the model does not allow much more
than the log shows. *Generalization*: the model is not merely a recording of the log.
*Simplicity*: the model is easy to read. (van der Aalst, "Process Mining: Data Science in
Action", chapter on conformance.)
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from intarsia.conform._align import Alignments, MoveCosts, as_costs, compute_alignments
from intarsia.conform._net import (
    DEFAULT_MAX_STATES,
    CompiledNet,
    Model,
    compile_model,
    variant_codes,
)
from intarsia.conform._replay import compute_replay
from intarsia.core._text import count_noun
from intarsia.core.errors import PieceError, SearchBudgetError
from intarsia.core.log import EventLog
from intarsia.core.options import check_choice
from intarsia.core.piece import piece
from intarsia.core.result import Result
from intarsia.core.table import COUNT, Table

__all__ = ["Precision", "fitness", "generalization", "precision", "quality", "simplicity"]


# ---------------------------------------------------------------------- fitness


@piece
def fitness(
    log: EventLog,
    /,
    *,
    model: Model,
    method: Literal["alignments", "token_replay"] = "alignments",
    costs: MoveCosts | Mapping[str, Any] | None = None,
    max_states: int = DEFAULT_MAX_STATES,
) -> float:
    """Return the fitness of a model on a log: 1 when every case can be replayed.

    Parameters
    ----------
    log
        The event log.
    model
        A Petri net, process tree, DFG, heuristics net or BPMN diagram.
    method
        ``"alignments"`` (exact; ``1 - cost / worst-case cost`` over the log, see
        :func:`alignments`) or ``"token_replay"`` (fast and approximate, see
        :func:`token_replay`).
    costs, max_states
        Passed to :func:`alignments`; ignored by token replay.

    Returns
    -------
    float
        A number in ``[0, 1]``; ``nan`` for a log without cases.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abd*3, acd, ad")
    >>> model = ia.seq("a", ia.xor("b", "c"), "d")
    >>> round(ia.conform.fitness(log, model=model), 4)
    0.9655
    >>> round(log | ia.conform.fitness(model=model, method="token_replay"), 4)
    0.9474
    """
    check_choice(method, ("alignments", "token_replay"), "method", where="fitness()")
    net = compile_model(model, "fitness()")
    if method == "token_replay":
        return compute_replay(log, net, 10_000).fitness
    return compute_alignments(log, net, as_costs(costs), max_states).fitness


# ---------------------------------------------------------------------- precision


class Precision(Result, float):
    """Result of :func:`precision`: a number that also knows where the model allows too much.

    It **is** a ``float`` (compare it, round it, format it with ``:.2f``, average several
    with ``numpy.mean``) and carries the prefix automaton it was computed from. Create it
    with :func:`precision`.

    Attributes
    ----------
    value
        The precision in ``[0, 1]`` as a plain ``float`` (``nan`` for a log without cases).
    method
        ``"prefixes"`` or ``"alignments"``, see :func:`precision`.
    prefixes
        The states of the prefix automaton: the distinct prefixes that were compared.
    weights
        How many cases continue after each prefix (events leaving the state).
    allowed
        Per prefix, the activities the model allows next.
    observed
        Per prefix, the allowed activities the log shows next.
    covered
        Share of the events of the log that follow a compared prefix. Below 1 when
        ``method="prefixes"`` had to leave out prefixes the model cannot replay.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abd*3, acd")
    >>> result = ia.conform.precision(log, model=ia.loop(ia.tau(), "a", "b", "c", "d"))
    >>> result
    Precision(0.3333 · 6 prefixes)
    >>> f"{result:.2f}", round(result, 3), result < 0.5
    ('0.33', 0.333, True)
    """

    __slots__ = ("allowed", "covered", "method", "observed", "prefixes", "weights")

    prefixes: tuple[tuple[str, ...], ...]
    weights: NDArray[np.int64]
    allowed: tuple[frozenset[str], ...]
    observed: tuple[frozenset[str], ...]
    method: str
    covered: float

    def __new__(
        cls,
        value: float,
        prefixes: tuple[tuple[str, ...], ...] = (),
        weights: NDArray[np.int64] | None = None,
        allowed: tuple[frozenset[str], ...] = (),
        observed: tuple[frozenset[str], ...] = (),
        method: str = "prefixes",
        covered: float = 1.0,
    ) -> Precision:
        """Build the number ``value`` with its details."""
        self = float.__new__(cls, value)
        if weights is None:
            weights = np.zeros(len(prefixes), dtype=np.int64)
        elif weights.flags.writeable:
            weights = weights.copy()
        weights.flags.writeable = False
        self.prefixes = tuple(prefixes)
        self.weights = weights
        self.allowed = tuple(allowed)
        self.observed = tuple(observed)
        self.method = method
        self.covered = float(covered)
        return self

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            Precision,
            (
                float(self),
                self.prefixes,
                self.weights,
                self.allowed,
                self.observed,
                self.method,
                self.covered,
            ),
        )

    @property
    def value(self) -> float:
        """The precision as a plain ``float``."""
        return float(self)

    def table(self) -> Table:
        """One row per prefix that has escaping edges, heaviest first.

        Columns: ``prefix``, ``cases`` (cases that continue after it), ``allowed`` and
        ``observed`` (numbers of activities), ``escaping`` (activities the model allows
        and the log never does after this prefix).
        """
        rows = [
            (prefix, int(weight), len(allowed), len(observed), tuple(sorted(allowed - observed)))
            for prefix, weight, allowed, observed in zip(
                self.prefixes, self.weights.tolist(), self.allowed, self.observed, strict=True
            )
            if allowed - observed and weight
        ]
        rows.sort(key=lambda r: (-r[1] * len(r[4]), r[0]))
        return Table(
            {
                "prefix": [r[0] for r in rows],
                "cases": np.array([r[1] for r in rows], dtype=np.int64),
                "allowed": np.array([r[2] for r in rows], dtype=np.int64),
                "observed": np.array([r[3] for r in rows], dtype=np.int64),
                "escaping": [r[4] for r in rows],
            },
            units={"cases": COUNT, "allowed": COUNT, "observed": COUNT},
        )

    def __repr__(self) -> str:
        text = f"Precision({float(self):.4f} · {count_noun(len(self.prefixes), 'prefix')}"
        if self.covered < 1.0:
            text += f" · {self.covered:.1%} of the events compared"
        return text + ")"


def _closure(net: CompiledNet, start: frozenset[int], budget: list[int]) -> frozenset[int]:
    """Markings reachable from ``start`` through silent transitions."""
    seen = set(start)
    stack = list(start)
    while stack:
        for _, nxt in net.silent_steps(stack.pop()):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
                budget[0] -= 1
                if budget[0] < 0:
                    raise SearchBudgetError(
                        "precision() visited more model states than max_states allows while "
                        "following silent transitions (the model may be unbounded: check it "
                        "with ia.conform.soundness); raise the budget with precision(log, "
                        "model=..., max_states=...)"
                    )
    return frozenset(seen)


def compute_precision(
    traces: Sequence[tuple[str, ...]],
    counts: Sequence[int],
    net: CompiledNet,
    max_states: int,
    method: str,
) -> Precision:
    """Escaping-edges precision of ``traces`` (each ``counts[k]`` times) against ``net``.

    The traces are folded into a prefix tree. Walking it, the model state of a prefix is
    the exact set of markings the prefix can lead to (subset construction with silent
    closure). A prefix the model cannot replay has an empty state: it and everything
    below it is left out.
    """
    if not sum(counts):
        return Precision(math.nan, method=method)
    budget = [max_states]
    names = net.labels
    index = net.label_index
    # prefix tree keyed by label index; labels the net does not know get negative keys
    unknown: dict[str, int] = {}
    children: list[dict[int, int]] = [{}]
    weights: list[int] = [0]
    events = 0
    for trace, count in zip(traces, counts, strict=True):
        node = 0
        weights[0] += count
        events += count * len(trace)
        for activity in trace:
            label = index.get(activity)
            if label is None:
                label = unknown.setdefault(activity, -1 - len(unknown))
            nxt = children[node].get(label)
            if nxt is None:
                nxt = children[node][label] = len(children)
                children.append({})
                weights.append(0)
            weights[nxt] += count
            node = nxt
    closures: dict[frozenset[int], frozenset[int]] = {}
    enabled_cache: dict[frozenset[int], frozenset[int]] = {}

    def close(markings: frozenset[int]) -> frozenset[int]:
        found = closures.get(markings)
        if found is None:
            found = closures[markings] = _closure(net, markings, budget)
        return found

    states: list[frozenset[int] | None] = [None] * len(children)
    states[0] = close(frozenset({net.initial}))
    paths: list[tuple[str, ...]] = [()] * len(children)
    prefixes: list[tuple[str, ...]] = []
    allowed: list[frozenset[str]] = []
    observed: list[frozenset[str]] = []
    continuing: list[int] = []
    numerator = denominator = compared = 0
    for node in range(len(children)):  # parents always precede their children
        state = states[node]
        if not state:
            continue  # not replayable (or below such a prefix): left out
        enabled = enabled_cache.get(state)
        if enabled is None:
            labels_here: set[int] = set()
            for mid in state:
                labels_here.update(net.visible_steps(mid))
            enabled = enabled_cache[state] = frozenset(labels_here)
        seen_here = [label for label in children[node] if label in enabled]
        leaving = sum(weights[child] for child in children[node].values())
        prefixes.append(paths[node])
        allowed.append(frozenset(names[a] for a in enabled))
        observed.append(frozenset(names[a] for a in seen_here))
        continuing.append(leaving)
        compared += leaving
        numerator += leaving * len(seen_here)
        denominator += leaving * len(enabled)
        for label in seen_here:
            child = children[node][label]
            after = frozenset(
                target for mid in state for _, target in net.visible_steps(mid).get(label, ())
            )
            states[child] = close(after)
            paths[child] = (*paths[node], names[label])
        states[node] = None  # free memory: the state is not needed again
    value = 1.0 if denominator == 0 else numerator / denominator
    return Precision(
        value,
        tuple(prefixes),
        np.array(continuing, dtype=np.int64),
        tuple(allowed),
        tuple(observed),
        method,
        compared / events if events else 1.0,
    )


def _precision_of(
    log: EventLog,
    net: CompiledNet,
    method: str,
    aligned: Alignments | None,
    costs: MoveCosts,
    max_states: int,
) -> Precision:
    if method == "prefixes":
        variants, counts, _ = variant_codes(log, net)
        return compute_precision(variants, counts.tolist(), net, max_states, method)
    if aligned is None:
        aligned = compute_alignments(log, net, costs, max_states)
    traces = [aligned.model_trace(k) for k in range(aligned.n_variants)]
    return compute_precision(traces, aligned.counts.tolist(), net, max_states, method)


@piece
def precision(
    log: EventLog,
    /,
    *,
    model: Model,
    method: Literal["prefixes", "alignments"] = "prefixes",
    costs: MoveCosts | Mapping[str, Any] | None = None,
    max_states: int = DEFAULT_MAX_STATES,
) -> Precision:
    """Measure how little the model allows beyond what the log shows (escaping edges).

    Traces are folded into a prefix automaton. In each of its states the activities the
    model allows next are compared with the activities the log actually continues with;
    an allowed activity the log never takes is an *escaping edge*. Weighted by the number
    of cases that continue after each prefix::

        precision = sum(cases * observed) / sum(cases * allowed)

    This is the ETC precision of Muñoz-Gama and Carmona [1]_. The two methods differ in
    which traces are folded, which matters only for cases the model cannot replay; on a
    log that fits they give the same number.

    ``method="prefixes"`` (default)
        The prefixes of the **log**. The model state after a prefix is the exact set of
        markings that replaying it can lead to (what an alignment of the prefix finds),
        also with silent transitions and duplicate labels. A prefix the model cannot
        replay has no state: it is left out, with everything after it in that case, so a
        case counts up to its first deviation. Needs no search, is deterministic, and is
        the number other tools report as alignment-based ETC precision. ``covered`` on
        the result tells how much of the log was compared.
    ``method="alignments"``
        The prefixes of the **aligned log**: every case is replaced by the model side of
        its optimal alignment, as defined by Adriansyah et al. [2]_ (their one-alignment
        variant). Nothing is left out, deviating cases count for the model behaviour
        closest to them, and the result depends on which optimal alignment is found when
        there are several. Use it when fitness is low, where ``"prefixes"`` judges the
        model on a small part of the log; it costs an alignment of every variant.

    Parameters
    ----------
    log
        The event log.
    model
        A Petri net, process tree, DFG, heuristics net or BPMN diagram.
    method
        ``"prefixes"`` or ``"alignments"``, see above.
    costs
        Move costs of the alignments (``method="alignments"`` only), see
        :func:`alignments`.
    max_states
        Bound on the model states visited through silent transitions, and the search
        budget per variant of the alignments.

    Returns
    -------
    Precision
        A ``float`` with details: ``result.table()`` lists the escaping edges.

    References
    ----------
    .. [1] J. Muñoz-Gama, J. Carmona, "A fresh look at precision in process conformance",
       BPM 2010.
    .. [2] A. Adriansyah, J. Muñoz-Gama, J. Carmona, B. F. van Dongen, W. M. P. van der
       Aalst, "Measuring precision of modeled behavior", Information Systems and
       e-Business Management 13 (2015).

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abd*3, acd")
    >>> exact = ia.seq("a", ia.xor("b", "c"), "d")
    >>> flower = ia.loop(ia.tau(), "a", "b", "c", "d")
    >>> ia.conform.precision(log, model=exact) == 1.0
    True
    >>> result = ia.conform.precision(log, model=flower)
    >>> result
    Precision(0.3333 · 6 prefixes)
    >>> result.table().head(2)
    prefix  cases  allowed  observed  escaping
    ⟨⟩          4        4         1  ⟨b, c, d⟩
    ⟨a, b⟩      3        4         1  ⟨a, b, c⟩
    [2 rows × 5 columns]

    A case that deviates is compared up to its deviation, or through its alignment:

    >>> noisy = ia.EventLog.from_text("abd*3, acd, axd")
    >>> ia.conform.precision(noisy, model=exact)
    Precision(1.0000 · 6 prefixes · 93.3% of the events compared)
    >>> ia.conform.precision(noisy, model=exact, method="alignments")
    Precision(1.0000 · 6 prefixes)
    """
    check_choice(method, ("prefixes", "alignments"), "method", where="precision()")
    net = compile_model(model, "precision()")
    return _precision_of(log, net, method, None, as_costs(costs), max_states)


# ---------------------------------------------------------------------- generalization


def compute_generalization(result: Alignments, net: CompiledNet) -> float:
    """``1 - mean(1 / sqrt(executions))`` over the transitions of the net."""
    if not result.n_cases:
        return math.nan
    if not net.n_transitions:
        return 1.0
    index = {name: i for i, name in enumerate(net.transition_names)}
    executions = np.zeros(net.n_transitions, dtype=np.int64)
    for alignment, count in zip(result.alignments, result.counts.tolist(), strict=True):
        for move in alignment:
            if move.transition is not None:
                executions[index[move.transition]] += count
    penalty = np.ones(net.n_transitions, dtype=np.float64)
    used = executions > 0
    penalty[used] = 1.0 / np.sqrt(executions[used])
    return float(1.0 - penalty.mean())


@piece
def generalization(
    log: EventLog,
    /,
    *,
    model: Model,
    costs: MoveCosts | Mapping[str, Any] | None = None,
    max_states: int = DEFAULT_MAX_STATES,
) -> float:
    """Estimate how well the model generalizes beyond the cases it was shown.

    A part of the model that is used often is likely to describe real behaviour; a part
    that is used once, or never, may be overfitted to a single case. Following Buijs,
    van Dongen and van der Aalst, with transitions in the role of tree nodes::

        generalization = 1 - mean over transitions of 1 / sqrt(executions)

    where the executions of a transition are counted in the optimal alignments of all
    cases (synchronous and model moves, silent transitions included), and a transition
    that never fires counts as 1.

    Parameters
    ----------
    log
        The event log.
    model
        A Petri net, process tree, DFG, heuristics net or BPMN diagram.
    costs, max_states
        Passed to :func:`alignments`.

    Returns
    -------
    float
        A number in ``[0, 1]``; ``nan`` for a log without cases.

    Examples
    --------
    >>> import intarsia as ia
    >>> model = ia.seq("a", ia.xor("b", "c"), "d")
    >>> few = ia.EventLog.from_text("abd, acd")
    >>> many = ia.EventLog.from_text("abd*50, acd*50")
    >>> round(ia.conform.generalization(few, model=model), 3)
    0.146
    >>> round(ia.conform.generalization(many, model=model), 3)
    0.879
    """
    net = compile_model(model, "generalization()")
    return compute_generalization(compute_alignments(log, net, as_costs(costs), max_states), net)


# ---------------------------------------------------------------------- simplicity


def compute_simplicity(net: CompiledNet) -> float:
    """Inverse arc degree: ``1 / (1 + max(mean degree - 2, 0))``."""
    nodes = net.n_places + net.n_transitions
    if not nodes:
        return 1.0
    arcs = sum(len(arcs) for arcs in net.pre) + sum(len(arcs) for arcs in net.post)
    mean_degree = 2.0 * arcs / nodes
    return 1.0 / (1.0 + max(mean_degree - 2.0, 0.0))


@piece
def simplicity(subject: EventLog | Model, /, *, model: Model | None = None) -> float:
    """Score how simple a model is to read, from the degree of its nodes.

    The *inverse arc degree*: with ``d`` the mean number of arcs touching a node (place
    or transition) of the Petri net::

        simplicity = 1 / (1 + max(d - 2, 0))

    A plain sequence has ``d`` just under 2 and scores 1; every extra arc, as in a
    densely connected "spaghetti" net, lowers the score. Other model types are converted
    with :func:`intarsia.convert.to_petri` first.

    Simplicity depends on the model alone. It can be called on the model, or like the
    other three quality dimensions with a log and ``model=``; the log is then ignored,
    which lets ``simplicity(model=...)`` stand next to ``fitness(model=...)`` in a list
    of metrics.

    Parameters
    ----------
    subject
        The model (a Petri net, process tree, DFG, heuristics net or BPMN diagram), or
        an event log when the model is given as ``model=``.
    model
        The model, when the subject is a log.

    Returns
    -------
    float
        A number in ``(0, 1]``.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.conform.simplicity(ia.seq("a", "b", "c"))
    1.0
    >>> flower = ia.loop(ia.tau(), "a", "b", "c", "d")
    >>> round(ia.conform.simplicity(flower), 3)
    0.6
    >>> log = ia.EventLog.from_text("abcd")
    >>> round(ia.conform.simplicity(log, model=flower), 3)
    0.6
    """
    if isinstance(subject, EventLog):
        if model is None:
            raise PieceError(
                "simplicity() of a log needs the model: simplicity(log, model=...), or "
                "call it on the model itself: simplicity(model)"
            )
        return compute_simplicity(compile_model(model, "simplicity()"))
    if model is not None:
        raise PieceError(
            "simplicity() got two models: call simplicity(model) or simplicity(log, model=...)"
        )
    return compute_simplicity(compile_model(subject, "simplicity()"))


# ---------------------------------------------------------------------- all together


@piece
def quality(
    log: EventLog,
    /,
    *,
    model: Model,
    precision_method: Literal["prefixes", "alignments"] = "prefixes",
    costs: MoveCosts | Mapping[str, Any] | None = None,
    max_states: int = DEFAULT_MAX_STATES,
) -> Table:
    """Return fitness, precision, generalization, simplicity and the F-score in one row.

    The alignments are computed once and shared by the measures that need them.
    ``f_score`` is the harmonic mean of fitness and precision.

    Parameters
    ----------
    log
        The event log.
    model
        A Petri net, process tree, DFG, heuristics net or BPMN diagram.
    precision_method
        The ``method`` of :func:`precision`.
    costs, max_states
        Passed to :func:`alignments`.

    Returns
    -------
    Table
        One row with the columns ``fitness``, ``precision``, ``f_score``,
        ``generalization``, ``simplicity``: scores between 0 and 1, without a unit.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.datasets.simple("L1")
    >>> log | ia.conform.quality(model=ia.discover.inductive(log))
    fitness  precision  f_score  generalization  simplicity
          1          1        1         0.48495    0.882353
    [1 row × 5 columns]
    """
    choices = ("prefixes", "alignments")
    check_choice(precision_method, choices, "precision_method", where="quality()")
    net = compile_model(model, "quality()")
    move_costs = as_costs(costs)
    result = compute_alignments(log, net, move_costs, max_states)
    fit = result.fitness
    prec = float(_precision_of(log, net, precision_method, result, move_costs, max_states))
    f_score = 0.0 if fit + prec == 0 else 2.0 * fit * prec / (fit + prec)
    return Table(
        {
            "fitness": [fit],
            "precision": [prec],
            "f_score": [f_score],
            "generalization": [compute_generalization(result, net)],
            "simplicity": [compute_simplicity(net)],
        }
    )
