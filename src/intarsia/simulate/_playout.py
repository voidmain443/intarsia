"""``play_out``: from any process model to an event log."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from intarsia.core.errors import ModelError, OptionError
from intarsia.core.log import EventLog
from intarsia.core.piece import piece
from intarsia.core.rng import Seed
from intarsia.core.time import DurationLike, TimestampLike, parse_duration, parse_timestamp
from intarsia.models.bpmn import BPMN
from intarsia.models.dfg import DFG
from intarsia.models.heuristics import HeuristicsNet
from intarsia.models.petri import PetriNet
from intarsia.models.tree import ProcessTree
from intarsia.simulate._automaton import Automaton, from_markov, from_petri, run, run_net
from intarsia.simulate._keys import case_keys, root_key
from intarsia.simulate._markov import Markov
from intarsia.simulate._process import Process
from intarsia.simulate._world import Incomplete

__all__ = ["play_out"]


@piece
def play_out(
    model: ProcessTree | PetriNet | DFG | HeuristicsNet | BPMN | Markov,
    /,
    *,
    n_cases: int = 1000,
    seed: Seed = None,
    probabilities: Mapping[Any, Any] | None = None,
    redo: float = 0.5,
    weights: Mapping[str, float] | None = None,
    uniform: bool = False,
    max_length: int = 1000,
    on_incomplete: Incomplete = "error",
    start: TimestampLike | None = None,
    step: DurationLike = "1h",
    case_step: DurationLike = "1d",
) -> EventLog:
    """Play out a process model and return the event log.

    * **ProcessTree**: every choice picks a branch (uniformly unless ``probabilities``
      says otherwise), every loop goes around again with probability ``redo``, and
      parallel branches are interleaved: at each step, each branch that still has
      something to do is equally likely to move.
    * **DFG**: read as a first-order Markov chain; the edge frequencies are the weights
      (``uniform=True`` ignores them).
    * :class:`~intarsia.simulate.Markov`: played as it is.
    * **PetriNet**: the token game from the initial marking; among the enabled
      transitions one is picked at random (``weights`` by transition name or label,
      default 1 each). A case ends in the final marking, or when nothing is enabled.
    * **HeuristicsNet**, **BPMN**: converted with :func:`intarsia.convert.to_petri` first.

    Parameters
    ----------
    model
        The model to play out.
    n_cases
        Number of traces to draw.
    seed
        ``int`` for a reproducible log, a ``numpy.random.Generator``, or ``None``.
    probabilities, redo
        For trees: branch probabilities as in :class:`~intarsia.simulate.Process`, and the
        default probability that a loop goes around again.
    weights
        For Petri nets: relative weights of transitions, by name or label.
    uniform
        For a DFG: ignore the frequencies.
    max_length
        Upper bound on the events of one trace, the guard against endless runs.
    on_incomplete
        What to do with runs that exceed ``max_length`` or deadlock before the final
        marking: ``"error"`` (raise ``ModelError``), ``"drop"`` or ``"keep"`` (the trace
        as far as it got, cut at ``max_length``).
    start, step, case_step
        With ``start``, synthetic timestamps are attached as in
        :meth:`EventLog.from_traces <intarsia.EventLog.from_traces>`; otherwise the log is
        order-only. For realistic times use a :class:`~intarsia.simulate.Process`.

    Returns
    -------
    EventLog
        Case ``i`` is the ``i``-th draw. A draw that produced no visible activity (an
        empty trace) cannot be a case of a log and is left out: its number is missing
        from the case ids, and ``n_cases - log.n_cases`` is the number of empty traces.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> tree = ia.seq("a", ia.xor("b", "c"), ia.par("d", "e"))
    >>> sim.play_out(tree, n_cases=1000, seed=1).variants()
    variant       cases  share
    ⟨a, c, d, e⟩    260  26.0%
    ⟨a, c, e, d⟩    255  25.5%
    ⟨a, b, e, d⟩    246  24.6%
    ⟨a, b, d, e⟩    239  23.9%
    [4 rows × 3 columns]
    >>> log = ia.datasets.simple("L1")
    >>> sim.play_out(ia.discover.dfg(log), n_cases=2, seed=1).to_traces()
    [('a', 'b', 'c', 'd'), ('a', 'c', 'b', 'c', 'b', 'c', 'b', 'c', 'b', 'd')]
    >>> skips = sim.play_out(ia.xor("a", ia.tau()), n_cases=100, seed=1)
    >>> 100 - skips.n_cases  # empty traces, left out
    57
    """
    if n_cases < 0:
        raise OptionError("n_cases must not be negative")
    if on_incomplete not in ("error", "drop", "keep"):
        raise OptionError(f"on_incomplete must be 'error', 'drop' or 'keep': {on_incomplete!r}")
    if isinstance(model, ProcessTree):
        process = Process(model, probabilities=probabilities, redo=redo)
        log = process.generate(
            n_cases, seed=seed, max_length=max_length, on_incomplete=on_incomplete
        )
        return log if start is None else _stamp(log, start, step, case_step)
    if probabilities is not None:
        raise ModelError("probabilities= is for process trees; build a Markov chain instead")
    if isinstance(model, HeuristicsNet | BPMN):
        from intarsia.convert import to_petri

        model = to_petri(model)
    if isinstance(model, DFG):
        model = Markov.from_dfg(model, uniform=uniform)
    if isinstance(model, Markov):
        machine: Any = from_markov(model)
    elif isinstance(model, PetriNet):
        machine = from_petri(model, weights=weights)
    else:
        raise ModelError(
            "play_out expects a ProcessTree, PetriNet, DFG, HeuristicsNet, BPMN or Markov chain, "
            f"got {type(model).__name__}"
        )
    keys = case_keys(root_key(seed), np.arange(n_cases, dtype=np.int64))
    if isinstance(machine, Automaton):
        played = run(machine, keys, max_length=max_length)
    else:
        played = run_net(machine, keys, max_length=max_length)
    lengths = played.lengths
    keep = np.ones(n_cases, dtype=bool)
    if played.incomplete.any():
        if on_incomplete == "error":
            raise ModelError(
                f"{int(played.incomplete.sum())} of {n_cases} runs did not finish: they "
                f"exceeded max_length={max_length} events or stopped before the final "
                "marking (a deadlock). Raise max_length, or pass on_incomplete='drop' or "
                "'keep' (keep the trace as far as it got)."
            )
        if on_incomplete == "drop":
            keep = ~played.incomplete
    events = np.repeat(keep, lengths)
    case = np.repeat(np.arange(n_cases, dtype=np.int64), lengths)[events]
    columns: dict[str, Any] = {
        "case_id": case,
        "activity": np.asarray(machine.labels or ("",))[played.codes[events]],
    }
    if start is not None:
        position = (np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths))[
            events
        ]
        columns["timestamp"] = _times(case, position, start, step, case_step)
    return EventLog.from_columns(
        columns,
        case="case_id",
        activity="activity",
        timestamp="timestamp" if start is not None else None,
        start_timestamp=None,
        resource=None,
    )


def _times(
    case: Any, position: Any, start: TimestampLike, step: DurationLike, case_step: DurationLike
) -> Any:
    base = int(parse_timestamp(start).astype(np.int64))
    step_ns = round(parse_duration(step) * 1e9)
    case_ns = round(parse_duration(case_step) * 1e9)
    if step_ns < 0:
        raise OptionError("step must not be negative")
    return (base + case * case_ns + position * step_ns).view("datetime64[ns]")


def _stamp(
    log: EventLog, start: TimestampLike, step: DurationLike, case_step: DurationLike
) -> EventLog:
    columns = dict(log.to_columns())
    columns["timestamp"] = _times(log[log.roles.case], log.positions, start, step, case_step)
    return EventLog.from_columns(
        columns,
        case="case_id",
        activity="activity",
        timestamp="timestamp",
        start_timestamp=None,
        resource=None,
    )
