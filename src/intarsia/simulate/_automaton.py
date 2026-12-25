"""Vectorized play-out of probabilistic automata (internal).

Markov chains and bounded Petri nets are both compiled to an :class:`Automaton`: states
with outgoing arcs, each arc carrying a probability, an activity to emit (or none) and a
next state. All cases advance one arc per step, as arrays.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core.errors import ModelError
from intarsia.models.dfg import END
from intarsia.models.petri import PetriNet
from intarsia.simulate._keys import Keys, derive, stream, uniform
from intarsia.simulate._markov import Markov
from intarsia.simulate._spec import as_mapping

__all__ = ["Automaton", "Sequences", "from_markov", "from_petri", "run", "run_net"]

Ints = NDArray[np.int64]
_STEP = stream("automaton", "step")


@dataclass(frozen=True, slots=True)
class Automaton:
    """A probabilistic automaton in CSR form."""

    labels: tuple[str, ...]
    start: int
    arc_lo: Ints  # arcs of state s are arc_lo[s]:arc_lo[s + 1]
    arc_cum: NDArray[np.float64]  # s + cumulative probability inside state s
    arc_emit: Ints  # index into labels, or -1 for a silent arc
    arc_next: Ints  # next state, or -1 when the case ends
    accepting: NDArray[np.bool_]  # a state without arcs is a proper end

    @property
    def n_states(self) -> int:
        return int(self.arc_lo.shape[0]) - 1


@dataclass(frozen=True, slots=True)
class Sequences:
    """Played-out traces: ``codes`` holds the traces one after another."""

    lengths: Ints
    codes: Ints
    incomplete: NDArray[np.bool_]


def _build(
    labels: tuple[str, ...],
    start: int,
    arcs: list[list[tuple[float, int, int]]],
    accepting: list[bool],
) -> Automaton:
    lo = np.zeros(len(arcs) + 1, dtype=np.int64)
    cum: list[float] = []
    emit: list[int] = []
    nxt: list[int] = []
    for state, row in enumerate(arcs):
        total = math.fsum(p for p, _, _ in row)
        running = 0.0
        for k, (p, code, target) in enumerate(row):
            running += p / total
            cum.append(state + (1.0 if k == len(row) - 1 else min(running, 1.0)))
            emit.append(code)
            nxt.append(target)
        lo[state + 1] = len(cum)
    return Automaton(
        labels,
        start,
        lo,
        np.asarray(cum, dtype=np.float64),
        np.asarray(emit, dtype=np.int64),
        np.asarray(nxt, dtype=np.int64),
        np.asarray(accepting, dtype=bool),
    )


def from_markov(chain: Markov, /) -> Automaton:
    """Compile a Markov chain: one state per history."""
    table = chain.transitions
    labels = chain.activities
    code = {a: i for i, a in enumerate(labels)}
    index = {history: i for i, history in enumerate(table)}
    order = chain.order
    arcs: list[list[tuple[float, int, int]]] = []
    for history, row in table.items():
        out: list[tuple[float, int, int]] = []
        del row
        for target, p in chain.segments(history):
            if target == END:
                out.append((p, -1, -1))
            else:
                out.append((p, code[target], index[(*history, target)[-order:]]))
        arcs.append(out)
    return _build(labels, index[()], arcs, [True] * len(arcs))


class _Game:
    """The token game of a Petri net on tuples of token counts, with memoized moves."""

    def __init__(self, net: PetriNet, weights: Mapping[str, float] | None) -> None:
        places = [p.name for p in net.places]
        at = {name: i for i, name in enumerate(places)}
        self.labels = net.labels
        code = {a: i for i, a in enumerate(self.labels)}
        self.pre: list[list[tuple[int, int]]] = []
        self.post: list[list[tuple[int, int]]] = []
        self.emit: list[int] = []
        self.weight: list[float] = []
        known = {t.name for t in net.transitions} | set(self.labels)
        if weights is not None:
            weights = as_mapping(weights, "weights", "{'review': 2.0}")
        for name in weights or {}:
            if name not in known:
                raise ModelError(
                    f"weights refers to {name!r}, which is neither a transition name nor a "
                    f"label of the net; labels: {list(self.labels)}"
                )
        for transition in net.transitions:
            self.pre.append([(at[p.name], w) for p, w in net.preset(transition).items()])
            self.post.append([(at[p.name], w) for p, w in net.postset(transition).items()])
            self.emit.append(-1 if transition.label is None else code[transition.label])
            w = 1.0
            if weights:
                w = float(weights.get(transition.name, weights.get(transition.label or "", 1.0)))
                if not w >= 0:
                    raise ModelError(f"weight of transition {transition.name!r} must be >= 0")
            self.weight.append(w)
        self.initial = tuple(net.initial_marking[name] for name in places)
        final = net.final_marking
        self.final = tuple(final[name] for name in places) if len(final) else None
        self.moves: dict[tuple[int, ...], list[tuple[float, int, tuple[int, ...]]]] = {}

    def expand(self, marking: tuple[int, ...]) -> list[tuple[float, int, tuple[int, ...]]]:
        """Return ``[(weight, emitted code, next marking)]`` for the enabled transitions."""
        found = self.moves.get(marking)
        if found is not None:
            return found
        out: list[tuple[float, int, tuple[int, ...]]] = []
        if marking != self.final:
            for t, needs in enumerate(self.pre):
                if self.weight[t] > 0 and all(marking[p] >= w for p, w in needs):
                    tokens = list(marking)
                    for p, w in needs:
                        tokens[p] -= w
                    for p, w in self.post[t]:
                        tokens[p] += w
                    out.append((self.weight[t], self.emit[t], tuple(tokens)))
        self.moves[marking] = out
        return out

    def accepts(self, marking: tuple[int, ...]) -> bool:
        return self.final is None or marking == self.final


def from_petri(
    net: PetriNet, /, *, weights: Mapping[str, float] | None = None, max_states: int = 50_000
) -> Automaton | _Game:
    """Compile a Petri net: one state per reachable marking.

    Returns the game itself instead when more than ``max_states`` markings are reachable
    (an unbounded or very concurrent net); :func:`run_net` then plays case by case.
    """
    if not net.initial_marking.total:
        raise ModelError("the net has an empty initial marking, so nothing can fire")
    game = _Game(net, weights)
    index: dict[tuple[int, ...], int] = {game.initial: 0}
    order = [game.initial]
    arcs: list[list[tuple[float, int, int]]] = []
    accepting: list[bool] = []
    at = 0
    while at < len(order):
        marking = order[at]
        at += 1
        row: list[tuple[float, int, int]] = []
        for w, code, following in game.expand(marking):
            target = index.get(following)
            if target is None:
                if len(order) >= max_states:
                    return game
                target = index[following] = len(order)
                order.append(following)
            row.append((w, code, target))
        arcs.append(row)
        accepting.append(game.accepts(marking))
    return _build(game.labels, 0, arcs, accepting)


def run(auto: Automaton, keys: Keys, /, *, max_length: int) -> Sequences:
    """Play one trace per key. Decision ``t`` of a case uses the uniform number keyed by
    ``(case key, t)``, so runs with equal keys make equal decisions as long as they can.
    """
    n = keys.shape[0]
    state = np.full(n, auto.start, dtype=np.int64)
    active = np.arange(n, dtype=np.int64)
    position = np.zeros(n, dtype=np.int64)
    incomplete = np.zeros(n, dtype=bool)
    chunks: list[tuple[Ints, Ints, Ints]] = []
    limit = 2 * max_length + auto.n_states + 8
    step = 0
    while active.size:
        current = state[active]
        lo, hi = auto.arc_lo[current], auto.arc_lo[current + 1]
        stuck = hi == lo
        if stuck.any():
            incomplete[active[stuck & ~auto.accepting[current]]] = True
            active, current, lo, hi = active[~stuck], current[~stuck], lo[~stuck], hi[~stuck]
            if not active.size:
                break
        if step >= limit:
            incomplete[active] = True
            break
        u = uniform(derive(keys[active], step), _STEP)
        arc = np.clip(np.searchsorted(auto.arc_cum, current + u, side="right"), lo, hi - 1)
        emitted = auto.arc_emit[arc]
        following = auto.arc_next[arc]
        visible = emitted >= 0
        cases = active[visible]
        chunks.append((cases, position[cases], emitted[visible]))
        position[cases] += 1
        state[active] = following
        over = position[active] > max_length
        incomplete[active[over]] = True
        active = active[(following >= 0) & ~over]
        step += 1
    lengths = np.minimum(position, max_length)
    offsets = np.cumsum(lengths) - lengths
    codes = np.empty(int(lengths.sum()), dtype=np.int64)
    for cases, place, emitted in chunks:
        keep = place < max_length
        codes[offsets[cases[keep]] + place[keep]] = emitted[keep]
    return Sequences(lengths, codes, incomplete)


def run_net(game: Any, keys: Keys, /, *, max_length: int) -> Sequences:
    """Play a Petri net case by case (for nets too large to compile)."""
    assert isinstance(game, _Game)
    n = keys.shape[0]
    lengths = np.zeros(n, dtype=np.int64)
    incomplete = np.zeros(n, dtype=bool)
    traces: list[list[int]] = []
    block = 256
    steps = np.arange(block, dtype=np.int64)
    limit = 2 * max_length + 1024
    for i in range(n):
        marking = game.initial
        trace: list[int] = []
        step = 0
        numbers: list[float] = []
        while True:
            moves = game.expand(marking)
            if len(game.moves) > 1_000_000:
                game.moves.clear()
            if not moves:
                incomplete[i] = not game.accepts(marking)
                break
            if step >= limit or len(trace) > max_length:
                incomplete[i] = True
                break
            if step % block == 0:
                numbers = uniform(derive(keys[i : i + 1], step + steps), _STEP).tolist()
            pick = numbers[step % block] * math.fsum(w for w, _, _ in moves)
            chosen = moves[-1]
            for move in moves:
                pick -= move[0]
                if pick < 0:
                    chosen = move
                    break
            if chosen[1] >= 0:
                trace.append(chosen[1])
            marking = chosen[2]
            step += 1
        del trace[max_length:]
        traces.append(trace)
        lengths[i] = len(trace)
    codes = np.fromiter((c for trace in traces for c in trace), dtype=np.int64)
    return Sequences(lengths, codes, incomplete)
