"""Control flow of a simulation run as a "plan" (internal).

A plan lists, for a set of cases, every activity instance that will happen and what it
has to wait for. Nodes are numbered so that a node's predecessors have smaller numbers:

* the first nodes are the *arrival* nodes, one per case;
* an *activity* node has exactly one predecessor;
* a *gate* node joins parallel branches: it is done when all its predecessors are.

Building the plan is vectorized over cases: every tree node is visited once per loop
round with arrays of "tokens". The time dimension is added later (``_timing``), which is
what allows the same plan to be timed with or without queueing for resources.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core.errors import ModelError
from intarsia.models.tree import Operator
from intarsia.simulate._automaton import Sequences
from intarsia.simulate._flow import Node, Probabilities, default_entry, walk
from intarsia.simulate._keys import Keys, derive, mix64, stream, uniform
from intarsia.simulate._spec import By, split

__all__ = ["ACTIVITY", "ARRIVAL", "GATE", "Plan", "plan_sequences", "plan_tree"]

Ints = NDArray[np.int64]
Lookup = Callable[[str], NDArray[Any]]

ARRIVAL, ACTIVITY, GATE = 0, 1, 2
_SLACK = 1e-9


@dataclass(slots=True)
class Plan:
    """Activity instances and their precedence, for a set of cases."""

    cases: Ints  # global case index of each local case
    labels: tuple[str, ...]
    loc: Ints  # local case of every node
    act: Ints  # index into labels; -1 for arrival and gate nodes
    pred: Ints  # predecessor of an activity node; -1 otherwise
    ukey: Keys  # key of the random numbers of an activity node
    batches: list[tuple[int, int, int, list[Ints] | None]]  # (kind, lo, hi, gate preds)
    incomplete: NDArray[np.bool_]  # per local case: the run did not finish properly
    # Filled in by the process (all per node):
    dur: Ints = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    wait: Ints = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    pool: Ints = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    cal: Ints = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    pools: list[tuple[str, int]] = field(default_factory=list)  # (name, capacity; 0: no limit)
    calendars: list[Any] = field(default_factory=list)

    @property
    def n_nodes(self) -> int:
        return int(self.loc.shape[0])


class _Builder:
    def __init__(self, n_cases: int) -> None:
        local = np.arange(n_cases, dtype=np.int64)
        self.n = n_cases
        self.loc: list[Ints] = [local]
        self.act: list[Ints] = [np.full(n_cases, -1, dtype=np.int64)]
        self.pred: list[Ints] = [np.full(n_cases, -1, dtype=np.int64)]
        self.ukey: list[Keys] = [np.zeros(n_cases, dtype=np.uint64)]
        self.batches: list[tuple[int, int, int, list[Ints] | None]] = [(ARRIVAL, 0, n_cases, None)]

    def activities(self, code: int | Ints, loc: Ints, pred: Ints, ukey: Keys) -> Ints:
        m = loc.shape[0]
        self.loc.append(loc)
        self.act.append(np.full(m, code, dtype=np.int64) if isinstance(code, int) else code)
        self.pred.append(pred)
        self.ukey.append(ukey)
        self.batches.append((ACTIVITY, self.n, self.n + m, None))
        self.n += m
        return np.arange(self.n - m, self.n, dtype=np.int64)

    def gate(self, loc: Ints, preds: list[Ints]) -> Ints:
        m = loc.shape[0]
        self.loc.append(loc)
        self.act.append(np.full(m, -1, dtype=np.int64))
        self.pred.append(np.full(m, -1, dtype=np.int64))
        self.ukey.append(np.zeros(m, dtype=np.uint64))
        self.batches.append((GATE, self.n, self.n + m, preds))
        self.n += m
        return np.arange(self.n - m, self.n, dtype=np.int64)

    def finish(self, cases: Ints, labels: tuple[str, ...], incomplete: NDArray[np.bool_]) -> Plan:
        return Plan(
            cases,
            labels,
            np.concatenate(self.loc),
            np.concatenate(self.act),
            np.concatenate(self.pred),
            np.concatenate(self.ukey),
            self.batches,
            incomplete,
        )


@dataclass(slots=True)
class _Tokens:
    """A batch of executions of a tree node: one entry per (case, loop round)."""

    loc: Ints  # local case
    key: Keys
    dep: Ints  # node each token waits for

    def take(self, index: NDArray[np.intp]) -> _Tokens:
        return _Tokens(self.loc[index], self.key[index], self.dep[index])


def _column(spec: Any, lookup: Lookup, loc: Ints) -> NDArray[np.float64]:
    """Evaluate a probability (a number or a ``By``) for every token."""
    if not isinstance(spec, By):
        return np.full(loc.shape[0], float(spec))
    out = np.empty(loc.shape[0], dtype=np.float64)
    for index, value in split(spec, lambda name: lookup(name)[loc]):
        out[slice(None) if index is None else index] = float(value)
    return out


def _fill(columns: list[NDArray[np.float64] | None], budget: Any, what: str) -> NDArray[np.float64]:
    """Stack branch probabilities; unspecified branches share what is left of ``budget``."""
    known = [c for c in columns if c is not None]
    used = np.sum(known, axis=0) if known else 0.0
    missing = len(columns) - len(known)
    rest = np.asarray((budget - used) / missing) if missing else None
    if rest is not None and float(np.min(rest, initial=0.0)) < -_SLACK:
        raise ModelError(
            f"the probabilities given for {what} add up to more than the "
            f"{float(np.max(budget)):g} available"
        )
    if rest is not None and rest.ndim == 0:
        rest = np.full(known[0].shape[0], float(rest))
    filled = [np.maximum(rest, 0.0) if c is None else c for c in columns]
    return np.stack(filled, axis=1)


class _TreeRun:
    def __init__(
        self,
        root: Node,
        probabilities: Probabilities,
        redo: float,
        lookup: Lookup,
        n_cases: int,
        max_length: int,
    ) -> None:
        self.probabilities = probabilities
        self.redo = redo
        self.lookup = lookup
        self.max_rounds = max_length
        self.builder = _Builder(n_cases)
        self.overflow = np.zeros(n_cases, dtype=bool)
        self.labels = tuple(sorted({n.label for n in walk(root) if n.label is not None}))
        self.code = {a: i for i, a in enumerate(self.labels)}

    # -- choices ---------------------------------------------------------------------

    def _branch(self, node: Node, tokens: _Tokens) -> Ints:
        """Pick a child of an XOR node for every token."""
        entries = self.probabilities.get(node.uid, default_entry(node))
        n = tokens.loc.shape[0]
        columns = [None if e is None else _column(e, self.lookup, tokens.loc) for e in entries]
        if all(c is None for c in columns):
            columns[0] = np.full(n, 1.0 / len(columns))
        table = _fill(columns, 1.0, f"the choice {node.uid}")
        total = table.sum(axis=1)
        if float(np.max(np.abs(total - 1.0), initial=0.0)) > 1e-6:
            raise ModelError(
                f"the branch probabilities of a choice must add up to 1, got "
                f"{float(total[int(np.argmax(np.abs(total - 1.0)))]):.6g} (choice {node.uid}); "
                "leave one branch unspecified to give it the remainder"
            )
        u = uniform(tokens.key, stream("choice", node.uid))
        edges = np.cumsum(table, axis=1)
        return np.minimum((u[:, None] >= edges).sum(axis=1), len(entries) - 1)

    def _again(self, node: Node, tokens: _Tokens, round_: int) -> Ints:
        """For every token: the redo part to run next, or -1 to leave the loop."""
        total, parts = self.probabilities.get(node.uid, default_entry(node))
        n = tokens.loc.shape[0]
        columns = [None if e is None else _column(e, self.lookup, tokens.loc) for e in parts]
        if total is None:
            columns = [np.full(n, self.redo / len(parts)) if c is None else c for c in columns]
            table = np.stack(columns, axis=1)
        else:
            table = _fill(columns, _column(total, self.lookup, tokens.loc), f"loop {node.uid}")
        stay = table.sum(axis=1)
        if float(np.max(stay, initial=0.0)) >= 1.0:
            raise ModelError(
                f"loop {node.uid} would never end: its redo probabilities add up to "
                f"{float(np.max(stay)):.6g}; they must stay below 1"
            )
        u = uniform(derive(tokens.key, round_), stream("loop", node.uid))
        edges = np.cumsum(table, axis=1)
        part = (u[:, None] >= edges).sum(axis=1)
        return np.where(part >= len(parts), -1, part)

    # -- the tree walk: a generator per node, driven by an explicit stack --------------

    def _visit(self, node: Node, tokens: _Tokens) -> Generator[tuple[Node, _Tokens], Ints, Ints]:
        if node.op is None:
            if node.label is None or tokens.loc.shape[0] == 0:
                return tokens.dep
            ukey = mix64(tokens.key ^ stream("leaf", node.uid))
            return self.builder.activities(self.code[node.label], tokens.loc, tokens.dep, ukey)
        if node.op is Operator.SEQUENCE:
            dep = tokens.dep
            for child in node.children:
                dep = yield child, _Tokens(tokens.loc, tokens.key, dep)
            return dep
        if node.op is Operator.PARALLEL:
            ends: list[Ints] = []
            for child in node.children:
                ends.append((yield child, tokens))
            if len(ends) == 1 or tokens.loc.shape[0] == 0:
                return ends[0]
            return self.builder.gate(tokens.loc, ends)
        if node.op is Operator.XOR:
            pick = self._branch(node, tokens)
            out = np.empty(tokens.loc.shape[0], dtype=np.int64)
            for k, child in enumerate(node.children):
                index = np.flatnonzero(pick == k)
                if index.size:
                    out[index] = yield child, tokens.take(index)
            return out
        body, redo = node.children[0], node.children[1:]
        dep = yield body, tokens
        dep = dep.copy()
        active = np.arange(tokens.loc.shape[0])
        round_ = 0
        while active.size:
            part = self._again(node, tokens.take(active), round_)
            going = part >= 0
            active, part = active[going], part[going]
            if not active.size:
                break
            if round_ >= self.max_rounds:
                self.overflow[tokens.loc[active]] = True
                break
            inner = _Tokens(tokens.loc[active], derive(tokens.key[active], round_), dep[active])
            for k, child in enumerate(redo):
                index = np.flatnonzero(part == k)
                if index.size:
                    inner.dep[index] = yield child, inner.take(index)
            dep[active] = yield body, inner
            round_ += 1
        return dep

    def run(self, root: Node, keys: Keys) -> None:
        n = keys.shape[0]
        start = _Tokens(np.arange(n, dtype=np.int64), keys, np.arange(n, dtype=np.int64))
        stack = [self._visit(root, start)]
        value: Any = None
        while stack:
            try:
                node, tokens = stack[-1].send(value)
            except StopIteration as stop:
                stack.pop()
                value = stop.value
            else:
                stack.append(self._visit(node, tokens))
                value = None


def plan_tree(
    root: Node,
    probabilities: Probabilities,
    /,
    *,
    redo: float,
    cases: Ints,
    keys: Keys,
    lookup: Lookup,
    max_length: int,
) -> Plan:
    """Plan the cases of a process tree."""
    run = _TreeRun(root, probabilities, redo, lookup, cases.shape[0], max_length)
    run.run(root, keys)
    plan = run.builder.finish(cases, run.labels, run.overflow)
    return plan


def plan_sequences(
    played: Sequences, labels: tuple[str, ...], /, *, cases: Ints, keys: Keys
) -> Plan:
    """Plan cases whose traces are already known (Markov chains, Petri nets): a chain."""
    n = cases.shape[0]
    lengths = played.lengths
    total = int(lengths.sum())
    builder = _Builder(n)
    if total:
        offsets = np.cumsum(lengths) - lengths
        loc = np.repeat(np.arange(n, dtype=np.int64), lengths)
        position = np.arange(total, dtype=np.int64) - np.repeat(offsets, lengths)
        order = np.argsort(position, kind="stable")  # by position, then by case
        rank = np.empty(total, dtype=np.int64)
        rank[order] = np.arange(total, dtype=np.int64)
        ids = n + rank
        pred = np.where(position > 0, np.concatenate(([0], ids[:-1])), loc)
        names = np.array([stream("leaf", label) for label in labels], dtype=np.uint64)
        ukey = mix64(derive(keys[loc], position) ^ names[played.codes])
        bounds = np.concatenate(([0], np.cumsum(np.bincount(position))))
        for lo, hi in zip(bounds[:-1].tolist(), bounds[1:].tolist(), strict=True):
            chunk = order[lo:hi]
            builder.activities(played.codes[chunk], loc[chunk], pred[chunk], ukey[chunk])
    return builder.finish(cases, labels, played.incomplete)


def lookup_for(attributes: Mapping[str, NDArray[Any]], /) -> Lookup:
    """Return the function that fetches a case attribute, with a helpful error."""

    def lookup(name: str) -> NDArray[Any]:
        try:
            return attributes[name]
        except KeyError:
            raise ModelError(
                f"a parameter depends on the case attribute {name!r}, which this process "
                f"does not define; its attributes are {list(attributes)}"
            ) from None

    return lookup
