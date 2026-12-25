"""A Petri net compiled to integers: the engine shared by replay, alignments and precision.

Places and transitions become indices, markings become tuples of token counts that are
interned to small integers, and the steps leaving a marking are computed once and kept.
Everything built on top (token replay, the alignment search, the prefix automaton of
precision) therefore pays for a marking only the first time any trace reaches it.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from intarsia.convert import to_petri
from intarsia.core.errors import ModelError
from intarsia.core.log import EventLog
from intarsia.models.bpmn import BPMN
from intarsia.models.dfg import DFG
from intarsia.models.heuristics import HeuristicsNet
from intarsia.models.petri import Marking, PetriNet
from intarsia.models.tree import ProcessTree

__all__ = ["DEFAULT_MAX_STATES", "CompiledNet", "Model", "compile_model", "variant_codes"]

Model: TypeAlias = PetriNet | ProcessTree | DFG | HeuristicsNet | BPMN
"""Anything conformance checking accepts as a process model."""

DEFAULT_MAX_STATES = 50_000
"""Default search budget (states per variant) of everything built on alignments."""

Step: TypeAlias = tuple[int, int]
"""``(transition index, id of the marking reached)``."""

Bounds: TypeAlias = tuple[NDArray[np.int64], NDArray[np.float64], float, bytes, list[float]]
"""``(least, most, distance, key, most as a list)`` of a marking, see ``marking_bounds``."""


class CompiledNet:
    """Integer view of a :class:`~intarsia.models.PetriNet` with memoized firing.

    Attributes
    ----------
    net
        A private copy of the net (the caller's net is never touched or aliased).
    place_names, transition_names
        Names, sorted; indices used everywhere else refer to these tuples.
    labels
        Sorted distinct labels of the visible transitions; ``label_of[t]`` is the index
        of the label of transition ``t`` or ``-1`` for a silent one.
    """

    def __init__(self, net: PetriNet) -> None:
        self.net = net.copy()
        places = self.net.places
        transitions = self.net.transitions
        self.place_names: tuple[str, ...] = tuple(p.name for p in places)
        self.transition_names: tuple[str, ...] = tuple(t.name for t in transitions)
        self.transition_labels: tuple[str | None, ...] = tuple(t.label for t in transitions)
        # an empty-string label is a legal activity: do not confuse it with "silent"
        self.labels: tuple[str, ...] = tuple(
            sorted({t.label for t in transitions if t.label is not None})
        )
        self.label_index: dict[str, int] = {label: i for i, label in enumerate(self.labels)}
        self.label_of: tuple[int, ...] = tuple(
            -1 if t.label is None else self.label_index[t.label] for t in transitions
        )
        position = {p: i for i, p in enumerate(places)}
        self.pre: tuple[tuple[tuple[int, int], ...], ...] = tuple(
            tuple((position[p], w) for p, w in self.net.preset(t).items()) for t in transitions
        )
        self.post: tuple[tuple[tuple[int, int], ...], ...] = tuple(
            tuple((position[p], w) for p, w in self.net.postset(t).items()) for t in transitions
        )
        self.consumed: tuple[int, ...] = tuple(sum(w for _, w in arcs) for arcs in self.pre)
        self.produced: tuple[int, ...] = tuple(sum(w for _, w in arcs) for arcs in self.post)
        consumers: list[list[int]] = [[] for _ in places]
        for t, arcs in enumerate(self.pre):
            for p, _ in arcs:
                consumers[p].append(t)
        self.consumers: tuple[tuple[int, ...], ...] = tuple(tuple(c) for c in consumers)
        self.sourceless: tuple[int, ...] = tuple(t for t, arcs in enumerate(self.pre) if not arcs)
        self.by_label: tuple[tuple[int, ...], ...] = tuple(
            tuple(t for t, k in enumerate(self.label_of) if k == label)
            for label in range(len(self.labels))
        )
        self.silent: tuple[int, ...] = tuple(t for t, k in enumerate(self.label_of) if k < 0)
        self.silent_consumers: tuple[tuple[int, ...], ...] = tuple(
            tuple(t for t in group if self.label_of[t] < 0) for group in self.consumers
        )
        self.silent_sourceless: tuple[int, ...] = tuple(
            t for t in self.sourceless if self.label_of[t] < 0
        )

        self.markings: list[tuple[int, ...]] = []
        self._ids: dict[tuple[int, ...], int] = {}
        self._steps: list[tuple[Step, ...] | None] = []
        self._silent_steps: list[tuple[Step, ...] | None] = []
        self._visible_steps: list[dict[int, tuple[Step, ...]] | None] = []
        self.initial: int = self.intern(self.encode(self.net.initial_marking))
        self.final: int = self.intern(self.encode(self.net.final_marking))
        self._bounds: tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.bool_]] | None = None
        self._tables: tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.bool_]] | None = None
        # per transition: how firing it changes the step distance of a marking
        self.step_change: list[int] = []
        # per transition: the labels whose ``most`` potential it lowers, with the change
        self.drops: list[tuple[tuple[int, float], ...]] = []
        self._marking_bounds: dict[int, Bounds | None] = {}
        # a silent transition that is the only consumer of each of its input places, none
        # of which belongs to the final marking, has to fire in every completing run and
        # disables nothing: it may always be fired first (see ``forced_step``)
        final = self.markings[self.final]
        self._forcible: tuple[bool, ...] = tuple(
            self.label_of[t] < 0
            and bool(arcs)
            and all(self.consumers[p] == (t,) and final[p] == 0 for p, _ in arcs)
            for t, arcs in enumerate(self.pre)
        )
        self._forced: list[Step | bool | None] = [False] * len(self.markings)

    # ------------------------------------------------------------------ markings

    @property
    def n_places(self) -> int:
        """Number of places."""
        return len(self.place_names)

    @property
    def n_transitions(self) -> int:
        """Number of transitions."""
        return len(self.transition_names)

    def encode(self, marking: Marking) -> tuple[int, ...]:
        """Token counts of ``marking`` in place order."""
        index = {name: i for i, name in enumerate(self.place_names)}
        vector = [0] * len(self.place_names)
        for place, tokens in marking.items():
            vector[index[place.name]] = tokens
        return tuple(vector)

    def decode(self, mid: int) -> Marking:
        """The :class:`~intarsia.models.Marking` with id ``mid``."""
        vector = self.markings[mid]
        return Marking({self.place_names[i]: k for i, k in enumerate(vector) if k})

    def intern(self, vector: tuple[int, ...]) -> int:
        """Id of the marking ``vector``, allocating one if it is new."""
        mid = self._ids.get(vector)
        if mid is None:
            mid = self._ids[vector] = len(self.markings)
            self.markings.append(vector)
            self._steps.append(None)
            self._silent_steps.append(None)
            self._visible_steps.append(None)
            if hasattr(self, "_forced"):
                self._forced.append(False)
        return mid

    # ------------------------------------------------------------------ firing

    def fire(self, vector: tuple[int, ...], t: int) -> tuple[int, ...]:
        """Fire transition ``t`` in ``vector`` without checking that it is enabled."""
        tokens = list(vector)
        for p, w in self.pre[t]:
            tokens[p] -= w
        for p, w in self.post[t]:
            tokens[p] += w
        return tuple(tokens)

    def steps(self, mid: int) -> tuple[Step, ...]:
        """All enabled steps of marking ``mid``, ordered by transition name."""
        found = self._steps[mid]
        if found is None:
            vector = self.markings[mid]
            candidates = set(self.sourceless)
            for p, k in enumerate(vector):
                if k:
                    candidates.update(self.consumers[p])
            out: list[Step] = []
            pre = self.pre
            for t in sorted(candidates):
                for p, w in pre[t]:
                    if vector[p] < w:
                        break
                else:
                    out.append((t, self.intern(self.fire(vector, t))))
            found = self._steps[mid] = tuple(out)
        return found

    def silent_steps(self, mid: int) -> tuple[Step, ...]:
        """Enabled silent steps of marking ``mid`` (computed without the visible ones)."""
        found = self._silent_steps[mid]
        if found is None:
            vector = self.markings[mid]
            candidates = set(self.silent_sourceless)
            silent_consumers = self.silent_consumers
            for p, k in enumerate(vector):
                if k and silent_consumers[p]:
                    candidates.update(silent_consumers[p])
            out: list[Step] = []
            pre = self.pre
            for t in sorted(candidates):
                for p, w in pre[t]:
                    if vector[p] < w:
                        break
                else:
                    out.append((t, self.intern(self.fire(vector, t))))
            found = self._silent_steps[mid] = tuple(out)
        return found

    def enabled_with_label(self, mid: int, label: int) -> list[int]:
        """Transitions carrying ``label`` that are enabled in marking ``mid``."""
        vector = self.markings[mid]
        pre = self.pre
        out = []
        for t in self.by_label[label]:
            for p, w in pre[t]:
                if vector[p] < w:
                    break
            else:
                out.append(t)
        return out

    def visible_steps(self, mid: int) -> dict[int, tuple[Step, ...]]:
        """Enabled visible steps of marking ``mid`` grouped by label index."""
        found = self._visible_steps[mid]
        if found is None:
            groups: dict[int, list[Step]] = {}
            label_of = self.label_of
            for step in self.steps(mid):
                label = label_of[step[0]]
                if label >= 0:
                    groups.setdefault(label, []).append(step)
            found = self._visible_steps[mid] = {k: tuple(v) for k, v in groups.items()}
        return found

    def forced_step(self, mid: int) -> Step | None:
        """An enabled silent step that can be taken first without losing any run, if any.

        Such a transition is the only consumer of its input places and those places are
        not part of the final marking. Every run from here to the final marking must fire
        it, and since nothing else needs its input tokens, the first firing can be moved
        to the front of the run: the transitions fired, and so the cost, stay the same.
        A search may therefore follow this step alone and ignore every other move.
        """
        found = self._forced[mid]
        if found is False:
            found = None
            forcible = self._forcible
            for step in self.steps(mid):
                if forcible[step[0]]:
                    found = step
                    break
            self._forced[mid] = found
        return found  # type: ignore[return-value]

    # ------------------------------------------------------------------ structural bounds

    def bounds(self) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.bool_]]:
        """Per place and label: the fewest and the most firings a token still implies.

        Returns ``(least, most, stuck)``:

        ``least[p, a]``
            Every firing sequence that starts with a token on ``p`` and ends in the final
            marking fires a transition labelled ``a`` at least this often. It solves
            ``least[p] = min over consumers t of ([t is a] + max over the outputs q of t
            of least[q])`` with ``least[p] = 0`` for places of the final marking: the
            token has to leave through *some* consumer, whose outputs all have to leave
            in turn. Of the solutions the one reached from above is taken, which counts
            only finite ways out (a token cannot leave by going round a loop for ever).
        ``most[p, a]``
            A potential: ``sum(tokens * most)`` over a marking bounds the number of
            ``a``-firings of any firing sequence from it. It is the least solution of
            ``most[p] = max over consumers t of ([t is a] + sum over outputs of weight *
            most[q])``, ``inf`` where a cycle keeps producing.
        ``stuck[p]``
            A token on ``p`` can never be removed, so no marking with one reaches the
            final marking.
        """
        if self._bounds is not None:
            return self._bounds
        n_places, n_labels = self.n_places, len(self.labels)
        final = self.markings[self.final]
        one_hot = np.zeros((self.n_transitions, n_labels), dtype=np.int64)
        for t, label in enumerate(self.label_of):
            if label >= 0:
                one_hot[t, label] = 1

        # -- stuck: least fixpoint of "can leave"
        leaves = [final[p] > 0 for p in range(n_places)]
        changed = True
        while changed:
            changed = False
            for p in range(n_places):
                if not leaves[p] and any(
                    all(leaves[q] for q, _ in self.post[t]) for t in self.consumers[p]
                ):
                    leaves[p] = changed = True
        stuck = np.array([not x for x in leaves], dtype=bool)

        # places closest to the end first, so that one sweep usually suffices
        order = self._sink_first_order()

        # -- least: iterate downwards from "infinity". The equation also has smaller
        # solutions in which a token only ever travels round a cycle; those describe no
        # finite run. Starting from above gives the value of the cheapest *finite* way
        # out (as shortest paths do), which is the bound every completing run obeys.
        far = 10**9
        least = np.zeros((n_places, n_labels), dtype=np.int64)
        usable = [
            [t for t in self.consumers[p] if all(leaves[q] for q, _ in self.post[t])]
            for p in range(n_places)
        ]
        zero = np.zeros(n_labels, dtype=np.int64)
        if n_labels:
            open_places = [p for p in order if final[p] == 0 and not stuck[p]]
            least[open_places] = far
            changed = True
            while changed:
                changed = False
                for p in open_places:
                    best: NDArray[np.int64] | None = None
                    for t in usable[p]:
                        outs = [q for q, _ in self.post[t]]
                        value = one_hot[t] + (least[outs].max(axis=0) if outs else zero)
                        best = value if best is None else np.minimum(best, value)
                    if best is not None:
                        best = np.minimum(best, least[p])
                        if not np.array_equal(best, least[p]):
                            least[p] = best
                            changed = True
            least[least >= far] = 0  # no finite way out was found: claim nothing

        # -- most: per strongly connected component of the place graph, sinks first
        most = np.zeros((n_places, n_labels), dtype=np.float64)
        if n_labels:
            for component in self._components():
                rounds = len(component) + 1
                moving = np.zeros(n_labels, dtype=bool)
                for _ in range(rounds + 1):
                    moving[:] = False
                    for p in component:
                        value = most[p]
                        for t in self.consumers[p]:
                            candidate = one_hot[t].astype(np.float64)
                            for q, w in self.post[t]:
                                candidate = candidate + w * most[q]
                            value = np.maximum(value, candidate)
                        grew = value > most[p]
                        if grew.any():
                            moving |= grew
                            most[p] = value
                    if not moving.any():
                        break
                if moving.any():  # still growing after enough rounds: a producing cycle
                    for p in component:
                        most[p, moving] = np.inf
            for t in self.sourceless:  # fires forever, whatever the marking
                reach = one_hot[t].astype(np.float64)
                for q, w in self.post[t]:
                    reach = reach + w * most[q]
                most[:, reach > 0] = np.inf
        self._bounds = (least, most, stuck)
        return self._bounds

    def _place_successors(self) -> list[list[int]]:
        out: list[set[int]] = [set() for _ in range(self.n_places)]
        for p in range(self.n_places):
            for t in self.consumers[p]:
                out[p].update(q for q, _ in self.post[t])
        return [sorted(s) for s in out]

    def _sink_first_order(self) -> list[int]:
        """Places by distance to a place of the final marking (breadth-first, backwards)."""
        successors = self._place_successors()
        predecessors: list[list[int]] = [[] for _ in range(self.n_places)]
        for p, targets in enumerate(successors):
            for q in targets:
                predecessors[q].append(p)
        final = self.markings[self.final]
        order = [p for p in range(self.n_places) if final[p] > 0]
        seen = set(order)
        at = 0
        while at < len(order):
            for p in predecessors[order[at]]:
                if p not in seen:
                    seen.add(p)
                    order.append(p)
            at += 1
        order.extend(p for p in range(self.n_places) if p not in seen)
        return order

    def _components(self) -> list[list[int]]:
        """Strongly connected components of the place graph, successors before predecessors.

        Tarjan's algorithm, iterative so that long chains cannot hit the recursion limit.
        """
        successors = self._place_successors()
        n = self.n_places
        index = [-1] * n
        low = [0] * n
        on_stack = [False] * n
        stack: list[int] = []
        components: list[list[int]] = []
        counter = 0
        for root in range(n):
            if index[root] >= 0:
                continue
            work = [(root, 0)]
            index[root] = low[root] = counter
            counter += 1
            stack.append(root)
            on_stack[root] = True
            while work:
                node, child = work[-1]
                if child < len(successors[node]):
                    work[-1] = (node, child + 1)
                    nxt = successors[node][child]
                    if index[nxt] < 0:
                        index[nxt] = low[nxt] = counter
                        counter += 1
                        stack.append(nxt)
                        on_stack[nxt] = True
                        work.append((nxt, 0))
                    elif on_stack[nxt]:
                        low[node] = min(low[node], index[nxt])
                else:
                    work.pop()
                    if work:
                        parent = work[-1][0]
                        low[parent] = min(low[parent], low[node])
                    if low[node] == index[node]:
                        component = []
                        while True:
                            member = stack.pop()
                            on_stack[member] = False
                            component.append(member)
                            if member == node:
                                break
                        components.append(sorted(component))
        return components

    def _bound_tables(self) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.bool_]]:
        """``least``, and ``most`` with a last column of step distances, ready for products.

        ``most`` is capped at ``1e9`` (more firings than any trace has events) so that
        sums stay exact and free of ``inf - inf``. The extra column holds, per place, how
        many transitions must at least fire to remove a token from it; summed over a
        marking it tells a search which of two equally cheap states is closer to the end.
        """
        if self._tables is None:
            least, most, stuck = self.bounds()
            final = self.markings[self.final]
            steps = np.zeros(self.n_places, dtype=np.float64)
            usable = [
                [t for t in self.consumers[p] if not any(stuck[q] for q, _ in self.post[t])]
                for p in range(self.n_places)
            ]
            order = self._sink_first_order()
            for _ in range(self.n_places + 1):
                changed = False
                for p in order:
                    if final[p] > 0 or stuck[p] or not usable[p]:
                        continue
                    value = min(
                        1.0 + max((steps[q] for q, _ in self.post[t]), default=0.0)
                        for t in usable[p]
                    )
                    if value != steps[p]:
                        steps[p] = value
                        changed = True
                if not changed:
                    break
            table = np.concatenate([np.minimum(most, 1e9), steps[:, None]], axis=1)
            self._tables = (least, table, stuck)
            self.step_change = [
                int(sum(w * steps[q] for q, w in post) - sum(w * steps[p] for p, w in pre))
                for pre, post in zip(self.pre, self.post, strict=True)
            ]
            n_labels = len(self.labels)
            drops: list[tuple[tuple[int, float], ...]] = []
            for pre, post in zip(self.pre, self.post, strict=True):
                change = np.zeros(n_labels, dtype=np.float64)
                for q, w in post:
                    change += w * table[q, :n_labels]
                for p, w in pre:
                    change -= w * table[p, :n_labels]
                drops.append(tuple((int(a), float(change[a])) for a in np.nonzero(change < 0)[0]))
            self.drops = drops
        return self._tables

    def marking_bounds(self, mid: int) -> Bounds | None:
        """``(least, most, distance, key, most_list)`` of any completion from ``mid``.

        ``least`` and ``most`` bound the number of firings per label; ``distance`` is a
        rough number of transitions still to fire; ``key`` identifies the pair of bounds
        (many markings share one). ``None`` means the marking cannot reach the final
        marking at all.
        """
        try:
            return self._marking_bounds[mid]
        except KeyError:
            pass
        least, table, stuck = self._bound_tables()
        vector = np.array(self.markings[mid], dtype=np.int64)
        marked = vector > 0
        result: Bounds | None
        if bool((marked & stuck).any()):
            result = None
        else:
            n_labels = len(self.labels)
            totals = vector @ table
            if n_labels and bool(marked.any()):
                low = least[marked].max(axis=0)
            else:
                low = np.zeros(n_labels, dtype=np.int64)
            high = totals[:n_labels]
            result = (
                low,
                high,
                float(totals[n_labels]),
                low.tobytes() + high.tobytes(),
                high.tolist(),
            )
        self._marking_bounds[mid] = result
        return result


# ---------------------------------------------------------------------- coercion


@lru_cache(maxsize=32)
def _compile_tree(tree: ProcessTree) -> PetriNet:
    return to_petri(tree)


def compile_model(model: Model | CompiledNet, what: str) -> CompiledNet:
    """Turn any supported model into a fresh :class:`CompiledNet` (converting once)."""
    if isinstance(model, CompiledNet):
        return model
    if isinstance(model, PetriNet):
        return CompiledNet(model)
    if isinstance(model, ProcessTree):
        return CompiledNet(_compile_tree(model))
    if isinstance(model, DFG | HeuristicsNet | BPMN):
        return CompiledNet(to_petri(model))
    raise ModelError(
        f"{what} needs model= to be a PetriNet, ProcessTree, DFG, HeuristicsNet or BPMN, "
        f"got {type(model).__name__}"
    )


def variant_codes(
    log: EventLog, net: CompiledNet
) -> tuple[list[tuple[str, ...]], NDArray[np.int64], list[list[int]]]:
    """Variants of ``log``, their case counts and their label indices in ``net``.

    A label the net does not know becomes ``-1 - k`` where ``k`` is its position in
    ``log.activities``, so unknown labels stay distinguishable from each other.
    """
    if log.n_cases == 0:
        return [], np.zeros(0, dtype=np.int64), []
    table = log.variants()
    variants: list[tuple[str, ...]] = list(table["variant"])
    # core is renaming this column from "count" to "cases": accept either
    counts = np.asarray(table["cases" if "cases" in table.columns else "count"], dtype=np.int64)
    lookup = {label: net.label_index.get(label, -1 - k) for k, label in enumerate(log.activities)}
    codes = [[lookup[label] for label in variant] for variant in variants]
    return variants, counts, codes
