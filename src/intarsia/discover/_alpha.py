"""The alpha algorithm (van der Aalst, Weijters, Maruster) and its short-loop extension."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from intarsia.convert._petri import Names
from intarsia.core.errors import EmptyLogError, OptionError
from intarsia.core.log import EventLog
from intarsia.core.piece import piece
from intarsia.models.petri import PetriNet

__all__ = ["alpha"]

_VARIANTS = ("classic", "plus")


def _follows(log: EventLog) -> NDArray[np.bool_]:
    """``follows[a, b]``: an event of ``b`` comes directly after an event of ``a``."""
    n = log.n_activities
    codes = log.activity_codes.astype(np.int64)
    same_case = log.case_index[1:] == log.case_index[:-1]
    out = np.zeros(n * n, dtype=bool)
    out[(codes[:-1] * n + codes[1:])[same_case]] = True
    return out.reshape(n, n)


def _triangles(log: EventLog) -> NDArray[np.bool_]:
    """``triangles[a, b]``: the pattern ``a b a`` occurs (with ``a != b``)."""
    n = log.n_activities
    codes = log.activity_codes.astype(np.int64)
    case = log.case_index
    out = np.zeros(n * n, dtype=bool)
    if codes.shape[0] >= 3:
        hit = (case[2:] == case[:-2]) & (codes[2:] == codes[:-2]) & (codes[1:-1] != codes[:-2])
        out[(codes[:-2] * n + codes[1:-1])[hit]] = True
    return out.reshape(n, n)


def _maximal_cliques(neighbours: list[int]) -> Iterator[int]:
    """Bron-Kerbosch with pivoting over bit sets, without recursion."""
    stack = [(0, (1 << len(neighbours)) - 1, 0)]
    while stack:
        clique, candidates, excluded = stack.pop()
        if not candidates:
            if not excluded:
                yield clique
            continue
        pool = candidates | excluded
        pivot, most = 0, -1
        while pool:
            bit = pool & -pool
            pool ^= bit
            v = bit.bit_length() - 1
            shared = (candidates & neighbours[v]).bit_count()
            if shared > most:
                pivot, most = v, shared
        extend = candidates & ~neighbours[pivot]
        while extend:
            bit = extend & -extend
            extend ^= bit
            v = bit.bit_length() - 1
            stack.append((clique | bit, candidates & neighbours[v], excluded & neighbours[v]))
            candidates ^= bit
            excluded |= bit


def _maximal_pairs(
    causal: NDArray[np.bool_], unrelated: NDArray[np.bool_]
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """All maximal ``(A, B)``: ``a -> b`` across, and ``#`` inside ``A`` and inside ``B``.

    Take two copies of every activity that is unrelated to itself, an *input* copy and an
    *output* copy; join two input copies (two output copies) when the activities are
    unrelated, and an input copy of ``a`` with an output copy of ``b`` when ``a -> b``.
    The valid pairs are exactly the cliques of this graph, so the maximal pairs are its
    maximal cliques that have activities on both sides.
    """
    n = causal.shape[0]
    usable = [i for i in range(n) if unrelated[i, i]]
    m = len(usable)
    neighbours = [0] * (2 * m)
    for x, a in enumerate(usable):
        for y, b in enumerate(usable):
            if x != y and unrelated[a, b]:
                neighbours[x] |= 1 << y
                neighbours[m + x] |= 1 << (m + y)
            if causal[a, b]:
                neighbours[x] |= 1 << (m + y)
                neighbours[m + y] |= 1 << x
    low = (1 << m) - 1
    pairs = []
    for clique in _maximal_cliques(neighbours):
        left, right = clique & low, clique >> m
        if left and right:
            pairs.append(
                (
                    tuple(usable[x] for x in range(m) if left >> x & 1),
                    tuple(usable[x] for x in range(m) if right >> x & 1),
                )
            )
    return sorted(pairs)


@piece
def alpha(log: EventLog, /, *, variant: Literal["classic", "plus"] = "classic") -> PetriNet:
    """Discover a Petri net with the alpha algorithm.

    The algorithm reads the footprint of the log (``a → b``, ``a ∥ b``, ``a # b``) and
    creates one place for every maximal pair of activity sets ``(A, B)`` such that every
    activity of ``A`` causes every activity of ``B`` while the activities inside ``A``,
    and inside ``B``, never follow each other. A start place feeds the start activities
    and the end activities feed an end place.

    The alpha algorithm is the classic teaching algorithm: exact on complete, noise-free
    logs of structured workflow nets, but it does not filter noise and may return nets
    that are not sound. Prefer :func:`inductive` for real data.

    Parameters
    ----------
    log
        The event log.
    variant
        ``"classic"``
            The original algorithm. Activities that directly follow themselves (loops of
            length one) end up disconnected, and loops of length two (``a b a``) are
            mistaken for concurrency.
        ``"plus"``
            Alpha+ (de Medeiros, van der Aalst and Weijters). Loops of length two are
            recognised through the pattern ``a b a``; activities that follow themselves
            are set aside, the rest is mined, and each one is then attached as a self-loop
            to the place between its neighbours.

    Returns
    -------
    PetriNet
        One transition per activity, named after it. Places are ``start``, ``end`` and
        ``p1``, ``p2``, ... (in the order of their input and output activity sets;
        ``net.preset(place)`` and ``net.postset(place)`` give those sets). The initial
        marking is one token in ``start``, the final marking one token in ``end``.

    Raises
    ------
    EmptyLogError
        If the log has no cases.

    Examples
    --------
    >>> import intarsia as ia
    >>> net = ia.discover.alpha(ia.datasets.simple("L1"))  # abcd*3, acbd*2, aed
    >>> net
    PetriNet(6 places · 5 transitions · 14 arcs)
    >>> for place in net.places:
    ...     ins = [t.name for t in net.preset(place)]
    ...     outs = [t.name for t in net.postset(place)]
    ...     print(place.name, ins, outs)
    end ['d'] []
    p1 ['a'] ['b', 'e']
    p2 ['a'] ['c', 'e']
    p3 ['b', 'e'] ['d']
    p4 ['c', 'e'] ['d']
    start [] ['a']
    >>> loops = ia.EventLog.from_text("ac, abc, abbc")
    >>> ia.discover.alpha(loops).preset("b"), ia.discover.alpha(loops, variant="plus").preset("b")
    ({}, {Place('p1'): 1})
    """
    if variant not in _VARIANTS:
        raise OptionError(f"variant must be one of {_VARIANTS}, got {variant!r}")
    if log.n_cases == 0:
        raise EmptyLogError(
            "cannot discover a Petri net from an empty log (0 cases); check the filters "
            "applied before alpha()"
        )
    everything = log.activities
    full = _follows(log)
    self_loops: list[str] = []
    core = log
    if variant == "plus":
        looping = np.diagonal(full).copy()
        self_loops = [a for a, loops in zip(everything, looping.tolist(), strict=True) if loops]
        if self_loops:
            core = log.filter_events(~looping[log.activity_codes])

    net = PetriNet()
    names = Names(everything)
    for activity in everything:
        net.add_transition(names.label(activity), label=activity)
    if core.n_cases == 0:
        # Every activity repeats itself: one marked place that all of them loop on.
        place = net.add_place(names.fixed("start")).name
        for activity in everything:
            net.add_arc(place, activity)
            net.add_arc(activity, place)
        net.initial_marking = net.final_marking = [place]
        return net

    acts = core.activities
    follows = _follows(core)
    backward = follows.T
    if variant == "plus":
        triangles = _triangles(core)
        diamond = triangles & triangles.T  # a b a and b a b: a loop of length two
        causal = follows & (~backward | diamond)
    else:
        causal = follows & ~backward
    unrelated = ~follows & ~backward

    start = net.add_place(names.fixed("start")).name
    end = net.add_place(names.fixed("end")).name
    net.initial_marking, net.final_marking = [start], [end]
    codes = core.activity_codes
    for code in np.unique(codes[core.offsets[:-1]]).tolist():
        net.add_arc(start, acts[code])
    for code in np.unique(codes[core.offsets[1:] - 1]).tolist():
        net.add_arc(acts[code], end)
    places: dict[tuple[frozenset[str], frozenset[str]], str] = {}
    for sources, targets in _maximal_pairs(causal, unrelated):
        place = net.add_place(names.new("p")).name
        places[frozenset(acts[i] for i in sources), frozenset(acts[i] for i in targets)] = place
        for i in sources:
            net.add_arc(acts[i], place)
        for i in targets:
            net.add_arc(place, acts[i])

    kept = set(acts)
    code_of = {a: i for i, a in enumerate(everything)}
    for activity in self_loops:
        t = code_of[activity]
        before = {a for a in kept if full[code_of[a], t]}
        after = {a for a in kept if full[t, code_of[a]]}
        wanted = (frozenset(before - after), frozenset(after - before))
        place_name = places.get(wanted)
        if place_name is None:
            # Incomplete or noisy log: take the place that fits the neighbours best.
            scored = [
                (
                    len(ins & wanted[0]) + len(outs & wanted[1]),
                    -len(ins ^ wanted[0]) - len(outs ^ wanted[1]),
                    name,
                )
                for (ins, outs), name in places.items()
                if ins & wanted[0] and outs & wanted[1]
            ]
            if not scored:
                continue  # stays unconnected: nothing in the log says where it belongs
            place_name = max(scored, key=lambda item: (item[0], item[1], item[2]))[2]
        net.add_arc(place_name, activity)
        net.add_arc(activity, place_name)
    return net
