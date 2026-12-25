"""Rank assignment: cycle breaking and the network simplex method.

Follows Gansner, Koutsofios, North and Vo, "A Technique for Drawing Directed Graphs"
(IEEE TSE 19(3), 1993), section 2, and Eades, Lin and Smyth, "A fast and effective
heuristic for the feedback arc set problem" (IPL 47, 1993) for the cycle breaking.
"""

from __future__ import annotations

from collections.abc import Sequence

from intarsia.layout._types import LayoutError

__all__ = ["assign_ranks", "break_cycles", "network_simplex"]

_EPS = 1e-9


# --------------------------------------------------------------------------- cycles


def break_cycles(n: int, edges: Sequence[tuple[int, int, float]]) -> list[bool]:
    """Choose the edges to reverse so that the graph becomes acyclic.

    A weighted greedy feedback arc set: nodes are peeled off as sinks (to the back) and
    sources (to the front); when neither exists, the node with the largest surplus of
    outgoing over incoming weight goes to the front, chosen among the successors of the
    nodes already at the front (so the sequence follows the flow from the start). Edges
    that point backward in the resulting sequence are reversed. A second pass restores
    every reversed edge that can point forward without closing a cycle, heaviest first,
    so the set is minimal.

    Parameters
    ----------
    n
        Number of nodes ``0 .. n-1``.
    edges
        ``(tail, head, weight)``; no self-loops.
    Returns
    -------
    list of bool
        ``True`` for each edge to reverse.

    Examples
    --------
    >>> from intarsia.layout._rank import break_cycles
    >>> break_cycles(3, [(0, 1, 5.0), (1, 2, 5.0), (2, 0, 1.0)])
    [False, False, True]
    """
    m = len(edges)
    out_w = [0.0] * n
    in_w = [0.0] * n
    out_adj: list[list[int]] = [[] for _ in range(n)]
    in_adj: list[list[int]] = [[] for _ in range(n)]
    for k, (u, v, w) in enumerate(edges):
        out_adj[u].append(k)
        in_adj[v].append(k)
        out_w[u] += w
        in_w[v] += w
    out_deg = [len(a) for a in out_adj]
    in_deg = [len(a) for a in in_adj]
    alive = [True] * n
    front: list[int] = []
    back: list[int] = []
    sinks = [v for v in range(n) if out_deg[v] == 0]
    sources = [v for v in range(n) if in_deg[v] == 0 and out_deg[v] != 0]
    remaining = n

    def remove(v: int) -> None:
        nonlocal remaining
        alive[v] = False
        remaining -= 1
        for k in out_adj[v]:
            head = edges[k][1]
            if alive[head]:
                in_deg[head] -= 1
                in_w[head] -= edges[k][2]
                if in_deg[head] == 0 and out_deg[head] != 0:
                    sources.append(head)
        for k in in_adj[v]:
            tail = edges[k][0]
            if alive[tail]:
                out_deg[tail] -= 1
                out_w[tail] -= edges[k][2]
                if out_deg[tail] == 0:
                    sinks.append(tail)

    near = [False] * n

    def mark(v: int) -> None:
        for k in out_adj[v]:
            near[edges[k][1]] = True

    si = so = 0
    while remaining:
        progressed = False
        while so < len(sources):
            v = sources[so]
            so += 1
            if alive[v]:
                front.append(v)
                mark(v)
                remove(v)
                progressed = True
        while si < len(sinks):
            v = sinks[si]
            si += 1
            if alive[v]:
                back.append(v)
                remove(v)
                progressed = True
        if progressed or not remaining:
            continue
        # prefer nodes that the placed prefix already leads to: the order then follows
        # the flow from the start instead of jumping to an unrelated part of a cycle
        best = -1
        best_gain = 0.0
        for only_near in (True, False):
            for v in range(n):
                if alive[v] and (near[v] or not only_near):
                    gain = out_w[v] - in_w[v]
                    if best < 0 or gain > best_gain + _EPS:
                        best, best_gain = v, gain
            if best >= 0:
                break
        front.append(best)
        mark(best)
        remove(best)
    position = [0] * n
    for i, v in enumerate(front + back[::-1]):
        position[v] = i
    flip = [position[u] > position[v] for u, v, _ in edges]

    # restore reversed edges that are not needed, heaviest first
    candidates = sorted((k for k in range(m) if flip[k]), key=lambda k: (-edges[k][2], k))
    if candidates:
        succ: list[list[int]] = [[] for _ in range(n)]
        for k, (u, v, _) in enumerate(edges):
            if flip[k]:
                succ[v].append(u)
            else:
                succ[u].append(v)
        for k in candidates:
            u, v, _ = edges[k]
            # currently v -> u; restoring gives u -> v, legal unless v already reaches u
            succ[v].remove(u)
            if _reaches(succ, v, u):
                succ[v].append(u)
            else:
                succ[u].append(v)
                flip[k] = False
    return flip


def _reaches(succ: list[list[int]], start: int, goal: int) -> bool:
    seen = {start}
    stack = [start]
    while stack:
        x = stack.pop()
        if x == goal:
            return True
        for y in succ[x]:
            if y not in seen:
                seen.add(y)
                stack.append(y)
    return False


# --------------------------------------------------------------------------- simplex


def network_simplex(n: int, edges: Sequence[tuple[int, int, int, float]]) -> list[int]:
    """Optimal ranks of a DAG: minimize ``sum(weight * (rank[head] - rank[tail]))``.

    Parameters
    ----------
    n
        Number of nodes ``0 .. n-1``.
    edges
        ``(tail, head, min_len, weight)`` of an acyclic graph, at most one edge per
        ordered pair. Each edge requires ``rank[head] - rank[tail] >= min_len``.

    Returns
    -------
    list of int
        A rank per node; every connected component starts at rank 0.

    Examples
    --------
    >>> from intarsia.layout._rank import network_simplex
    >>> network_simplex(4, [(0, 1, 1, 1.0), (1, 2, 1, 1.0), (0, 3, 1, 1.0), (3, 2, 1, 5.0)])
    [0, 1, 2, 1]
    """
    rank = [0] * n
    if n == 0:
        return rank
    m = len(edges)
    tails = [e[0] for e in edges]
    heads = [e[1] for e in edges]
    minlen = [e[2] for e in edges]
    weight = [e[3] for e in edges]
    inc: list[list[int]] = [[] for _ in range(n)]  # incident edge ids
    out_adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    for k in range(m):
        inc[tails[k]].append(k)
        inc[heads[k]].append(k)
        out_adj[tails[k]].append(k)
        indeg[heads[k]] += 1

    # initial feasible ranking: longest path from the sources
    queue = [v for v in range(n) if indeg[v] == 0]
    qi = 0
    while qi < len(queue):
        u = queue[qi]
        qi += 1
        for k in out_adj[u]:
            v = heads[k]
            if rank[u] + minlen[k] > rank[v]:
                rank[v] = rank[u] + minlen[k]
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    if len(queue) != n:
        raise LayoutError("network_simplex needs an acyclic graph")

    # a tight spanning forest (one tree per connected component)
    in_tree = [False] * n
    tree_edge = [False] * m
    comp_of = [-1] * n
    roots: list[int] = []
    for root in range(n):
        if in_tree[root]:
            continue
        comp = len(roots)
        roots.append(root)
        members = [root]
        in_tree[root] = True
        comp_of[root] = comp
        frontier = [root]
        while True:
            # grow along tight edges
            while frontier:
                u = frontier.pop()
                for k in inc[u]:
                    v = heads[k] if tails[k] == u else tails[k]
                    if not in_tree[v] and rank[heads[k]] - rank[tails[k]] == minlen[k]:
                        in_tree[v] = True
                        comp_of[v] = comp
                        tree_edge[k] = True
                        members.append(v)
                        frontier.append(v)
            # pull the tree toward the closest outside node
            best = -1
            best_slack = 0
            for u in members:
                for k in inc[u]:
                    v = heads[k] if tails[k] == u else tails[k]
                    if not in_tree[v]:
                        slack = rank[heads[k]] - rank[tails[k]] - minlen[k]
                        if best < 0 or slack < best_slack:
                            best, best_slack = k, slack
            if best < 0:
                break
            delta = best_slack if in_tree[tails[best]] else -best_slack
            for u in members:
                rank[u] += delta
            v = heads[best] if in_tree[tails[best]] else tails[best]
            in_tree[v] = True
            comp_of[v] = comp
            tree_edge[best] = True
            members.append(v)
            frontier.append(v)

    low = [0] * n
    lim = [0] * n
    parent = [-1] * n
    parent_edge = [-1] * n
    cut = [0.0] * m
    postorder: list[int] = []

    def number_tree() -> None:
        postorder.clear()
        counter = 1
        for root in roots:
            parent[root] = -1
            parent_edge[root] = -1
            stack = [(root, 0)]
            low[root] = counter
            while stack:
                v, i = stack[-1]
                adj = inc[v]
                advanced = False
                while i < len(adj):
                    k = adj[i]
                    i += 1
                    if tree_edge[k] and k != parent_edge[v]:
                        w = heads[k] if tails[k] == v else tails[k]
                        parent[w] = v
                        parent_edge[w] = k
                        low[w] = counter
                        stack[-1] = (v, i)
                        stack.append((w, 0))
                        advanced = True
                        break
                if not advanced:
                    stack.pop()
                    lim[v] = counter
                    counter += 1
                    postorder.append(v)

    def cut_values() -> None:
        for v in postorder:
            pe = parent_edge[v]
            if pe < 0:
                continue
            child_is_tail = tails[pe] == v
            value = weight[pe]
            for k in inc[v]:
                if k == pe:
                    continue
                points_to_head = (tails[k] == v) == child_is_tail
                value += weight[k] if points_to_head else -weight[k]
                if tree_edge[k]:
                    value += -cut[k] if points_to_head else cut[k]
            cut[pe] = value

    number_tree()
    cut_values()
    start = 0
    tree_ids = [k for k in range(m) if tree_edge[k]]
    for _ in range(20 * n + 100):
        # leave: a tree edge with negative cut value (cyclic search, as in the paper)
        leave = -1
        count = len(tree_ids)
        for i in range(count):
            k = tree_ids[(start + i) % count]
            if cut[k] < -_EPS:
                leave = k
                start = (start + i + 1) % count
                break
        if leave < 0:
            break
        a, b = tails[leave], heads[leave]
        child = a if parent[a] == b and parent_edge[a] == leave else b
        lo, hi = low[child], lim[child]
        tail_in_subtree = child == a
        # enter: the non-tree edge from the head part to the tail part with least slack
        enter = -1
        enter_slack = 0
        comp = comp_of[a]
        for k in range(m):
            if tree_edge[k] or comp_of[tails[k]] != comp:
                continue
            t_in = lo <= lim[tails[k]] <= hi
            h_in = lo <= lim[heads[k]] <= hi
            if t_in == tail_in_subtree or h_in != tail_in_subtree:
                continue
            slack = rank[heads[k]] - rank[tails[k]] - minlen[k]
            if enter < 0 or slack < enter_slack:
                enter, enter_slack = k, slack
        if enter < 0:
            break  # cannot happen for a negative cut value; be safe
        # shift the subtree so that the entering edge becomes tight
        if enter_slack:
            delta = -enter_slack if tail_in_subtree else enter_slack
            for v in range(n):
                if lo <= lim[v] <= hi:
                    rank[v] += delta
        tree_edge[leave] = False
        tree_edge[enter] = True
        tree_ids[tree_ids.index(leave)] = enter
        number_tree()
        cut_values()

    # normalize each component to start at 0
    least = [0] * len(roots)
    seen = [False] * len(roots)
    for v in range(n):
        c = comp_of[v]
        if not seen[c] or rank[v] < least[c]:
            least[c] = rank[v]
            seen[c] = True
    return [rank[v] - least[comp_of[v]] for v in range(n)]


def _balance(
    n: int, edges: Sequence[tuple[int, int, int, float]], rank: list[int], size: Sequence[int]
) -> None:
    """Move nodes with equal in- and out-weight to the least crowded feasible rank."""
    if not n:
        return
    in_w = [0.0] * n
    out_w = [0.0] * n
    preds: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    succs: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for u, v, length, w in edges:
        out_w[u] += w
        in_w[v] += w
        succs[u].append((v, length))
        preds[v].append((u, length))
    population = [0] * (max(rank) + 1)
    for v in range(n):
        population[rank[v]] += size[v]
    for v in range(n):
        if abs(in_w[v] - out_w[v]) > _EPS or not preds[v] or not succs[v]:
            continue
        lo = max(rank[u] + length for u, length in preds[v])
        hi = min(rank[w] - length for w, length in succs[v])
        if hi <= lo:
            continue
        best = rank[v]
        for r in range(lo, hi + 1):
            if population[r] < population[best] - (size[v] if best == rank[v] else 0):
                best = r
        if best != rank[v]:
            population[rank[v]] -= size[v]
            population[best] += size[v]
            rank[v] = best


# --------------------------------------------------------------------------- driver


def _components(n: int, edges: Sequence[tuple[int, int]], top: int, bottom: int) -> list[int]:
    """Strongly connected component of every node (Tarjan, iterative).

    Edges into ``top`` and out of ``bottom`` do not count: the pins turn them around.
    """
    succ: list[list[int]] = [[] for _ in range(n)]
    for a, b in edges:
        if a != b and b != top and a != bottom:
            succ[a].append(b)
    index = [-1] * n
    low = [0] * n
    on_stack = [False] * n
    component = [-1] * n
    stack: list[int] = []
    counter = 0
    found = 0
    for start in range(n):
        if index[start] >= 0:
            continue
        work = [(start, 0)]
        index[start] = low[start] = counter
        counter += 1
        stack.append(start)
        on_stack[start] = True
        while work:
            v, i = work[-1]
            if i < len(succ[v]):
                work[-1] = (v, i + 1)
                w = succ[v][i]
                if index[w] < 0:
                    index[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on_stack[w] = True
                    work.append((w, 0))
                elif on_stack[w]:
                    low[v] = min(low[v], index[w])
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[v])
            if low[v] == index[v]:
                while True:
                    w = stack.pop()
                    on_stack[w] = False
                    component[w] = found
                    if w == v:
                        break
                found += 1
    return component


def assign_ranks(
    n: int,
    edges: Sequence[tuple[int, int, int, float]],
    pins: Sequence[str | None],
    order: Sequence[float | None] | None = None,
) -> tuple[list[int], list[bool]]:
    """Ranks for a graph with cycles, multi-edges and rank pins.

    Parameters
    ----------
    n
        Number of nodes ``0 .. n-1``.
    edges
        ``(tail, head, min_len, weight)``; no self-loops, duplicates allowed.
    pins
        Per node ``None``, ``"min"``, ``"max"`` or ``"same:<group>"``.
    order
        Per node an optional position along the flow. On every cycle, the edges from a
        later to an earlier node are the reversed ones; only cycles through nodes without
        a hint or with equal hints are left to the cycle-breaking heuristic. An edge that
        lies on no cycle is never reversed.

    Returns
    -------
    ranks : list of int
        Starting at 0 in every connected component.
    reversed : list of bool
        Per edge, whether it points against the ranks (``rank[tail] > rank[head]``, or it
        was turned around to break a cycle or to honor a pin).

    Examples
    --------
    >>> from intarsia.layout._rank import assign_ranks
    >>> assign_ranks(3, [(0, 1, 1, 9.0), (1, 2, 1, 9.0), (2, 0, 1, 1.0)], [None] * 3)
    ([0, 1, 2], [False, False, True])

    With an order hint the heavy edge is the one that goes back:

    >>> assign_ranks(
    ...     3, [(0, 1, 1, 9.0), (1, 2, 1, 9.0), (2, 0, 1, 1.0)], [None] * 3, [1.0, 2.0, 0.0]
    ... )
    ([1, 2, 0], [False, True, False])
    """
    # 1. merge pinned groups into super nodes
    rep = list(range(n))
    first: dict[str, int] = {}
    for v, pin in enumerate(pins):
        if pin is None:
            continue
        if pin in first:
            rep[v] = first[pin]
        else:
            first[pin] = v
    ids: dict[int, int] = {}
    sup = [ids.setdefault(rep[v], len(ids)) for v in range(n)]
    k_sup = len(ids)
    size = [0] * k_sup
    for v in range(n):
        size[sup[v]] += 1
    top = sup[first["min"]] if "min" in first else -1
    bottom = sup[first["max"]] if "max" in first else -1

    # 2. orient: pins win over edge directions, then the order hint, then break the
    #    remaining cycles
    hint: list[float | None] = [None] * k_sup
    if order is not None:
        total = [0.0] * k_sup
        count = [0] * k_sup
        for v, value in enumerate(order):
            if value is not None:
                total[sup[v]] += value
                count[sup[v]] += 1
        hint = [total[a] / count[a] if count[a] else None for a in range(k_sup)]
    # a hint only decides inside a cycle: an edge that lies on no cycle needs no reversing
    component = list(range(k_sup))
    if any(value is not None for value in hint):
        component = _components(k_sup, [(sup[u], sup[v]) for u, v, _, _ in edges], top, bottom)
    reversed_flags = [False] * len(edges)
    cand: list[int] = []
    pairs: dict[tuple[int, int], float] = {}
    for k, (u, v, _, w) in enumerate(edges):
        a, b = sup[u], sup[v]
        if a == b:
            continue
        cand.append(k)
        ha, hb = hint[a], hint[b]
        against = (
            ha is not None
            and hb is not None
            and ha > hb
            and a != top
            and b != bottom
            and component[a] == component[b]
        )
        if b == top or a == bottom or against:
            reversed_flags[k] = True
            a, b = b, a
        pairs[(a, b)] = pairs.get((a, b), 0.0) + w
    pair_list = list(pairs)
    # edges whose direction the hints decide are never turned around again:
    # for the heuristic they weigh more than everything else together
    heavy = 1.0 + 2.0 * sum(pairs.values())
    fixed = {
        (a, b)
        for a, b in pair_list
        if hint[a] is not None
        and hint[b] is not None
        and hint[a] != hint[b]
        and component[a] == component[b]
    }
    flips = break_cycles(
        k_sup, [(a, b, heavy if (a, b) in fixed else pairs[(a, b)]) for a, b in pair_list]
    )
    flip_of = dict(zip(pair_list, flips, strict=True))
    dag: dict[tuple[int, int], tuple[int, float]] = {}
    for k in cand:
        u, v, length, w = edges[k]
        a, b = sup[u], sup[v]
        if not reversed_flags[k] and flip_of.get((a, b), False):
            reversed_flags[k] = True
        if reversed_flags[k]:
            a, b = b, a
        old = dag.get((a, b))
        dag[(a, b)] = (length, w) if old is None else (max(old[0], length), old[1] + w)
    # 3. keep the pinned ranks first / last
    for v in range(k_sup):
        if top >= 0 and v != top and (top, v) not in dag:
            dag[(top, v)] = (0, 0.0)
        if bottom >= 0 and v != bottom and (v, bottom) not in dag:
            dag[(v, bottom)] = (0, 0.0)
    dag_edges = [(a, b, length, w) for (a, b), (length, w) in dag.items()]
    rank = network_simplex(k_sup, dag_edges)
    _balance(k_sup, dag_edges, rank, size)
    ranks = [rank[sup[v]] for v in range(n)]
    least = min(ranks, default=0)
    return [r - least for r in ranks], reversed_flags
