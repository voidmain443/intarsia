"""Adding time to a plan: vectorized, or as a discrete-event simulation (internal).

Without limited resources nothing in one case depends on another case, so start and
completion times are computed batch by batch with array operations.

With limited resources the cases compete, and the plan is run as a discrete-event
simulation. Only the requests for a limited resource go through the event queue (a heap
ordered by the time the request is made); everything else is settled immediately when
its predecessor completes. Requests are served first come, first served by the unit of
the pool that has been free the longest.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.simulate._plan import ACTIVITY, ARRIVAL, Plan

__all__ = ["Timed", "merge", "run"]

Ints = NDArray[np.int64]
_NEVER = -(2**62)


@dataclass(slots=True)
class Timed:
    """Start, completion and resource unit of every node of a plan (ns since the epoch)."""

    start: Ints
    end: Ints
    unit: Ints  # index of the unit inside its pool; -1 if not from a limited pool


def merge(plans: list[Plan], /) -> Plan:
    """Combine plans of disjoint sets of cases into one world.

    Pools with the same name and capacity are shared, as are equal calendars. ``loc`` of
    the result is the **global** case index, and ``cases`` is not meaningful any more.
    """
    labels = tuple(sorted({a for p in plans for a in p.labels}))
    code = {a: i for i, a in enumerate(labels)}
    pools: list[tuple[str, int]] = []
    calendars: list[Any] = []
    parts: dict[str, list[Any]] = {k: [] for k in ("loc", "act", "pred", "ukey", "dur", "wait",
                                                   "pool", "cal")}  # fmt: skip
    batches: list[tuple[int, int, int, list[Ints] | None]] = []
    base = 0
    for plan in plans:
        act_map = np.array([code[a] for a in plan.labels] + [-1], dtype=np.int64)
        pool_map = np.empty(len(plan.pools) + 1, dtype=np.int64)
        pool_map[-1] = -1
        for i, pool in enumerate(plan.pools):
            if pool not in pools:
                pools.append(pool)
            pool_map[i] = pools.index(pool)
        cal_map = np.empty(len(plan.calendars) + 1, dtype=np.int64)
        cal_map[-1] = -1
        for i, cal in enumerate(plan.calendars):
            if cal not in calendars:
                calendars.append(cal)
            cal_map[i] = calendars.index(cal)
        parts["loc"].append(plan.cases[plan.loc])
        parts["act"].append(act_map[plan.act])
        parts["pred"].append(np.where(plan.pred >= 0, plan.pred + base, -1))
        parts["ukey"].append(plan.ukey)
        parts["dur"].append(plan.dur)
        parts["wait"].append(plan.wait)
        parts["pool"].append(pool_map[plan.pool])
        parts["cal"].append(cal_map[plan.cal])
        for kind, lo, hi, preds in plan.batches:
            shifted = None if preds is None else [p + base for p in preds]
            batches.append((kind, lo + base, hi + base, shifted))
        base += plan.n_nodes
    joined = {k: np.concatenate(v) for k, v in parts.items()}
    return Plan(
        np.empty(0, dtype=np.int64),
        labels,
        joined["loc"],
        joined["act"],
        joined["pred"],
        joined["ukey"],
        batches,
        np.empty(0, dtype=bool),
        joined["dur"],
        joined["wait"],
        joined["pool"],
        joined["cal"],
        pools,
        calendars,
    )


def run(plan: Plan, arrival: Ints, /) -> Timed:
    """Time a merged plan. ``arrival[case]`` is the arrival time of each global case."""
    limited = np.array([capacity > 0 for _, capacity in plan.pools], dtype=bool)
    if limited.any() and bool(limited[plan.pool[plan.pool >= 0]].any()):
        return _event_loop(plan, arrival, limited)
    return _vectorized(plan, arrival)


def _vectorized(plan: Plan, arrival: Ints) -> Timed:
    n = plan.n_nodes
    start = np.zeros(n, dtype=np.int64)
    end = np.zeros(n, dtype=np.int64)
    has_calendar = bool((plan.cal >= 0).any())
    for kind, lo, hi, preds in plan.batches:
        if kind == ARRIVAL:
            end[lo:hi] = arrival[plan.loc[lo:hi]]
            start[lo:hi] = end[lo:hi]
        elif kind == ACTIVITY:
            ready = end[plan.pred[lo:hi]] + plan.wait[lo:hi]
            if has_calendar:
                begin = ready.copy()
                finish = ready + plan.dur[lo:hi]
                cal = plan.cal[lo:hi]
                for c in np.unique(cal[cal >= 0]).tolist():
                    at = np.flatnonzero(cal == c)
                    calendar = plan.calendars[c]
                    begin[at] = calendar.next_ns(ready[at])
                    finish[at] = calendar.add_ns(begin[at], plan.dur[lo:hi][at])
                start[lo:hi] = begin
                end[lo:hi] = finish
            else:
                start[lo:hi] = ready
                end[lo:hi] = ready + plan.dur[lo:hi]
        else:
            assert preds is not None
            done = end[preds[0]]
            for other in preds[1:]:
                done = np.maximum(done, end[other])
            start[lo:hi] = done
            end[lo:hi] = done
    return Timed(start, end, np.full(n, -1, dtype=np.int64))


def _event_loop(plan: Plan, arrival: Ints, limited: NDArray[np.bool_]) -> Timed:
    n = plan.n_nodes
    # Successor lists (CSR): activity nodes follow their predecessor, gates all of theirs.
    is_activity = plan.act >= 0
    sources = [plan.pred[is_activity]]
    targets = [np.flatnonzero(is_activity)]
    remaining = np.zeros(n, dtype=np.int64)
    roots: list[int] = []
    for kind, lo, hi, preds in plan.batches:
        if kind == ARRIVAL:
            roots.extend(range(lo, hi))
        elif preds is not None:
            ids = np.arange(lo, hi, dtype=np.int64)
            for column in preds:
                sources.append(column)
                targets.append(ids)
            remaining[lo:hi] = len(preds)
    source = np.concatenate(sources)
    order = np.argsort(source, kind="stable")
    succ = np.concatenate(targets)[order].tolist()
    succ_lo = np.searchsorted(source[order], np.arange(n + 1)).tolist()

    act = plan.act.tolist()
    case = plan.loc.tolist()
    wait = plan.wait.tolist()
    dur = plan.dur.tolist()
    cal = plan.cal.tolist()
    pool = np.where(plan.pool >= 0, np.where(limited[np.maximum(plan.pool, 0)], plan.pool, -1),
                    -1).tolist()  # fmt: skip
    left = remaining.tolist()
    calendars = plan.calendars
    free: list[list[tuple[int, int]]] = [
        [(_NEVER, u) for u in range(capacity)] for _, capacity in plan.pools
    ]
    start = [0] * n
    end = [0] * n
    unit = [-1] * n
    gate_ready = [_NEVER] * n
    requests: list[tuple[int, int, int]] = []
    arrivals = arrival.tolist()
    stack: list[tuple[int, int]] = [(node, arrivals[case[node]]) for node in reversed(roots)]
    push, pop = heapq.heappush, heapq.heappop
    while stack or requests:
        while stack:
            node, t = stack.pop()
            end[node] = t
            if act[node] < 0:
                start[node] = t
            for s in succ[succ_lo[node] : succ_lo[node + 1]]:
                if act[s] < 0:
                    if t > gate_ready[s]:
                        gate_ready[s] = t
                    left[s] -= 1
                    if left[s] == 0:
                        stack.append((s, gate_ready[s]))
                    continue
                ready = t + wait[s]
                if pool[s] >= 0:
                    push(requests, (ready, case[s], s))
                    continue
                c = cal[s]
                if c < 0:
                    start[s] = ready
                    stack.append((s, ready + dur[s]))
                else:
                    begin = calendars[c].next1(ready)
                    start[s] = begin
                    stack.append((s, calendars[c].add1(begin, dur[s])))
        if requests:
            ready, _, s = pop(requests)
            units = free[pool[s]]
            free_at, u = pop(units)
            begin = ready if ready > free_at else free_at
            c = cal[s]
            if c < 0:
                finish = begin + dur[s]
            else:
                begin = calendars[c].next1(begin)
                finish = calendars[c].add1(begin, dur[s])
            push(units, (finish, u))
            start[s] = begin
            unit[s] = u
            stack.append((s, finish))
    return Timed(
        np.asarray(start, dtype=np.int64),
        np.asarray(end, dtype=np.int64),
        np.asarray(unit, dtype=np.int64),
    )
