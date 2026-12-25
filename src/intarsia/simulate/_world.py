"""Running one or several processes in one simulated world (internal)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

from intarsia.core.errors import ModelError, OptionError
from intarsia.core.log import EventLog
from intarsia.core.time import TimestampLike, parse_timestamp
from intarsia.simulate._keys import case_keys, stream, uniform
from intarsia.simulate._plan import Plan
from intarsia.simulate._timing import merge, run

if TYPE_CHECKING:
    from intarsia.simulate._process import Process

__all__ = ["DEFAULT_START", "Incomplete", "arrival_times", "simulate"]

Ints = NDArray[np.int64]
Incomplete = Literal["error", "drop", "keep"]

DEFAULT_START = "2024-01-01"
_ARRIVAL = stream("arrival")


def arrival_times(
    process: Process,
    root: int,
    /,
    *,
    n_cases: int | None,
    start: TimestampLike | None,
    end: TimestampLike | None,
) -> Ints:
    """Arrival time (ns) of every case of a run, from the arrival process of ``process``."""
    if start is None:
        start = process.start if process.start is not None else DEFAULT_START
    start_ns = int(parse_timestamp(start).astype(np.int64))
    arrivals = process.arrivals
    if end is None:
        n = 1000 if n_cases is None else n_cases
        if arrivals is None:
            return np.full(n, start_ns, dtype=np.int64)
        keys = case_keys(root, np.arange(n, dtype=np.int64))
        return arrivals.times_ns(start_ns, uniform(keys, _ARRIVAL))
    end_ns = int(parse_timestamp(end).astype(np.int64))
    if end_ns <= start_ns:
        raise OptionError("end must be later than start")
    if arrivals is None:
        if n_cases is None:
            raise OptionError(
                "with end= the number of cases follows from the arrival process, but this "
                "process has no arrivals; pass n_cases or give the process arrivals=..."
            )
        return np.full(n_cases, start_ns, dtype=np.int64)
    guess = int(arrivals.mean_rate() * (end_ns - start_ns) / 1e9 * 1.2) + 64
    while True:
        size = guess if n_cases is None else min(guess, n_cases)
        keys = case_keys(root, np.arange(size, dtype=np.int64))
        times = arrivals.times_ns(start_ns, uniform(keys, _ARRIVAL))
        inside = int(np.searchsorted(times, end_ns, side="left"))
        if inside < size or size == n_cases:
            return times[:inside]
        if guess > 200_000_000:
            raise ModelError("the arrival process produces too many cases before end=")
        guess *= 2


def _scatter(parts: list[tuple[Ints, NDArray[Any] | None]], n: int) -> NDArray[Any]:
    """Put per-process attribute values back into global case order."""
    kinds = {v.dtype.kind for _, v in parts if v is not None}
    plain = all(v is not None for _, v in parts) and (len(kinds) == 1 or kinds <= set("iuf"))
    if plain and "O" not in kinds:
        values = np.concatenate([v for _, v in parts if v is not None])
        out = np.empty(n, dtype=values.dtype)
        out[np.concatenate([c for c, _ in parts])] = values
        return out
    mixed = np.full(n, None, dtype=object)
    for cases, part in parts:
        if part is not None:
            mixed[cases] = np.fromiter(part.tolist(), dtype=object, count=part.shape[0])
    return mixed


def _resource_column(plan: Plan, unit: Ints, chosen: Ints) -> NDArray[Any]:
    names: list[str] = []
    first: list[int] = []
    for name, capacity in plan.pools:
        first.append(len(names))
        if capacity <= 1:
            names.append(name)
        else:
            names.extend(f"{name}-{u + 1}" for u in range(capacity))
    pool = plan.pool[chosen]
    index = np.asarray([*first, 0], dtype=np.int64)[pool] + np.maximum(unit[chosen], 0)
    column = np.asarray([*names, ""])[index] if names else np.full(chosen.shape[0], "")
    if bool((pool < 0).any()):
        mixed = np.fromiter(column.tolist(), dtype=object, count=column.shape[0])
        mixed[pool < 0] = None
        return mixed
    return column


def simulate(
    processes: Sequence[Process],
    which: Ints,
    /,
    *,
    root: int,
    arrival: Ints | None,
    max_length: int,
    on_incomplete: Incomplete,
    extra: Mapping[str, NDArray[Any]] | None = None,
) -> EventLog:
    """Simulate ``len(which)`` cases; case ``i`` follows ``processes[which[i]]``.

    ``arrival`` holds the arrival times, or is ``None`` for an order-only log. ``extra``
    adds case attributes (the arm of an experiment, the regime of a drift).
    """
    if on_incomplete not in ("error", "drop", "keep"):
        raise OptionError(f"on_incomplete must be 'error', 'drop' or 'keep': {on_incomplete!r}")
    if max_length < 1:
        raise OptionError("max_length must be at least 1")
    n = which.shape[0]
    timed = arrival is not None
    plans: list[Plan] = []
    attributes: dict[str, list[tuple[Ints, NDArray[Any] | None]]] = {}
    drawn: list[tuple[Ints, dict[str, NDArray[Any]]]] = []
    dropped = np.zeros(n, dtype=bool)
    for k, process in enumerate(processes):
        cases = np.flatnonzero(which == k).astype(np.int64)
        keys = case_keys(root, cases)
        values = process._draw_attributes(keys)
        drawn.append((cases, values))
        for plan in process._plans(cases, keys, values, timed=timed, max_length=max_length):
            counts = np.bincount(plan.loc[plan.act >= 0], minlength=plan.cases.shape[0])
            bad = plan.incomplete | (counts > max_length)
            if bad.any():
                if on_incomplete == "error":
                    example = int(plan.cases[int(np.argmax(bad))])
                    raise ModelError(
                        f"{int(bad.sum())} of {plan.cases.shape[0]} simulated cases did not "
                        f"finish within max_length={max_length} events or got stuck (for "
                        f"example case {example}). Check loop probabilities and that the "
                        "model can always reach its end; or raise max_length, or pass "
                        "on_incomplete='drop' or 'keep' (truncate)."
                    )
                if on_incomplete == "drop":
                    dropped[plan.cases[bad]] = True
                    gone = bad[plan.loc]
                    plan.dur[gone] = 0
                    plan.wait[gone] = 0
                    plan.pool[gone] = -1
                    plan.cal[gone] = -1
            plans.append(plan)
    names = list(dict.fromkeys(name for _, values in drawn for name in values))
    for name in names:
        attributes[name] = [(cases, values.get(name)) for cases, values in drawn]

    world = merge(plans)
    times = run(world, arrival if arrival is not None else np.zeros(n, dtype=np.int64))
    chosen = np.flatnonzero((world.act >= 0) & ~dropped[world.loc])
    chosen = chosen[np.lexsort((chosen, times.end[chosen], world.loc[chosen]))]
    case = world.loc[chosen]
    if on_incomplete == "keep" and chosen.size:
        first = np.flatnonzero(np.concatenate(([True], case[1:] != case[:-1])))
        position = (
            np.arange(case.shape[0])
            - first[np.cumsum(np.concatenate(([True], case[1:] != case[:-1]))) - 1]
        )
        chosen, case = chosen[position < max_length], case[position < max_length]

    columns: dict[str, Any] = {
        "case_id": case,
        "activity": np.asarray(world.labels or ("",))[world.act[chosen]],
    }
    roles: dict[str, str | None] = {"timestamp": None, "start_timestamp": None, "resource": None}
    if timed:
        columns["timestamp"] = times.end[chosen].view("datetime64[ns]")
        roles["timestamp"] = "timestamp"
        if any(p._has_service for p in processes):
            columns["start_timestamp"] = times.start[chosen].view("datetime64[ns]")
            roles["start_timestamp"] = "start_timestamp"
    if any(p._performed_by for p in processes):
        columns["resource"] = _resource_column(world, times.unit, chosen)
        roles["resource"] = "resource"
    log = EventLog.from_columns(
        columns,
        case="case_id",
        activity="activity",
        timestamp=roles["timestamp"],
        start_timestamp=roles["start_timestamp"],
        resource=roles["resource"],
    )
    present = log.case_ids
    for name, parts in attributes.items():
        log = log.with_case_attr(name, _scatter(parts, n)[present])
    for name, column in (extra or {}).items():
        log = log.with_case_attr(name, np.asarray(column)[present])
    return log
