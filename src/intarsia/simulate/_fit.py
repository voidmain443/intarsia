"""``fit``: learn a simulator from an event log."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from intarsia.core.errors import EmptyLogError, ModelError, OptionError
from intarsia.core.log import EventLog
from intarsia.core.piece import piece
from intarsia.models.bpmn import BPMN
from intarsia.models.dfg import DFG
from intarsia.models.heuristics import HeuristicsNet
from intarsia.models.petri import PetriNet
from intarsia.models.tree import Operator, ProcessTree
from intarsia.simulate import _flow
from intarsia.simulate._arrivals import Arrivals, Interarrival, Poisson
from intarsia.simulate._calendar import Calendar
from intarsia.simulate._dist import (
    Categorical,
    Constant,
    Distribution,
    Empirical,
    Exponential,
    Gamma,
    LogNormal,
    Normal,
)
from intarsia.simulate._flow import Node, Probabilities
from intarsia.simulate._markov import Markov
from intarsia.simulate._process import Process

__all__ = ["fit"]

Times = Literal["empirical", "lognormal", "gamma", "exponential", "normal"]
Floats = NDArray[np.float64]
_DAY_NS = 86_400 * 10**9


# ---------------------------------------------------------------------- distributions


def _thin(values: Floats, max_values: int) -> Floats:
    """At most ``max_values`` evenly spaced order statistics of ``values``, sorted."""
    ordered = np.sort(values)
    if ordered.shape[0] <= max_values:
        return ordered
    # Midpoints of max_values equal slices, so that the extremes are not over-weighted.
    picks = ((np.arange(max_values) + 0.5) * ordered.shape[0] / max_values).astype(np.int64)
    thinned: Floats = ordered[picks]
    return thinned


def _distribution(values: Floats, kind: str, max_values: int) -> Distribution | None:
    """Fit one distribution to observed seconds; ``None`` if they are all zero."""
    if values.size == 0 or float(np.max(values)) <= 0:
        return None
    mean, std = float(values.mean()), float(values.std())
    if kind == "empirical":
        return Empirical(_thin(values, max_values))
    if std == 0 or mean <= 0:
        return Constant(mean)
    if kind == "exponential":
        return Exponential(mean)
    if kind == "normal":
        return Normal(mean, std)
    if kind == "gamma":
        return Gamma((mean / std) ** 2, std * std / mean)
    sigma = float(np.sqrt(np.log1p((std / mean) ** 2)))
    return LogNormal(float(np.log(mean)) - 0.5 * sigma * sigma, sigma)


def _grouped(keys: NDArray[np.int64], values: Floats) -> list[tuple[int, Floats]]:
    """Split ``values`` by integer key."""
    if keys.size == 0:
        return []
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    cuts = np.flatnonzero(np.diff(sorted_keys)) + 1
    starts = np.concatenate(([0], cuts))
    parts = np.split(values[order], cuts)
    return [(int(sorted_keys[s]), part) for s, part in zip(starts.tolist(), parts, strict=True)]


# ---------------------------------------------------------------------- tree probabilities


def _tree_probabilities(root: Node, log: EventLog) -> Probabilities:
    """Estimate branch and loop probabilities from activity frequencies.

    The number of executions of every node follows from the event counts: a sequence or
    parallel block runs as often as its children, a choice as often as its branches
    together, and a loop body once per entry plus once per redo. Silent leaves, whose
    executions leave no trace, get what the surrounding counts leave over.
    """
    counts = dict(zip(log.activities, np.bincount(log.activity_codes).tolist(), strict=False))
    seen: dict[str, int] = {}
    for node in _flow.walk(root):
        if node.label is not None:
            seen[node.label] = seen.get(node.label, 0) + 1
    below: dict[str, float | None] = {}  # executions as far as the events tell
    order = list(_flow.walk(root))
    for node in reversed(order):  # children come after their parent in pre-order
        kids = [below[c.uid] for c in node.children]
        known = [k for k in kids if k is not None]
        if node.op is None:
            unique = node.label is not None and seen[node.label] == 1
            below[node.uid] = float(counts.get(node.label, 0)) if unique else None  # type: ignore[arg-type]
        elif node.op in (Operator.SEQUENCE, Operator.PARALLEL):
            below[node.uid] = math.fsum(known) / len(known) if known else None
        elif node.op is Operator.XOR:
            below[node.uid] = math.fsum(known) if len(known) == len(kids) else None
        else:
            full = len(known) == len(kids)
            below[node.uid] = max(known[0] - math.fsum(known[1:]), 0.0) if full else None
    out: Probabilities = {}
    runs: dict[str, float] = {root.uid: float(log.n_cases)}
    for node in order:
        n = runs[node.uid]
        kids = [below[c.uid] for c in node.children]
        if node.op in (Operator.SEQUENCE, Operator.PARALLEL):
            for child in node.children:
                runs[child.uid] = n
        elif node.op is Operator.XOR:
            known = [k for k in kids if k is not None]
            missing = len(kids) - len(known)
            rest = max(n - math.fsum(known), 0.0) / missing if missing else 0.0
            estimate = [rest if k is None else k for k in kids]
            total = math.fsum(estimate)
            shares = [e / total for e in estimate] if total > 0 else [1.0 / len(kids)] * len(kids)
            out[node.uid] = tuple(shares)
            for child, share in zip(node.children, shares, strict=True):
                runs[child.uid] = n * share
        elif node.op is Operator.LOOP:
            body, redo = kids[0], kids[1:]
            known = [k for k in redo if k is not None]
            if len(known) < len(redo):
                if body is None:  # nothing observable: keep the default
                    for child in node.children:
                        runs[child.uid] = n
                    continue
                rest = max(body - n - math.fsum(known), 0.0) / (len(redo) - len(known))
                redo = [rest if k is None else k for k in redo]
            again = float(math.fsum(redo))  # type: ignore[arg-type]
            bodies = max(n + again, 1e-12) if body is None else max(body, again + 1e-12)
            shares = [float(r) / bodies for r in redo]  # type: ignore[arg-type]
            if math.fsum(shares) > 0.99:
                shares = [s * 0.99 / math.fsum(shares) for s in shares]
            out[node.uid] = (None, tuple(shares))
            runs[node.children[0].uid] = bodies
            for child, r in zip(node.children[1:], redo, strict=True):
                runs[child.uid] = float(r)  # type: ignore[arg-type]
    return out


# ---------------------------------------------------------------------- arrivals, attributes


def _fit_arrivals(begin: NDArray[np.int64], kind: str, max_values: int) -> Arrivals | None:
    """Arrival process from the sorted moments (ns) at which cases began."""
    n = begin.shape[0]
    span = float(begin[-1] - begin[0]) / 1e9 if n > 1 else 0.0
    if n < 2 or span <= 0:
        return None
    rate = (n - 1) / span
    if kind == "empirical":
        return Interarrival(Empirical(_thin(np.diff(begin) / 1e9, max_values)))
    by_hour = by_day = kind == "seasonal"
    if kind == "auto":
        by_hour = n >= 500 and span >= 3 * 86_400
        by_day = n >= 500 and span >= 21 * 86_400
    if not (by_hour or by_day):
        return Poisson(rate)
    hour_ns = 3600 * 10**9
    hours = np.arange(begin[0] // hour_ns, begin[-1] // hour_ns + 1)  # every hour in the window

    def hour_of_day(h: NDArray[np.int64]) -> NDArray[np.int64]:
        return h % 24

    def weekday(h: NDArray[np.int64]) -> NDArray[np.int64]:
        return (h // 24 + 3) % 7  # 1970-01-01 was a Thursday

    seen = begin // hour_ns
    with np.errstate(divide="ignore", invalid="ignore"):
        hourly = np.bincount(hour_of_day(seen), minlength=24) / np.bincount(
            hour_of_day(hours), minlength=24
        )
        daily = np.bincount(weekday(seen), minlength=7) / np.bincount(weekday(hours), minlength=7)
    hourly, daily = np.nan_to_num(hourly), np.nan_to_num(daily)
    if hourly.sum() <= 0 or daily.sum() <= 0:
        return Poisson(rate)
    return Poisson(
        rate,
        tuple((hourly / hourly.mean()).tolist()) if by_hour else None,
        tuple((daily / daily.mean()).tolist()) if by_day else None,
    )


def _fit_attribute(values: NDArray[Any], max_values: int) -> Any:
    kind = values.dtype.kind
    if kind == "f":
        if bool(np.isnan(values).any()):
            return None
        return Empirical(_thin(values.astype(np.float64), max_values))
    if kind in "iu" and np.unique(values).shape[0] > 50:
        return Empirical(_thin(values.astype(np.float64), max_values))
    if kind not in "iubU":
        return None
    uniques, counts = np.unique(values, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    total = float(counts.sum())
    return Categorical(tuple(uniques[order].tolist()), tuple((counts[order] / total).tolist()))


def _fit_pools(
    log: EventLog, begin: NDArray[np.int64], end: NDArray[np.int64]
) -> tuple[dict[str, int], dict[str, str]]:
    """Pools as connected groups of resources and the activities they perform.

    A group gets a capacity (the number of its resources) only if its resources work on
    one thing at a time. A name that is busy with several things at once is a role or a
    department, not a person: it becomes a label without a limit.
    """
    raw = log.resources
    resources = np.asarray([None if r is None else str(r) for r in raw.tolist()], dtype=object)
    parent: dict[Any, Any] = {}

    def find(x: Any) -> Any:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pairs = {
        (a, r)
        for a, r in zip(log.labels.tolist(), resources.tolist(), strict=True)
        if r is not None
    }
    for activity, resource in sorted(pairs):
        parent[find(("a", activity))] = find(("r", resource))
    groups: dict[Any, tuple[list[str], list[str]]] = {}
    for kind, name in sorted(parent):
        members = groups.setdefault(find((kind, name)), ([], []))
        members[0 if kind == "a" else 1].append(name)
    pools: dict[str, int] = {}
    performed_by: dict[str, str] = {}
    for activities, people in groups.values():
        name = people[0] if len(people) == 1 else f"{people[0]} +{len(people) - 1}"
        mine = np.flatnonzero(np.isin(resources, people) & (end > begin))
        order = mine[np.lexsort((end[mine], begin[mine], _codes(resources[mine])))]
        same = resources[order][1:] == resources[order][:-1]
        overlaps = int((same & (begin[order][1:] < end[order][:-1])).sum())
        if overlaps <= 0.01 * mine.size:  # one thing at a time: real, limited capacity
            pools[name] = len(people)
        for activity in activities:
            performed_by[activity] = name
    return pools, performed_by


def _codes(values: NDArray[Any]) -> NDArray[np.int64]:
    return np.unique(values.astype(str), return_inverse=True)[1].astype(np.int64)


_WEEK_NS = 7 * _DAY_NS
_MONDAY_NS = 4 * _DAY_NS  # 1970-01-05 was a Monday


def _fit_calendar(moments: NDArray[np.int64]) -> Calendar | None:
    """Working time of the week, from the moments at which work was started or finished.

    Work is only ever started and finished in working time, so the hours of the week in
    which that (almost) never happened are off. ``None`` if work goes on around the clock,
    or if there is too little to tell.
    """
    if moments.size < 200 or int(np.max(moments)) - int(np.min(moments)) < 2 * _WEEK_NS:
        return None
    slot_ns = 1800 * 10**9 if moments.size >= 20_000 else 3600 * 10**9
    n_slots = _WEEK_NS // slot_ns
    counts = np.bincount(((moments - _MONDAY_NS) % _WEEK_NS) // slot_ns, minlength=n_slots)
    working = counts > 0
    seen = counts[working]
    # Under a calendar the hours are either in use or empty. Many hours with only a
    # stray event or two mean work that thins out gradually: no calendar to speak of.
    stray = (seen < 0.05 * float(np.median(seen))).mean()
    if working.mean() > 0.9 or stray > 0.05:
        return None
    # An hour that is in use on most working days but shows nothing on one of them was
    # merely quiet there (a real break is a break every day).
    by_day = working.reshape(7, -1)
    active = by_day.any(axis=1)
    usual = by_day[active].mean(axis=0) >= 0.5
    inner = np.roll(by_day, 1, axis=1) & np.roll(by_day, -1, axis=1)
    by_day |= active[:, None] & usual[None, :] & inner
    working = by_day.reshape(-1)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], working.astype(np.int8), [0]))))
    seconds = slot_ns // 10**9
    return Calendar(
        tuple(
            (int(a) * seconds, int(b) * seconds)
            for a, b in zip(edges[::2], edges[1::2], strict=True)
        )
    )


# ---------------------------------------------------------------------- control flow


def _control_flow(log: EventLog, flow: Any, order: int, noise: float) -> tuple[Process, bool]:
    """The untimed process for a ``flow`` argument, and whether it is a chain."""
    if isinstance(flow, str):
        if flow == "markov":
            return Process(Markov.from_log(log, order=order)), True
        if flow != "tree":
            raise OptionError(f"flow must be 'markov', 'tree', 'auto' or a model, got {flow!r}")
        from intarsia.discover import inductive

        flow = inductive(log, noise=noise)
    elif not isinstance(flow, ProcessTree | Markov | DFG | PetriNet | HeuristicsNet | BPMN):
        raise ModelError(
            f"flow must be 'markov', 'tree', 'auto' or a model, got {type(flow).__name__}"
        )
    process = Process(flow)
    root = process._flow
    if isinstance(root, Node):
        process._probs = _tree_probabilities(root, log)
    return process, isinstance(flow, Markov | DFG)


def _mismatch(log: EventLog, process: Process) -> float:
    """How far the control flow of a fitted twin is from the log (for ``flow="auto"``)."""
    from intarsia.simulate._evaluate import evaluate

    n = min(max(log.n_cases, 2000), 20_000)
    played = process.generate(n, seed=0, on_incomplete="drop")
    if played.n_cases == 0:
        return float("inf")
    return float(evaluate(log, played)["distance"][:4].sum())  # the control-flow rows


# ---------------------------------------------------------------------- fit


@piece
def fit(
    log: EventLog,
    /,
    *,
    flow: Any = "markov",
    order: int = 1,
    noise: float = 0.0,
    times: Times = "empirical",
    waits: Literal["auto", "transition", "activity"] = "auto",
    arrivals: Literal["auto", "poisson", "seasonal", "empirical"] = "auto",
    attributes: bool = True,
    resources: bool = False,
    max_values: int = 1000,
) -> Process:
    """Learn a simulation twin from an event log and return it as a :class:`Process`.

    The result generates logs that resemble the input, and its modifiers answer what-if
    questions about the process behind it. Check the resemblance with
    :func:`~intarsia.simulate.evaluate` before trusting a what-if.

    Parameters
    ----------
    log
        The log to learn from. Without timestamps only the control flow is learned.
    flow
        The control flow:

        * ``"markov"`` (default): a Markov chain of order ``order`` estimated from the
          log. It reproduces the directly-follows behaviour (for order 1) exactly, but
          knows no concurrency and may combine steps in ways the log never showed.
        * ``"tree"``: a process tree discovered with the inductive miner
          (``noise`` is its filter), with branch and loop probabilities estimated from
          the activity frequencies.
        * ``"auto"``: whichever of a first-order chain, a second-order chain and the
          discovered tree comes closest to the log when played out (the sum of the
          control-flow rows of :func:`~intarsia.simulate.evaluate`). Chains do badly on
          concurrency, trees on unstructured rework; this picks per log.
        * a :class:`~intarsia.ProcessTree`: your tree, with probabilities estimated the same
          way; or a :class:`~intarsia.simulate.Markov` chain, :class:`~intarsia.DFG`,
          :class:`~intarsia.PetriNet`, :class:`~intarsia.HeuristicsNet` or :class:`~intarsia.BPMN`
          model, taken as it is.
    order
        Order of the Markov chain.
    noise
        Noise threshold of the inductive miner for ``flow="tree"``.
    times
        How service times and waits are modeled: ``"empirical"`` resamples the observed
        values; ``"lognormal"``, ``"gamma"``, ``"exponential"`` and ``"normal"`` fit that
        family by matching mean and standard deviation.
    waits
        Granularity of the waits: per ``"transition"`` (a, b) or per ``"activity"``.
        ``"auto"`` uses transitions for chains and activities for trees and nets.
    arrivals
        ``"poisson"`` (the observed average rate), ``"seasonal"`` (with the observed
        pattern over the hours of the day and the days of the week), ``"empirical"``
        (resampled gaps between case starts) or ``"auto"``: with at least 500 cases, the
        hourly pattern is learned from three days on and the weekday pattern from three
        weeks on; otherwise plain Poisson.
    attributes
        Learn the distribution of every case attribute (independently of each other and
        of the flow): categorical for labels, booleans and integers with few values,
        resampling for other numbers.
    resources
        Learn who does the work, and when, from the resource column. Resources that
        share activities form a pool whose capacity is their number, and the activities
        queue for it (a name that does several things at once is a role, not a person:
        it stays a label without a limit). If an activity is only ever started and
        finished in certain hours of the week, those become its calendar. Service times are then
        measured in working time, and waits are learned only from the cases that did
        not have to queue or wait for the opening hour, because the simulated queues
        and calendars produce that part of the waiting again.
    max_values
        Largest number of observations an empirical distribution keeps (evenly spaced
        order statistics).

    Returns
    -------
    Process
        Its generated logs start where ``log`` started, unless ``generate(start=...)``
        says otherwise.

    Notes
    -----
    Waits are measured from the previous event of the case. For activities that run
    concurrently this is not the moment they became possible, so a tree with parallel
    blocks reproduces the order and the durations of concurrent work only roughly.

    With a start-timestamp role, service times are start to completion and waits run
    from the previous completion of the case to the start. Without it, the log does not
    say when work began: activities then take no time and the whole gap is a wait.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> real = ia.datasets.request_handling()
    >>> twin = sim.fit(real)
    >>> twin
    <Process: Markov(...) ...>
    >>> twin.generate(1000, start=real.time_range[0], seed=1)
    EventLog(1,000 cases · 6,980 events · 8 activities · 2024-03-04 → 2026-07-01)
    """
    if log.n_cases == 0:
        raise EmptyLogError("cannot fit a process to an empty log")
    if max_values < 2:
        raise OptionError("max_values must be at least 2")
    for value, allowed, name in (
        (times, ("empirical", "lognormal", "gamma", "exponential", "normal"), "times"),
        (waits, ("auto", "transition", "activity"), "waits"),
        (arrivals, ("auto", "poisson", "seasonal", "empirical"), "arrivals"),
    ):
        if value not in allowed:
            raise OptionError(f"{name} must be one of {allowed}, got {value!r}")

    def build(kind: Any, k: int) -> Process:
        process, chain_like = _control_flow(log, kind, k, noise)
        return _timed(
            log, process, chain_like, times, waits, arrivals, attributes, resources, max_values
        )

    if isinstance(flow, str) and flow == "auto":
        twins = [build("markov", 1), build("markov", 2), build("tree", 1)]
        return min(twins, key=lambda twin: _mismatch(log, twin))
    return build(flow, order)


def _timed(
    log: EventLog,
    process: Process,
    chain_like: bool,
    times: str,
    waits: str,
    arrivals: str,
    attributes: bool,
    resources: bool,
    max_values: int,
) -> Process:
    """Learn everything but the control flow, and put the process together."""
    model, probabilities = process.flow, process._probs
    known = set(process.activities)

    durations: dict[str, Any] = {}
    delays: dict[Any, Any] = {}
    arrival_process: Arrivals | None = None
    pools: dict[str, int] = {}
    performed_by: dict[str, str] = {}
    calendars: dict[str, Calendar] = {}
    started: np.datetime64 | None = None
    if log.has_timestamps:
        ts = log.timestamps.view(np.int64)
        begin = ts
        if log.has_start_timestamps:
            raw = log.start_timestamps
            begin = np.where(np.isnat(raw), ts, np.minimum(raw.view(np.int64), ts))
        codes = log.activity_codes.astype(np.int64)
        acts = log.activities
        n = len(acts)
        work = (ts - begin) / 1e9  # service time of every event
        observed = np.ones(log.n_events, dtype=bool)  # is the wait before it fully seen?
        if resources and log.has_resources:
            pools, performed_by = _fit_pools(log, begin, ts)
            performed_by = {a: p for a, p in performed_by.items() if a in known}
            pools = {p: c for p, c in pools.items() if p in performed_by.values()}
            pool_of = np.array([performed_by.get(a, "") for a in acts], dtype=object)[codes]
            for activity in sorted(performed_by):
                # 1. When is this activity worked on? Times are then counted in working
                #    time, because the simulation pauses work outside the calendar itself.
                mine = np.flatnonzero(codes == acts.index(activity))
                if not (work[mine] > 0).any():
                    continue  # takes no time: nothing a calendar could pause
                found_calendar = _fit_calendar(np.concatenate((begin[mine], ts[mine] - 1)))
                if found_calendar is None:
                    continue
                calendars[activity] = found_calendar
                b, e = begin[mine].view("datetime64[ns]"), ts[mine].view("datetime64[ns]")
                work[mine] = found_calendar.working_time(found_calendar.next_working(b), e)
                # work that begins the moment the calendar opens had been waiting for
                # that, not for the wait we are trying to learn
                observed[mine] &= found_calendar.is_working(b - np.timedelta64(1, "ns"))
            for pool in sorted(pools):
                # 2. Was a unit free when the work began? If not, the case queued, and
                #    the queue of the simulation will make it wait again.
                mine = np.flatnonzero(pool_of == pool)
                begins, ends = np.sort(begin[mine]), np.sort(ts[mine])
                in_use = np.searchsorted(begins, begin[mine], side="left") - np.searchsorted(
                    ends, begin[mine], side="left"
                )
                observed[mine] &= in_use < pools[pool]
        if log.has_start_timestamps:
            for code, seconds in _grouped(codes, work):
                found = _distribution(seconds, times, max_values)
                if found is not None and acts[code] in known:
                    durations[acts[code]] = found
        inside = np.flatnonzero(log.positions > 0)
        gaps = np.maximum(begin[inside] - ts[inside - 1], 0) / 1e9
        per_transition = waits == "transition" or (waits == "auto" and chain_like)
        keys = codes[inside] + (codes[inside - 1] * n if per_transition else 0)
        seen = observed[inside]
        for key, seconds in _grouped(keys[seen], gaps[seen]):
            found = _distribution(seconds, times, max_values)
            if found is None or acts[key % n] not in known:
                continue
            if per_transition and acts[key // n] in known:
                delays[acts[key // n], acts[key % n]] = found
            elif not per_transition:
                delays[acts[key]] = found
        first = np.sort(np.minimum.reduceat(begin, log.offsets[:-1]))
        arrival_process = _fit_arrivals(first, arrivals, max_values)
        started = first[:1].view("datetime64[ns]")[0]

    learned: dict[str, Any] = {}
    if attributes:
        for name in log.case_columns:
            found = _fit_attribute(log.case_attr(name), max_values)
            if found is not None:
                learned[name] = found

    result = Process(
        model,
        durations=durations,
        waits=delays,
        arrivals=arrival_process,
        attributes=learned,
        resources=pools,
        performed_by=performed_by,
        calendar=calendars or None,
        start=started,
    )
    result._probs = probabilities
    return result
