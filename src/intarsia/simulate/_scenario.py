"""What-if scenarios, virtual A/B tests and concept drift."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core.errors import OptionError, PieceError
from intarsia.core.log import EventLog
from intarsia.core.rng import Seed, as_rng
from intarsia.core.time import DurationLike, TimestampLike, parse_duration, parse_timestamp
from intarsia.simulate._dist import _normalized
from intarsia.simulate._keys import case_keys, root_key, stream, uniform
from intarsia.simulate._process import Process
from intarsia.simulate._world import Incomplete, arrival_times, simulate

__all__ = ["ab_test", "drift", "scenarios"]

Effects = Mapping[str, Any] | Callable[[Process], Process]
_ARM = stream("arm")
_REGIME = stream("regime")


def _apply(process: Process, effects: Any, what: str) -> Process:
    if isinstance(effects, Process):
        return effects
    if isinstance(effects, Mapping):
        return process.modified(**effects)
    if callable(effects):
        result = effects(process)
        if not isinstance(result, Process):
            raise PieceError(f"{what}: the function must return a Process, got {result!r}")
        return result
    raise PieceError(
        f"{what} must be a Process, a mapping of modifications as Process.modified takes "
        "them, such as {'scale_durations': {'review': 0.8}}, or a function Process -> "
        f"Process, got {type(effects).__name__} {effects!r}"
    )


def _arrivals(
    processes: Sequence[Process],
    root: int,
    n_cases: int | None,
    start: TimestampLike | None,
    end: TimestampLike | None,
) -> tuple[NDArray[np.int64] | None, int]:
    if any(p.is_timed for p in processes) or start is not None or end is not None:
        arrival = arrival_times(processes[0], root, n_cases=n_cases, start=start, end=end)
        return arrival, int(arrival.shape[0])
    return None, 1000 if n_cases is None else n_cases


def ab_test(
    control: Process | Mapping[str, Process],
    treatment: Process | None = None,
    /,
    *,
    n_cases: int | None = None,
    split: float | Sequence[float] | None = None,
    seed: Seed = None,
    effects: Effects | None = None,
    arm: str = "arm",
    names: tuple[str, str] = ("control", "treatment"),
    start: TimestampLike | None = None,
    end: TimestampLike | None = None,
    max_length: int = 1000,
    on_incomplete: Incomplete = "error",
) -> EventLog:
    """Simulate an A/B test and return its event log, each case assigned to an arm at random.

    This *makes* the data of an experiment. To *analyse* one (this log, or a real one)
    use :func:`intarsia.experiment.ab_test`.

    Give two processes, or one process and the ``effects`` of the treatment, or a mapping
    ``{arm name: process}`` for more than two arms (the first is the control).

    All arms live in one world: the cases arrive in one stream (the arrival process of
    the control), and pools that have the same name and capacity in several arms are
    shared, as in a real experiment where the same staff serves both variants. Each case
    uses the same random numbers whichever arm it is in, so the difference between the
    arms is the effect of the treatment plus the unavoidable noise of who got assigned
    where, exactly as in a real A/B test.

    Parameters
    ----------
    control, treatment
        The processes of the two arms.
    n_cases
        Total number of cases (default 1000), or omitted when ``end`` is given.
    split
        Share of cases in the treatment arm (default 0.5), or one share per arm.
    seed
        Seed of the whole experiment, assignment included.
    effects
        Instead of ``treatment``: what the treatment changes, as keyword arguments of
        :meth:`Process.modified <intarsia.simulate.Process.modified>` in a mapping, or a
        function ``Process -> Process``.
    arm
        Name of the case attribute that records the arm.
    names
        Names of the two arms.
    start, end, max_length, on_incomplete
        As in :meth:`Process.generate <intarsia.simulate.Process.generate>`.

    Returns
    -------
    EventLog
        Like a generated log, with the case attribute ``arm``. It is ready for
        ``ia.experiment.ab_test(log, by="arm", ...)``; ``log.split_by("arm")`` gives the
        two logs.

    See Also
    --------
    intarsia.experiment.ab_test : Analyse an experiment: effects, intervals, p-values.
    scenarios : The same cases under every variant, instead of a random split.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> shop = sim.Process(
    ...     ia.seq("visit", ia.xor("buy", ia.tau())),
    ...     probabilities={"buy": 0.10},
    ...     waits={"buy": sim.exponential("5min")},
    ... )
    >>> log = sim.ab_test(shop, effects={"probabilities": {"buy": 0.13}}, n_cases=20_000, seed=3)
    >>> for name, part in log.split_by("arm").items():
    ...     print(name, part.n_cases, round(float((part.case_lengths == 2).mean()), 3))
    control 9977 0.101
    treatment 10023 0.129
    """
    if isinstance(control, Mapping):
        if treatment is not None or effects is not None:
            raise OptionError("with a mapping of arms, give neither treatment nor effects")
        arms = dict(control)
        if len(arms) < 2:
            raise OptionError("an experiment needs at least two arms")
    else:
        if (treatment is None) == (effects is None):
            raise OptionError("give either a treatment process or effects=")
        other = treatment if treatment is not None else _apply(control, effects, "effects")
        arms = {names[0]: control, names[1]: other}
    for name, process in arms.items():
        if not isinstance(process, Process):
            raise PieceError(f"arm {name!r} is a {type(process).__name__}, not a Process")
    if split is None:
        shares = (1.0 / len(arms),) * len(arms)
    elif isinstance(split, int | float):
        if len(arms) != 2 or not 0.0 < split < 1.0:
            raise OptionError("split is the treatment share in (0, 1); for more arms give a list")
        shares = (1.0 - float(split), float(split))
    else:
        shares = _normalized([float(s) for s in split], "split")
        if len(shares) != len(arms):
            raise OptionError(f"split has {len(shares)} shares for {len(arms)} arms")
    processes = list(arms.values())
    root = root_key(seed)
    arrival, n = _arrivals(processes, root, n_cases, start, end)
    u = uniform(case_keys(root, np.arange(n, dtype=np.int64)), _ARM)
    which = np.minimum(np.searchsorted(np.cumsum(shares), u, side="right"), len(arms) - 1)
    return simulate(
        processes,
        which.astype(np.int64),
        root=root,
        arrival=arrival,
        max_length=max_length,
        on_incomplete=on_incomplete,
        extra={arm: np.asarray(list(arms))[which]},
    )


def scenarios(
    base: Process,
    variants: Mapping[str, Effects | Process],
    /,
    *,
    n_cases: int | None = None,
    seed: Seed = None,
    baseline: str | None = "baseline",
    start: TimestampLike | None = None,
    end: TimestampLike | None = None,
    max_length: int = 1000,
    on_incomplete: Incomplete = "error",
) -> dict[str, EventLog]:
    """Simulate every what-if variant of a process on the same cases; return ``{name: log}``.

    Every scenario is a world of its own with the same cases: same seed, same arrivals,
    same case attributes, same random numbers for everything the variant did not change.
    Comparing two of the logs therefore shows the effect of the change with far less
    noise than two independent simulations would (and none at all where nothing changed).

    Because the logs hold the same cases, analyse them as pairs:
    ``ia.experiment.ab_test(logs, paired=True, metrics=...)`` compares each case with
    itself. (For a randomized split into arms use :func:`ab_test` of this module
    instead, and analyse it without ``paired``.)

    Parameters
    ----------
    base
        The process as it is.
    variants
        ``{name: variant}``; a variant is a :class:`~intarsia.simulate.Process`, a mapping of
        modifications (keywords of :meth:`Process.modified
        <intarsia.simulate.Process.modified>`) or a function ``Process -> Process``.
    baseline
        Name under which the unchanged process is included; ``None`` leaves it out.
    n_cases, seed, start, end, max_length, on_incomplete
        As in :meth:`Process.generate <intarsia.simulate.Process.generate>`.

    Returns
    -------
    dict
        ``{name: EventLog}``, the baseline first.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> desk = sim.Process(
    ...     ia.seq("register", "review"),
    ...     durations={"review": sim.exponential("25min")},
    ...     arrivals="2/h",
    ...     resources={"clerk": 1},
    ...     performed_by={"review": "clerk"},
    ... )
    >>> logs = sim.scenarios(
    ...     desk,
    ...     {
    ...         "two clerks": {"resources": {"clerk": 2}},
    ...         "faster": {"scale_durations": {"review": 0.8}},
    ...     },
    ...     n_cases=2000,
    ...     seed=1,
    ... )
    >>> {name: ia.humanize_duration(log.case_durations().mean()) for name, log in logs.items()}
    {'baseline': '2h 14m', 'two clerks': '30m 42s', 'faster': '59m 27s'}
    """
    if baseline is not None and baseline in variants:
        raise OptionError(f"a variant is called {baseline!r}, like the baseline; rename one")
    # One seed for all scenarios, also when seed is None or a generator.
    fixed = seed if isinstance(seed, int) else int(as_rng(seed).integers(0, 2**63 - 1))
    plan: dict[str, Process] = {} if baseline is None else {baseline: base}
    for name, variant in variants.items():
        plan[name] = _apply(base, variant, f"variant {name!r}")
    return {
        name: process.generate(
            n_cases,
            seed=fixed,
            start=start,
            end=end,
            max_length=max_length,
            on_incomplete=on_incomplete,
        )
        for name, process in plan.items()
    }


def drift(
    before: Process,
    after: Process | Effects,
    /,
    *,
    n_cases: int | None = None,
    at: float | TimestampLike = 0.5,
    window: float | DurationLike | None = None,
    seed: Seed = None,
    label: str | None = "regime",
    start: TimestampLike | None = None,
    end: TimestampLike | None = None,
    max_length: int = 1000,
    on_incomplete: Incomplete = "error",
) -> EventLog:
    """Simulate a process that changes over time and return its event log (concept drift).

    Cases arrive by the arrival process of ``before``. A case follows ``before`` or
    ``after`` depending on when it arrives.

    Parameters
    ----------
    before, after
        The process before and after the change. ``after`` may also be given as
        modifications of ``before`` (a mapping or a function, as in
        :func:`~intarsia.simulate.scenarios`).
    n_cases
        Number of cases (default 1000).
    at
        The change point: a share of the cases in ``(0, 1)`` (0.5: after half of the
        cases have arrived) or a timestamp.
    window
        ``None`` for a sudden drift. Otherwise the length of a gradual transition that
        begins at ``at``: a share of the cases if ``at`` is a share, else a duration.
        Inside the window the probability that a case already follows ``after`` rises
        linearly from 0 to 1.
    seed
        Seed of the run.
    label
        Name of the case attribute that records ``"before"`` or ``"after"`` (the ground
        truth for drift detection); ``None`` leaves it out.
    start, end, max_length, on_incomplete
        As in :meth:`Process.generate <intarsia.simulate.Process.generate>`.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> old = sim.Process(ia.seq("a", ia.xor("b", "c")), probabilities={"b": 0.9}, arrivals="10/h")
    >>> log = sim.drift(old, {"probabilities": {"b": 0.2}}, n_cases=4000, at=0.5, seed=1)
    >>> first, second = log.head(2000), log.filter_cases(log.case_ids >= 2000)
    >>> (
    ...     round(float((first.labels == "b").sum() / 2000), 2),
    ...     round(float((second.labels == "b").sum() / 2000), 2),
    ... )
    (0.9, 0.19)
    """
    later = _apply(before, after, "after")
    root = root_key(seed)
    arrival, n = _arrivals([before, later], root, n_cases, start, end)
    if isinstance(at, int | float) and not isinstance(at, bool):
        if not 0.0 < at < 1.0:
            raise OptionError("at must be a share of the cases in (0, 1), or a timestamp")
        place = (np.arange(n) + 0.5) / max(n, 1)
        begin = float(at)
        length = None if window is None else float(window)  # type: ignore[arg-type]
    else:
        if arrival is None:
            raise OptionError(
                "a change at a point in time needs cases that arrive over time: give the "
                "process arrivals=..., or use a share of the cases, e.g. at=0.5"
            )
        place = arrival.astype(np.float64) / 1e9
        begin = float(parse_timestamp(at).astype(np.int64)) / 1e9  # type: ignore[arg-type]
        length = None if window is None else parse_duration(window)
    if length is None:
        moved = place >= begin
    else:
        if not length > 0:
            raise OptionError("window must be positive (or None for a sudden drift)")
        u = uniform(case_keys(root, np.arange(n, dtype=np.int64)), _REGIME)
        moved = u < np.clip((place - begin) / length, 0.0, 1.0)
    extra = None if label is None else {label: np.where(moved, "after", "before")}
    return simulate(
        [before, later],
        moved.astype(np.int64),
        root=root,
        arrival=arrival,
        max_length=max_length,
        on_incomplete=on_incomplete,
        extra=extra,
    )
