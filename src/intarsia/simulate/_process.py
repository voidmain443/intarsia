"""``Process``: a readable, immutable description of a process that generates logs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core.errors import ModelError, OptionError, PieceError
from intarsia.core.log import EventLog
from intarsia.core.rng import Seed
from intarsia.core.table import SHARE, Table
from intarsia.core.time import DurationLike, TimestampLike, parse_duration, parse_timestamp
from intarsia.models.bpmn import BPMN
from intarsia.models.dfg import DFG, START
from intarsia.models.heuristics import HeuristicsNet
from intarsia.models.petri import PetriNet
from intarsia.models.tree import Operator, ProcessTree
from intarsia.simulate import _flow
from intarsia.simulate._arrivals import Arrivals, poisson
from intarsia.simulate._automaton import Automaton, from_markov, from_petri, run, run_net
from intarsia.simulate._calendar import Calendar
from intarsia.simulate._dist import Categorical, Distribution, as_distribution, categorical
from intarsia.simulate._flow import Node, Probabilities
from intarsia.simulate._keys import Keys, root_key, stream, uniform
from intarsia.simulate._markov import Markov
from intarsia.simulate._plan import Plan, lookup_for, plan_sequences, plan_tree
from intarsia.simulate._spec import By, as_mapping, leaves, map_leaves, split
from intarsia.simulate._world import Incomplete, arrival_times, simulate

__all__ = ["ANY", "Process"]

ANY = "*"
"""Key of ``durations``, ``waits`` and ``calendar`` that stands for every activity."""

Ints = NDArray[np.int64]
_DURATION = stream("duration")
_WAIT = stream("wait")
_ORDER = stream("order")
_FIELDS = (
    "flow", "probs", "durations", "waits", "arrivals", "attributes", "resources",
    "performed_by", "calendars", "redo", "start", "name",
)  # fmt: skip


def _as_flow(flow: Any, prefix: str = "") -> Any:
    if isinstance(flow, By):
        cases = tuple((key, _as_flow(sub, f"{i}/")) for i, (key, sub) in enumerate(flow.cases))
        default = _as_flow(flow.default, "d/") if flow.has_default else None
        return By(flow.attribute, cases, default, flow.has_default, flow.edges)
    if isinstance(flow, ProcessTree):
        return _flow.from_tree(flow, prefix)
    if isinstance(flow, Node | Markov):
        return flow
    if isinstance(flow, DFG):
        return Markov.from_dfg(flow)
    if isinstance(flow, HeuristicsNet | BPMN):
        from intarsia.convert import to_petri

        return to_petri(flow)
    if isinstance(flow, PetriNet):
        return flow.copy()
    raise ModelError(
        "flow must be a ProcessTree, a Markov chain, a DFG, a PetriNet, a HeuristicsNet, a "
        f"BPMN model or a by(...) of those, got {type(flow).__name__}"
    )


def _flow_labels(flow: Any) -> tuple[str, ...]:
    found: set[str] = set()
    for leaf in leaves(flow):
        if isinstance(leaf, Node):
            found.update(_flow.labels_of(leaf))
        elif isinstance(leaf, Markov):
            found.update(leaf.activities)
        else:
            found.update(leaf.labels)
    return tuple(sorted(found))


def _public_flow(flow: Any) -> Any:
    return map_leaves(flow, lambda f: _flow.to_tree(f) if isinstance(f, Node) else f)


def _flow_key(flow: Any) -> Any:
    return map_leaves(
        flow,
        lambda f: _flow.signature(f) if isinstance(f, Node) else
        (f.to_dict() if isinstance(f, PetriNet) else f),
    )  # fmt: skip


def _attribute(value: Any) -> Any:
    if isinstance(value, Categorical | Distribution):
        return value
    if isinstance(value, Mapping):
        return categorical(value)
    return categorical([value])


class Process:
    """A process you can describe in a few lines, and generate event logs from.

    A ``Process`` is immutable. Its modifiers (``with_...``, :meth:`without`,
    :meth:`insert`, :meth:`for_segment`) return changed copies, which is how what-if
    scenarios are built: see :func:`~intarsia.simulate.scenarios` and
    :func:`~intarsia.simulate.ab_test`.

    Parameters
    ----------
    flow
        The control flow: a :class:`~intarsia.ProcessTree` (``ia.seq``, ``ia.xor``,
        ``ia.par``, ``ia.loop``, ``ia.tau``), a :class:`~intarsia.simulate.Markov` chain or
        :class:`~intarsia.DFG` (read as a Markov chain), or a :class:`~intarsia.PetriNet`,
        :class:`~intarsia.HeuristicsNet` or :class:`~intarsia.BPMN` model (the last two are
        converted with :func:`intarsia.convert.to_petri`). A :func:`~intarsia.simulate.by` of
        flows gives different kinds of cases different flows.
    probabilities
        Probabilities of the choices of a tree, by activity: ``{"checkout": 0.4}`` is the
        probability of the branch that contains ``checkout``, at the nearest choice
        above it (an ``xor``, or the redo part of a ``loop``). The other branches share
        the rest. Use a branch as a tree for a key when a label is ambiguous, a list for
        all branches of a choice at once (``{ia.xor("a", "b", "c"): [0.5, 0.3, 0.2]}``),
        and :func:`~intarsia.simulate.repeat` for the repetition of a loop. Values may be
        :func:`~intarsia.simulate.by` objects. :meth:`choices` shows the result.
    durations
        Service time per activity: a distribution, a plain duration (``"5min"``) or a
        ``by(...)``. Activities without an entry take no time. The key ``"*"`` stands
        for all activities without their own entry.
    waits
        Delay before an activity may start, counted from the completion of what it
        waits for; same values as ``durations``. A key ``(a, b)`` applies when ``b``
        directly follows ``a`` (``Process.START`` for the first activity of a case).
    arrivals
        When cases arrive: :func:`~intarsia.simulate.poisson`,
        :func:`~intarsia.simulate.every`, :func:`~intarsia.simulate.interarrival`, or a rate
        such as ``"200/day"`` (Poisson). Without arrivals all cases arrive at ``start``.
    attributes
        Case attributes: ``{name: categorical(...) | distribution | by(...)}``. A later
        attribute may depend on an earlier one through ``by``.
    resources
        Pools with limited capacity: ``{"agent": 3}``. Activities performed by a pool
        queue for a free unit (first come, first served).
    performed_by
        ``{activity: pool}``. A name that is not in ``resources`` is a label without a
        capacity limit. Fills the resource column of the log.
    calendar
        A :class:`~intarsia.simulate.Calendar` for all activities, or
        ``{activity: calendar}`` (``"*"`` for the others). Work starts at the next
        working moment and pauses outside working time. Waits are not affected.
    redo
        Probability that a loop goes around again when nothing else is specified.
    start
        When generated logs begin unless ``generate(start=...)`` says otherwise. A
        process fitted to a log (:func:`~intarsia.simulate.fit`) starts where that log
        started; without it the default is ``"2024-01-01"``, a Monday.
    name
        Optional name, shown in the repr.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> shop = sim.Process(
    ...     ia.seq("visit", ia.loop("browse", "add to cart"), ia.xor("checkout", ia.tau())),
    ...     probabilities={
    ...         "add to cart": 0.4,
    ...         "checkout": sim.by("device", mobile=0.2, desktop=0.5),
    ...     },
    ...     durations={"checkout": sim.lognormal("2min", 0.6)},
    ...     waits={"*": sim.exponential("40s")},
    ...     arrivals="200/day",
    ...     attributes={"device": sim.categorical({"mobile": 0.7, "desktop": 0.3})},
    ... )
    >>> log = shop.generate(5000, start="2026-01-01", seed=1)
    >>> log
    EventLog(5,000 cases · 17,968 events · 4 activities · 2026-01-01 → 2026-01-25)
    >>> faster = shop.with_duration("checkout", scale=0.5)
    >>> faster.generate(5000, start="2026-01-01", seed=1).to_traces() == log.to_traces()
    True
    """

    __slots__ = (*("_" + name for name in _FIELDS[:-1]), "name")
    __array_ufunc__ = None
    START = START
    ANY = ANY

    _flow: Any
    _probs: Probabilities
    _durations: dict[str, Any]
    _waits: dict[Any, Any]
    _arrivals: Arrivals | None
    _attributes: dict[str, Any]
    _resources: dict[str, int]
    _performed_by: dict[str, str]
    _calendars: dict[str, Calendar | None]
    _redo: float
    name: str

    def __init__(
        self,
        flow: Any,
        /,
        *,
        probabilities: Mapping[Any, Any] | None = None,
        durations: Mapping[str, Any] | None = None,
        waits: Mapping[Any, Any] | None = None,
        arrivals: Arrivals | str | float | None = None,
        attributes: Mapping[str, Any] | None = None,
        resources: Mapping[str, int] | None = None,
        performed_by: Mapping[str, str] | None = None,
        calendar: Calendar | Mapping[str, Calendar | None] | None = None,
        redo: float = 0.5,
        start: TimestampLike | None = None,
        name: str = "",
    ) -> None:
        self._flow = _as_flow(flow)
        self._start = None if start is None else parse_timestamp(start)
        self._probs = {}
        self._durations = {}
        self._waits = {}
        self._arrivals = None
        self._attributes = {}
        self._resources = {}
        self._performed_by = {}
        self._calendars = {}
        if not 0.0 <= redo < 1.0:
            raise ModelError(f"redo must lie in [0, 1), got {redo!r}")
        self._redo = float(redo)
        self.name = str(name)
        self._set_probabilities(probabilities or {})
        self._set_times("durations", durations or {})
        self._set_times("waits", waits or {})
        self._set_arrivals(arrivals)
        self._set_attributes(attributes or {})
        self._set_resources(resources or {})
        self._set_performed_by(performed_by or {})
        self._set_calendar(calendar)

    # ------------------------------------------------------------------ setters (private)
    # Used by __init__ and, on fresh copies only, by the modifiers.

    def _copy(self) -> Process:
        new = object.__new__(Process)
        for slot in self.__slots__:
            value = getattr(self, slot)
            setattr(new, slot, dict(value) if isinstance(value, dict) else value)
        return new

    def _check_activity(self, label: Any, what: str) -> None:
        known = self.activities
        if label != ANY and label not in known:
            raise ModelError(
                f"{what}: {label!r} is not an activity of the flow; activities are {list(known)}"
            )

    def _set_probabilities(self, changes: Mapping[Any, Any]) -> None:
        changes = as_mapping(changes, "probabilities", "{'checkout': 0.3}")
        if not changes:
            return
        chain_keys = {
            k: v
            for k, v in changes.items()
            if isinstance(k, tuple) and len(k) == 2 and not isinstance(v, By)
        }
        tree_keys = {k: v for k, v in changes.items() if k not in chain_keys}
        trees = [f for f in leaves(self._flow) if isinstance(f, Node)]
        chains = [f for f in leaves(self._flow) if isinstance(f, Markov)]
        if tree_keys and not trees:
            if not chains:
                raise ModelError(
                    "probabilities by activity need a process tree or a Markov chain as "
                    "the flow; a Petri net has no probabilities to set (play_out takes "
                    "weights=)."
                )
            for key, value in tree_keys.items():
                self._chain_activity(key, probability=value)
            tree_keys = {}
        used = 0
        for tree in trees:
            self._probs, count = _flow.apply_probabilities(
                tree, self._probs, tree_keys, missing_ok=len(trees) > 1
            )
            used = max(used, count)
            _flow.check_sums(tree, self._probs)
        if trees and used < len(tree_keys):
            raise ModelError(
                f"probabilities: some of {list(tree_keys)} are in none of the alternative flows"
            )
        if chain_keys:
            if not any(isinstance(f, Markov) for f in leaves(self._flow)):
                raise ModelError("(source, target) probabilities need a Markov chain as the flow")

            def change(flow: Any) -> Any:
                if isinstance(flow, Markov):
                    for (source, target), p in chain_keys.items():
                        flow = flow.with_probability(source, target, p)
                return flow

            self._flow = map_leaves(self._flow, change)

    def _chain_activity(
        self, activity: Any, *, probability: Any = None, scale: float | None = None
    ) -> None:
        """Change the probability of every transition into an activity of a Markov flow."""
        chains = [f for f in leaves(self._flow) if isinstance(f, Markov)]
        hint = (
            "or fit a tree instead (sim.fit(log, flow='tree')), whose choices are named by activity"
        )
        if not isinstance(activity, str) or isinstance(probability, By):
            raise ModelError(
                f"probabilities: on a Markov chain the key is a transition (source, target) "
                f"or an activity with 0.0 or scale=, got {activity!r}: {probability!r}"
            )
        into = [(chain, h) for chain in chains for h in chain.into(activity)]
        if not into:
            self._check_activity(activity, "probabilities")
        if scale is None and float(probability) != 0.0 and len(into) > 1:
            chain, history = into[0]
            source = (history[-1] if history else START) if chain.order == 1 else history
            current = chain.transitions[history][activity]
            raise ModelError(
                f"probabilities: on this Markov chain {activity!r} follows {len(into)} "
                f"different activities, so one probability for it is ambiguous. Name the "
                f"transition, e.g. with_probability(({source!r}, {activity!r}), "
                f"{float(probability):g}) (it is {current:.3g} now); to make the activity "
                f"rarer or more frequent everywhere use with_probability({activity!r}, "
                f"scale=...), to remove it 0.0; {hint}."
            )

        def change(flow: Any) -> Any:
            if isinstance(flow, Markov) and flow.into(activity):
                if scale is not None:
                    return flow.with_activity(activity, scale=scale)
                return flow.with_activity(activity, probability=float(probability))
            return flow

        self._flow = map_leaves(self._flow, change)

    def _set_times(self, field: str, changes: Mapping[Any, Any]) -> None:
        changes = as_mapping(changes, field, "{'review': '10min'}")
        table: dict[Any, Any] = getattr(self, "_" + field)
        for key, value in changes.items():
            if isinstance(key, tuple) and field == "waits":
                if len(key) != 2:
                    raise ModelError(f"waits: a transition key is a pair (a, b), got {key!r}")
                if key[0] != START:
                    self._check_activity(key[0], field)
                self._check_activity(key[1], field)
            else:
                self._check_activity(key, field)
            if value is None:
                table.pop(key, None)
            else:
                table[key] = map_leaves(value, as_distribution)

    def _set_arrivals(self, arrivals: Arrivals | str | float | None) -> None:
        if arrivals is None or isinstance(arrivals, Arrivals):
            self._arrivals = arrivals
        else:
            self._arrivals = poisson(arrivals)

    def _set_attributes(self, changes: Mapping[str, Any]) -> None:
        changes = as_mapping(changes, "attributes", "{'device': {'mobile': 0.7, 'desktop': 0.3}}")
        for name, value in changes.items():
            if not isinstance(name, str) or name in ("case_id", "activity", "timestamp",
                                                     "start_timestamp", "resource"):  # fmt: skip
                raise ModelError(f"{name!r} cannot be the name of a case attribute")
            if value is None:
                self._attributes.pop(name, None)
            else:
                self._attributes[name] = map_leaves(value, _attribute)

    def _set_resources(self, changes: Mapping[str, int | None]) -> None:
        changes = as_mapping(changes, "resources", "{'clerk': 2}")
        for name, capacity in changes.items():
            if capacity is None:
                self._resources.pop(name, None)
                continue
            if isinstance(capacity, bool) or int(capacity) != capacity or capacity < 1:
                raise ModelError(
                    f"the capacity of pool {name!r} must be a positive int: {capacity!r}"
                )
            self._resources[str(name)] = int(capacity)

    def _set_performed_by(self, changes: Mapping[str, str | None]) -> None:
        changes = as_mapping(changes, "performed_by", "{'review': 'clerk'}")
        for activity, pool in changes.items():
            self._check_activity(activity, "performed_by")
            if activity == ANY:
                raise ModelError("performed_by needs one entry per activity; '*' is not supported")
            if pool is None:
                self._performed_by.pop(activity, None)
            else:
                self._performed_by[activity] = str(pool)

    def _set_calendar(self, calendar: Calendar | Mapping[str, Calendar | None] | None) -> None:
        if calendar is None:
            self._calendars = {}
            return
        if not isinstance(calendar, Calendar | Mapping):
            raise PieceError(
                "calendar must be a Calendar such as sim.business_hours('09:00', '17:00') or "
                "a mapping {activity: Calendar}, got "
                f"{type(calendar).__name__} {calendar!r}"
            )
        table = {ANY: calendar} if isinstance(calendar, Calendar) else dict(calendar)
        for activity, value in table.items():
            self._check_activity(activity, "calendar")
            if value is not None and not isinstance(value, Calendar):
                raise ModelError(f"calendar of {activity!r} must be a Calendar or None: {value!r}")
        self._calendars = {**self._calendars, **table}

    # ------------------------------------------------------------------ description

    @property
    def flow(self) -> Any:
        """The control flow (a tree, a Markov chain, a Petri net, or a ``by`` of those)."""
        return _public_flow(self._flow)

    @property
    def activities(self) -> tuple[str, ...]:
        """All activities of the flow, sorted."""
        return _flow_labels(self._flow)

    @property
    def durations(self) -> dict[str, Any]:
        """Service times per activity (a copy)."""
        return dict(self._durations)

    @property
    def waits(self) -> dict[Any, Any]:
        """Delays before activities (a copy)."""
        return dict(self._waits)

    @property
    def arrivals(self) -> Arrivals | None:
        """The arrival process."""
        return self._arrivals

    @property
    def attributes(self) -> dict[str, Any]:
        """Case attribute distributions (a copy)."""
        return dict(self._attributes)

    @property
    def resources(self) -> dict[str, int]:
        """Capacity of each limited pool (a copy)."""
        return dict(self._resources)

    @property
    def performed_by(self) -> dict[str, str]:
        """The pool or label that performs each activity (a copy)."""
        return dict(self._performed_by)

    @property
    def calendar(self) -> dict[str, Calendar | None]:
        """Calendars per activity; ``"*"`` holds the default (a copy)."""
        return dict(self._calendars)

    @property
    def start(self) -> np.datetime64 | None:
        """Default start of generated logs, or ``None`` for ``"2024-01-01"``."""
        return self._start

    @property
    def redo(self) -> float:
        """Default probability that a loop goes around again."""
        return self._redo

    @property
    def is_timed(self) -> bool:
        """Whether the process says anything about time (if not, it generates order-only logs
        unless ``start`` is given).
        """
        return bool(
            self._durations or self._waits or self._arrivals is not None
            or self._calendars or self._has_limited
        )  # fmt: skip

    @property
    def _has_limited(self) -> bool:
        return any(pool in self._resources for pool in self._performed_by.values())

    @property
    def _has_service(self) -> bool:
        return bool(self._durations)

    def choices(self) -> Table:
        """Return the decision points of the flow and their probabilities.

        Returns
        -------
        Table
            For a tree: one row per branch with ``at`` (the choice or loop), ``kind``
            (``"choice"`` or ``"loop"``), ``branch`` and ``probability`` (a number or the
            ``by(...)`` it depends on). For a Markov chain: its transition table.

        Examples
        --------
        >>> import intarsia as ia
        >>> from intarsia import simulate as sim
        >>> flow = ia.seq("a", ia.xor("b", "c", ia.tau()), ia.loop("d", "e"))
        >>> sim.Process(flow, probabilities={"b": 0.5, "e": 0.2}).choices()
        at                kind    branch    probability
        X('b', 'c', tau)  choice  'b'       50.0%
        X('b', 'c', tau)  choice  'c'       25.0%
        X('b', 'c', tau)  choice  tau       25.0%
        *('d', 'e')       loop    redo 'e'  20.0%
        *('d', 'e')       loop    (exit)    80.0%
        [5 rows × 4 columns]
        """
        if isinstance(self._flow, Markov):
            return self._flow.to_table()
        if not isinstance(self._flow, Node):
            raise ModelError(
                "choices() describes a process tree or a Markov chain; this process has "
                f"{type(self._flow).__name__} as its flow"
            )
        rows = _flow.choice_rows(self._flow, self._probs, self._redo)
        return Table(
            {
                "at": [r["at"] for r in rows],
                "kind": [r["kind"] for r in rows],
                "branch": [r["branch"] for r in rows],
                "probability": np.fromiter(
                    (r["probability"] for r in rows), dtype=object, count=len(rows)
                ),
            },
            units={"probability": SHARE},
        )

    # ------------------------------------------------------------------ identity

    def _state(self) -> dict[str, Any]:
        return {name: getattr(self, "name" if name == "name" else "_" + name) for name in _FIELDS}

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Process):
            return NotImplemented
        mine, theirs = self._state(), other._state()
        mine["flow"], theirs["flow"] = _flow_key(self._flow), _flow_key(other._flow)
        return mine == theirs

    __hash__ = None  # type: ignore[assignment]

    def __reduce__(self) -> tuple[Any, ...]:
        return (_restore, (self._state(),))

    def __repr__(self) -> str:
        if isinstance(self._flow, Node):
            flow = str(_flow.to_tree(self._flow))
            flow = flow if len(flow) <= 70 else flow[:67] + "..."
        else:
            flow = repr(self._flow)
        parts = [flow]
        for label, table in (
            ("durations", self._durations),
            ("waits", self._waits),
            ("attributes", self._attributes),
            ("resources", self._resources),
        ):
            if table:
                names = ", ".join(str(k) for k in table) if len(table) <= 4 else str(len(table))
                parts.append(f"{label}: {names}")
        if self._arrivals is not None:
            parts.append(f"arrivals: {self._arrivals!r}")
        head = f"Process {self.name!r}" if self.name else "Process"
        return f"<{head}: " + " · ".join(parts) + ">"

    # ------------------------------------------------------------------ generation

    def generate(
        self,
        n_cases: int | None = None,
        *,
        start: TimestampLike | None = None,
        end: TimestampLike | None = None,
        seed: Seed = None,
        max_length: int = 1000,
        on_incomplete: Incomplete = "error",
    ) -> EventLog:
        """Simulate the process and return the event log.

        Parameters
        ----------
        n_cases
            Number of cases to simulate (default 1000). With ``end`` it may be omitted:
            then as many cases are simulated as arrive before ``end``.
        start
            When the first case may arrive. The default is the ``start`` of the process
            (for a fitted twin, the start of the log it was fitted to), else
            ``"2024-01-01"``, a Monday. A process
            that says nothing about time (no durations, waits, arrivals, calendars or
            limited resources) generates an *order-only* log unless ``start`` is given.
        end
            Stop the arrivals at this moment (cases that arrived are completed).
        seed
            ``int`` for a reproducible log, a ``numpy.random.Generator``, or ``None``.
            Every random number is a function of the seed, the case and its purpose
            (*common random numbers*): two processes that differ in one parameter give,
            with the same seed, logs that differ only where that parameter matters.
        max_length
            Upper bound on the events of one case, the guard against endless loops.
        on_incomplete
            What to do with cases that exceed ``max_length`` or get stuck (a Petri net
            in a deadlock): ``"error"`` raises ``ModelError``, ``"drop"`` leaves them
            out, ``"keep"`` keeps their first ``max_length`` events.

        Returns
        -------
        EventLog
            Columns ``case_id`` (0, 1, 2, ... in order of arrival), ``activity``,
            ``timestamp`` (completion), ``start_timestamp`` (if the process has
            durations) and ``resource`` (if it has ``performed_by``), with the case
            attributes of the process. A case that happens to have no events (every
            step was skipped) cannot be part of a log and is left out; the missing case
            ids tell which, and ``n_cases - log.n_cases`` how many.

        Examples
        --------
        >>> import intarsia as ia
        >>> from intarsia import simulate as sim
        >>> desk = sim.Process(
        ...     ia.seq("register", "review", ia.xor("approve", "reject")),
        ...     durations={"review": sim.exponential("20min")},
        ...     arrivals="2/h",
        ...     resources={"clerk": 1},
        ...     performed_by={"review": "clerk"},
        ... )
        >>> log = desk.generate(500, seed=7)
        >>> log.roles.start_timestamp, sorted(set(log.resources.tolist()), key=str)
        ('start_timestamp', [None, 'clerk'])
        >>> wait = ia.stats.waiting_times(log)  # queueing for the one clerk
        >>> str(wait["activity"][0]), ia.humanize_duration(wait["mean_duration"][0])
        ('review', '37m 17s')
        """
        if n_cases is not None and n_cases < 0:
            raise OptionError("n_cases must not be negative")
        root = root_key(seed)
        timed = self.is_timed or start is not None or end is not None or self._start is not None
        arrival: Ints | None = None
        if timed:
            arrival = arrival_times(self, root, n_cases=n_cases, start=start, end=end)
            n = int(arrival.shape[0])
        else:
            n = 1000 if n_cases is None else n_cases
        return simulate(
            [self],
            np.zeros(n, dtype=np.int64),
            root=root,
            arrival=arrival,
            max_length=max_length,
            on_incomplete=on_incomplete,
        )

    def _draw_attributes(self, keys: Keys) -> dict[str, NDArray[Any]]:
        values: dict[str, NDArray[Any]] = {}
        lookup = lookup_for(values)
        n = keys.shape[0]
        for name, spec in self._attributes.items():
            u = uniform(keys, stream("attribute", name))
            parts = split(spec, lookup)
            if len(parts) == 1 and parts[0][0] is None:
                values[name] = np.asarray(parts[0][1].quantile(u))
                continue
            pieces = [(index, np.asarray(d.quantile(u[index]))) for index, d in parts]
            kinds = {p.dtype.kind for _, p in pieces}
            if len(kinds) == 1 or kinds <= set("iuf"):
                dtype = np.result_type(*(p.dtype for _, p in pieces))
            else:
                dtype = np.dtype(object)
            column = np.empty(n, dtype=dtype)
            for index, piece in pieces:
                column[index] = piece
            values[name] = column
        return values

    def _plans(
        self,
        cases: Ints,
        keys: Keys,
        attributes: Mapping[str, NDArray[Any]],
        *,
        timed: bool,
        max_length: int,
    ) -> list[Plan]:
        lookup = lookup_for(attributes)
        plans: list[Plan] = []
        for index, flow in split(self._flow, lookup):
            if index is None:
                sub_cases, sub_keys, sub_lookup = cases, keys, lookup
            else:
                sub_cases, sub_keys = cases[index], keys[index]

                def sub_lookup(name: str, index: Any = index) -> NDArray[Any]:
                    picked: NDArray[Any] = lookup(name)[index]
                    return picked

            if isinstance(flow, Node):
                plan = plan_tree(
                    flow, self._probs, redo=self._redo, cases=sub_cases, keys=sub_keys,
                    lookup=sub_lookup, max_length=max_length,
                )  # fmt: skip
            else:
                machine = from_markov(flow) if isinstance(flow, Markov) else from_petri(flow)
                if isinstance(machine, Automaton):
                    played = run(machine, sub_keys, max_length=max_length)
                else:
                    played = run_net(machine, sub_keys, max_length=max_length)
                plan = plan_sequences(played, machine.labels, cases=sub_cases, keys=sub_keys)
            self._fill(plan, sub_lookup, timed)
            plans.append(plan)
        return plans

    def _sample(self, spec: Any, plan: Plan, nodes: Ints, lookup: Any, name: np.uint64) -> Ints:
        out = np.zeros(nodes.shape[0], dtype=np.int64)
        local = plan.loc[nodes]
        for index, dist in split(spec, lambda attribute: lookup(attribute)[local]):
            chosen = slice(None) if index is None else index
            seconds = dist.quantile(uniform(plan.ukey[nodes[chosen]], name))
            out[chosen] = np.rint(np.maximum(seconds, 0.0) * 1e9).astype(np.int64)
        return out

    def _fill(self, plan: Plan, lookup: Any, timed: bool) -> None:
        """Sample service times and waits and attach pools and calendars to a plan."""
        n = plan.n_nodes
        plan.dur = np.zeros(n, dtype=np.int64)
        plan.wait = np.zeros(n, dtype=np.int64)
        plan.pool = np.full(n, -1, dtype=np.int64)
        plan.cal = np.full(n, -1, dtype=np.int64)
        is_activity = plan.act >= 0
        if not timed:
            # An order-only log: activities race with exponential "virtual" durations, so
            # among parallel branches each one is equally likely to move next.
            u = uniform(plan.ukey[is_activity], _ORDER)
            plan.dur[is_activity] = np.rint(-np.log1p(-u) * 1e9).astype(np.int64) + 1
            return
        first = plan.cases.shape[0]  # nodes below this are arrival nodes
        code = {a: i for i, a in enumerate(plan.labels)}
        transitions = [k for k in self._waits if isinstance(k, tuple)]
        for label, c in code.items():
            nodes = np.flatnonzero(plan.act == c)
            if not nodes.size:
                continue
            spec = self._durations.get(label, self._durations.get(ANY))
            if spec is not None:
                plan.dur[nodes] = self._sample(spec, plan, nodes, lookup, _DURATION)
            spec = self._waits.get(label, self._waits.get(ANY))
            if spec is not None:
                plan.wait[nodes] = self._sample(spec, plan, nodes, lookup, _WAIT)
            for source, target in transitions:
                if target != label:
                    continue
                before = plan.pred[nodes]
                if source == START:
                    hit = before < first
                elif source in code:
                    hit = plan.act[before] == code[source]
                else:
                    continue
                if hit.any():
                    plan.wait[nodes[hit]] = self._sample(
                        self._waits[source, target], plan, nodes[hit], lookup, _WAIT
                    )
            pool = self._performed_by.get(label)
            if pool is not None:
                entry = (pool, self._resources.get(pool, 0))
                if entry not in plan.pools:
                    plan.pools.append(entry)
                plan.pool[nodes] = plan.pools.index(entry)
            calendar = self._calendars.get(label, self._calendars.get(ANY))
            if calendar is not None:
                if calendar not in plan.calendars:
                    plan.calendars.append(calendar)
                plan.cal[nodes] = plan.calendars.index(calendar)

    # ------------------------------------------------------------------ what-if modifiers

    def with_probability(
        self, key: Any, probability: Any = None, /, *, scale: float | None = None
    ) -> Process:
        """Return a process with one probability changed.

        ``key`` and ``probability`` are as in the ``probabilities`` argument: an activity
        (its branch), a tree, ``repeat(...)``, or ``(source, target)`` for a Markov chain.
        The other branches of the choice make room: those with a number keep their
        proportions, those without share what is left.

        On a Markov chain (the default flow of :func:`~intarsia.simulate.fit`) an activity
        name stands for *every transition into that activity*: ``0.0`` removes them all,
        and ``scale=0.5`` halves the probability of each; the other transitions of each
        source keep their proportions. One absolute probability for an activity that
        follows several others would be ambiguous: name the transition
        ``(source, target)`` for that.

        With the same seed, cases that the change does not concern take the same path as
        before (common random numbers).

        Examples
        --------
        >>> import intarsia as ia
        >>> from intarsia import simulate as sim
        >>> base = sim.Process(ia.seq("a", ia.xor("b", ia.tau())), probabilities={"b": 0.2})
        >>> more = base.with_probability("b", 0.6)
        >>> more.choices()["probability"].tolist(), base.choices()["probability"].tolist()
        ([0.6, 0.4], [0.2, 0.8])
        """
        if (probability is None) == (scale is None):
            raise OptionError("give either a probability or scale=")
        if scale is None:
            return self.with_probabilities({key: probability})
        new = self._copy()
        if isinstance(key, tuple) and len(key) == 2:
            current = [
                f.transitions[h][key[1]]
                for f in leaves(self._flow)
                if isinstance(f, Markov)
                for h in f.into(key[1])
                if (h[-1] if h else START) == key[0] or h == key[0]
            ]
            if not current:
                raise ModelError(f"the flow has no transition {key!r} to scale")
            if len(set(current)) > 1:
                raise ModelError(
                    f"{key!r} has several probabilities (a higher-order chain); name the "
                    "history tuple as the source"
                )
            new._set_probabilities({key: current[0] * scale})
            return new
        if any(isinstance(f, Node) for f in leaves(self._flow)):
            raise ModelError(
                "scale= changes transition probabilities of a Markov chain; in a process "
                "tree give the new probability itself (choices() shows the current one)"
            )
        new._chain_activity(key, scale=scale)
        return new

    def with_probabilities(self, probabilities: Mapping[Any, Any], /) -> Process:
        """Return a process with several probabilities changed (see :meth:`with_probability`)."""
        new = self._copy()
        new._set_probabilities(probabilities)
        return new

    def _with_time(
        self,
        field: str,
        key: Any,
        value: Any,
        scale: float | None,
        shift: DurationLike | None = None,
    ) -> Process:
        if value is not None and (scale is not None or shift is not None):
            raise OptionError("give either a new distribution, or scale= and/or shift=")
        if value is None and scale is None and shift is None:
            raise OptionError("give a new distribution, scale= or shift=")
        new = self._copy()
        table: dict[Any, Any] = getattr(new, "_" + field)
        # A transition entry (a, b) wins over the entry of b, so an activity name stands
        # for its own entry and for every transition into it.
        into = [k for k in table if isinstance(k, tuple) and k[1] == key]
        if value is not None:
            new._set_times(field, {key: value})
            for transition in into:
                del table[transition]
            return new
        factor = 1.0 if scale is None else float(scale)
        if not factor >= 0:
            raise OptionError(f"scale must not be negative, got {scale!r}")
        moved = 0.0 if shift is None else parse_duration(shift)

        def change(dist: Any) -> Any:
            out = dist if factor == 1.0 else dist.scaled(factor)
            return out if moved == 0.0 else out.shifted(moved)

        if key == ANY:
            targets = list(table)
        else:
            if not isinstance(key, tuple):
                self._check_activity(key, field)
                if key not in table and ANY in table:
                    table[key] = table[ANY]
            targets = [k for k in (key, *into) if k in table]
            if not targets:
                what = "wait" if field == "waits" else "duration"
                hint = (
                    f" Give it one with with_{what}({key!r}, ...)."
                    if not isinstance(key, tuple)
                    else " An activity name stands for every transition into it."
                )
                raise ModelError(
                    f"{key!r} has no {what} to change: {field} has entries for {list(table)}.{hint}"
                )
        for target in targets:
            table[target] = map_leaves(table[target], change)
        return new

    def with_duration(
        self,
        activity: str,
        duration: Any = None,
        /,
        *,
        scale: float | None = None,
        shift: DurationLike | None = None,
    ) -> Process:
        """Return a process with another service time for an activity.

        Parameters
        ----------
        activity
            The activity, or ``"*"`` (with ``scale``: every activity that has a duration).
        duration
            The new distribution (or duration, or ``by(...)``).
        scale
            Instead: multiply the current service time, e.g. ``scale=0.8`` for 20% faster.
        shift
            Instead, or after scaling: add a fixed time (negative to take it off; a
            service time never drops below zero).

        Examples
        --------
        >>> import intarsia as ia
        >>> from intarsia import simulate as sim
        >>> base = sim.Process(ia.seq("a", "b"), durations={"b": sim.exponential("10min")})
        >>> base.with_duration("b", scale=0.8).durations["b"]
        exponential(mean='8m')
        """
        return self._with_time("durations", activity, duration, scale, shift)

    def with_wait(
        self,
        activity: Any,
        wait: Any = None,
        /,
        *,
        scale: float | None = None,
        shift: DurationLike | None = None,
    ) -> Process:
        """Return a process with another delay before an activity.

        The counterpart of :meth:`with_duration` for waits.

        Parameters
        ----------
        activity
            An activity, ``"*"``, or one transition ``(a, b)``. An activity name stands
            for every wait before that activity: its own entry and every transition into
            it. This is what makes "this step starts sooner" work on a twin fitted with
            the default Markov flow, whose waits are kept per transition.
        wait
            The new distribution. Given for an activity, it replaces the waits of all
            transitions into it.
        scale, shift
            Instead: multiply the current waits, and/or add a fixed time to them.

        Examples
        --------
        >>> import intarsia as ia
        >>> from intarsia import simulate as sim
        >>> twin = sim.fit(ia.datasets.support_tickets(n_cases=300))
        >>> sorted(k for k in twin.waits if k[1] == "close ticket")
        [('resolve ticket', 'close ticket')]
        >>> sooner = twin.with_wait("close ticket", scale=0.5)
        >>> key = ("resolve ticket", "close ticket")
        >>> sooner.waits[key].mean() / twin.waits[key].mean()
        0.5
        """
        return self._with_time("waits", activity, wait, scale, shift)

    def with_arrivals(
        self, arrivals: Arrivals | str | float | None = None, /, *, scale: float | None = None
    ) -> Process:
        """Return a process with another arrival process, or with ``scale`` times as many
        arrivals per unit of time.
        """
        new = self._copy()
        if scale is not None:
            if arrivals is not None or self._arrivals is None:
                raise OptionError("scale= rescales the current arrivals; this needs arrivals")
            new._arrivals = self._arrivals.scaled(scale)
        else:
            new._set_arrivals(arrivals)
        return new

    def with_resources(
        self, pools: Mapping[str, int | None] | None = None, /, **capacities: int | None
    ) -> Process:
        """Return a process with changed pool capacities (``None`` lifts the limit).

        Examples
        --------
        >>> import intarsia as ia
        >>> from intarsia import simulate as sim
        >>> base = sim.Process(ia.seq("a"), resources={"agent": 3}, performed_by={"a": "agent"})
        >>> base.with_resources(agent=5).resources
        {'agent': 5}
        """
        new = self._copy()
        if pools is not None:
            pools = as_mapping(pools, "resources", "{'clerk': 2}")
        new._set_resources({**dict(pools or {}), **capacities})
        return new

    def with_performed_by(self, performed_by: Mapping[str, str | None], /) -> Process:
        """Return a process in which activities are performed by other pools (``None``: by none)."""
        new = self._copy()
        new._set_performed_by(performed_by)
        return new

    def with_attributes(
        self, attributes: Mapping[str, Any] | None = None, /, **named: Any
    ) -> Process:
        """Return a process with added or replaced case attributes (``None`` removes one)."""
        new = self._copy()
        if attributes is not None:
            attributes = as_mapping(
                attributes, "attributes", "{'device': {'mobile': 0.7, 'desktop': 0.3}}"
            )
        new._set_attributes({**dict(attributes or {}), **named})
        return new

    def with_calendar(
        self, calendar: Calendar | Mapping[str, Calendar | None] | None, /
    ) -> Process:
        """Return a process with another calendar: one for all activities, a mapping that
        updates single activities, or ``None`` for none at all.
        """
        new = self._copy()
        new._set_calendar(calendar)
        return new

    def with_name(self, name: str, /) -> Process:
        """Return the process under another name."""
        new = self._copy()
        new.name = str(name)
        return new

    def with_flow(self, flow: Any, /) -> Process:
        """Return a process with another control flow.

        Durations, waits, resources and calendars of activities that still exist are
        kept; probabilities start from scratch.
        """
        new = self._copy()
        new._flow = _as_flow(flow)
        new._probs = {}
        new._prune()
        return new

    def _prune(self) -> None:
        """Forget settings of activities that are no longer in the flow."""
        known = {*self.activities, ANY, START}
        for table in (self._durations, self._waits, self._performed_by, self._calendars):
            for key in list(table):
                parts = key if isinstance(key, tuple) else (key,)
                if any(part not in known for part in parts):
                    del table[key]

    def without(self, *activities: str) -> Process:
        """Return a process in which the given activities no longer happen.

        In a tree the activity becomes a silent step (the choices around it stay as they
        are); in a first-order Markov chain its predecessors lead on to its successors;
        in a Petri net its transitions become silent.

        Examples
        --------
        >>> import intarsia as ia
        >>> from intarsia import simulate as sim
        >>> base = sim.Process(ia.seq("receive", "manual check", "pay"))
        >>> base.without("manual check").flow
        ProcessTree(->('receive', 'pay'))
        """
        new = self._copy()
        for activity in activities:
            if activity not in new.activities:
                raise ModelError(
                    f"cannot remove {activity!r}: the flow has no such activity; activities "
                    f"are {list(new.activities)}"
                )

            def drop(flow: Any, activity: str = activity) -> Any:
                if isinstance(flow, Node):
                    return _flow.remove_label(flow, activity)
                if isinstance(flow, Markov):
                    return flow.without(activity) if activity in flow.activities else flow
                data = flow.to_dict()
                data["transitions"] = [
                    [name, None if label == activity else label]
                    for name, label in data["transitions"]
                ]
                return PetriNet.from_dict(data)

            new._flow = map_leaves(new._flow, drop)
        if not new.activities:
            raise ModelError("removing these activities would leave a process without any")
        new._prune()
        return new

    def insert(
        self,
        activity: str,
        /,
        *,
        before: str | None = None,
        after: str | None = None,
        probability: Any = 1.0,
        duration: Any = None,
        wait: Any = None,
        performed_by: str | None = None,
    ) -> Process:
        """Return a process with a new activity.

        Parameters
        ----------
        activity
            Label of the new activity.
        before, after
            The activity next to which it is inserted. With neither, it is appended at
            the end of a tree.
        probability
            Probability that the new activity happens when its place is reached (a number
            or a ``by(...)``).
        duration, wait, performed_by
            Its service time, the delay before it, and its pool.

        Examples
        --------
        >>> import intarsia as ia
        >>> from intarsia import simulate as sim
        >>> base = sim.Process(ia.seq("order", "ship"))
        >>> base.insert("fraud check", after="order", probability=0.1).flow
        ProcessTree(->(->('order', X('fraud check', tau)), 'ship'))
        """
        if before is not None and after is not None:
            raise OptionError("give at most one of before= and after=")
        anchor = before if before is not None else after
        if anchor is not None:
            self._check_activity(anchor, "insert")
        certain = not isinstance(probability, By) and float(probability) >= 1.0
        new = self._copy()

        def place(flow: Any) -> Any:
            if isinstance(flow, Node):
                if anchor is not None and anchor not in _flow.labels_of(flow):
                    return flow
                tree, choice = _flow.insert_leaf(
                    flow, activity, anchor=anchor, before=before is not None, optional=not certain
                )
                if choice is not None:
                    new._probs[choice] = (probability, None)
                return tree
            if isinstance(flow, Markov) and anchor is not None and not isinstance(probability, By):
                return _chain_insert(flow, activity, anchor, before is not None, float(probability))
            raise ModelError(
                "insert() works on process trees and, next to an existing activity and with "
                "a plain probability, on first-order Markov chains"
            )

        new._flow = map_leaves(new._flow, place)
        if duration is not None:
            new._set_times("durations", {activity: duration})
        if wait is not None:
            new._set_times("waits", {activity: wait})
        if performed_by is not None:
            new._set_performed_by({activity: performed_by})
        return new

    def for_segment(
        self,
        where: Mapping[str, Any] | None = None,
        /,
        *,
        probabilities: Mapping[Any, Any] | None = None,
        durations: Mapping[str, Any] | None = None,
        waits: Mapping[Any, Any] | None = None,
        scale_durations: Mapping[str, float] | None = None,
        scale_waits: Mapping[Any, float] | None = None,
        **equals: Any,
    ) -> Process:
        """Return a process that behaves differently for one segment of cases.

        Parameters
        ----------
        where, **equals
            The segment: case attribute values that must all match, e.g.
            ``device="mobile"`` or ``{"device": "mobile", "tier": "gold"}``.
        probabilities, durations, waits
            What is different for the segment, as in the constructor.
        scale_durations, scale_waits
            ``{activity: factor}``: the segment's times are the current ones times the
            factor.

        Examples
        --------
        >>> import intarsia as ia
        >>> from intarsia import simulate as sim
        >>> base = sim.Process(
        ...     ia.seq("visit", ia.xor("buy", ia.tau())),
        ...     probabilities={"buy": 0.3},
        ...     attributes={"device": sim.categorical({"mobile": 0.6, "desktop": 0.4})},
        ... )
        >>> shop = base.for_segment(device="mobile", probabilities={"buy": 0.1})
        >>> log = shop.generate(100_000, seed=1)
        >>> {
        ...     k: round(float((v.case_lengths == 2).mean()), 2)
        ...     for k, v in log.split_by("device").items()
        ... }
        {'desktop': 0.3, 'mobile': 0.1}
        """
        if where is not None:
            where = as_mapping(where, "the segment of for_segment", "{'device': 'mobile'}")
        for option, given in (("scale_durations", scale_durations), ("scale_waits", scale_waits)):
            if given is not None:
                as_mapping(given, option, "{'review': 0.8}")
        conditions = {**dict(where or {}), **equals}
        if not conditions:
            raise OptionError("for_segment needs a segment, e.g. for_segment(device='mobile', ...)")

        def wrap(special: Any, usual: Any) -> Any:
            out = special
            for attribute, value in reversed(list(conditions.items())):
                out = By(attribute, ((value, out),), usual, True)
            return out

        new = self._copy()
        for field, values, factors in (
            ("durations", durations, scale_durations),
            ("waits", waits, scale_waits),
        ):
            table: dict[Any, Any] = getattr(new, "_" + field)
            changed = self._copy()
            changed._set_times(field, values or {})
            for key, factor in (factors or {}).items():
                changed = changed._with_time(field, key, None, factor)
            theirs: dict[Any, Any] = getattr(changed, "_" + field)
            for key, special in theirs.items():
                usual = table.get(key, table.get(ANY) if not isinstance(key, tuple) else None)
                if key not in table or special != table[key]:
                    table[key] = wrap(special, usual if usual is not None else as_distribution(0))
        if probabilities:
            changed = self.with_probabilities(probabilities)
            nodes = {
                n.uid: n for f in leaves(self._flow) if isinstance(f, Node) for n in _flow.walk(f)
            }
            for uid, entry in changed._probs.items():
                current = self._probs.get(uid, _flow.default_entry(nodes[uid]))
                if entry == current:
                    continue
                is_choice = nodes[uid].op is Operator.XOR
                special = entry if is_choice else (entry[0], *entry[1])
                usual = current if is_choice else (current[0], *current[1])
                if any((s is None) != (u is None) for s, u in zip(special, usual, strict=True)):
                    # one side leaves a share open that the other spells out: spell out both
                    special = _flow.concrete(nodes[uid], entry, self._redo)
                    usual = _flow.concrete(nodes[uid], current, self._redo)
                    special, usual = (
                        (special, usual) if is_choice else ((None, *special), (None, *usual))
                    )
                merged = tuple(
                    u if s == u else wrap(s, u) for s, u in zip(special, usual, strict=True)
                )
                new._probs[uid] = merged if is_choice else (merged[0], merged[1:])
            pairs = zip(list(leaves(self._flow)), list(leaves(changed._flow)), strict=True)
            swap = {id(old): wrap(fresh, old) for old, fresh in pairs
                    if isinstance(old, Markov) and old != fresh}  # fmt: skip
            if swap:
                new._flow = map_leaves(self._flow, lambda f: swap.get(id(f), f))
        return new

    def modified(self, **changes: Any) -> Process:
        """Apply several modifiers at once, named by keyword.

        Accepted keywords: ``probabilities``, ``durations``, ``waits``, ``attributes``,
        ``resources``, ``performed_by`` (mappings merged into the current ones),
        ``scale_durations`` and ``scale_waits`` (``{activity: factor}``), ``arrivals``,
        ``scale_arrivals`` (a factor), ``calendar``, ``without`` (an activity or a list),
        ``flow``, ``redo``, ``start`` and ``name``. This is the form ``effects=`` takes in
        :func:`~intarsia.simulate.ab_test` and :func:`~intarsia.simulate.scenarios`.

        Examples
        --------
        >>> import intarsia as ia
        >>> from intarsia import simulate as sim
        >>> base = sim.Process(ia.seq("a", "b"), durations={"b": "10min"}, arrivals="6/h")
        >>> new = base.modified(scale_durations={"b": 0.5}, scale_arrivals=2)
        >>> new.durations["b"], new.arrivals
        (constant('5m'), poisson('288/day'))
        """
        new = self
        for key, value in changes.items():
            if key == "flow":
                new = new.with_flow(value)
            elif key == "probabilities":
                new = new.with_probabilities(value)
            elif key in ("durations", "waits"):
                for activity, dist in as_mapping(value, key, "{'review': '10min'}").items():
                    if dist is None:
                        new = new._copy()
                        new._set_times(key, {activity: None})
                    else:
                        new = new._with_time(key, activity, dist, None)
            elif key in ("scale_durations", "scale_waits"):
                for activity, factor in as_mapping(value, key, "{'review': 0.8}").items():
                    new = new._with_time(key[6:], activity, None, factor)
            elif key == "arrivals":
                new = new.with_arrivals(value)
            elif key == "scale_arrivals":
                new = new.with_arrivals(scale=value)
            elif key == "attributes":
                new = new.with_attributes(value)
            elif key == "resources":
                new = new.with_resources(value)
            elif key == "performed_by":
                new = new.with_performed_by(value)
            elif key == "calendar":
                new = new.with_calendar(value)
            elif key == "without":
                new = new.without(*([value] if isinstance(value, str) else value))
            elif key == "redo":
                if not 0.0 <= value < 1.0:
                    raise ModelError(f"redo must lie in [0, 1), got {value!r}")
                new = new._copy()
                new._redo = float(value)
            elif key == "start":
                new = new._copy()
                new._start = None if value is None else parse_timestamp(value)
            elif key == "name":
                new = new.with_name(value)
            else:
                raise PieceError(
                    f"modified() does not know {key!r}; it accepts flow, probabilities, "
                    "durations, waits, scale_durations, scale_waits, arrivals, scale_arrivals, "
                    "attributes, resources, performed_by, calendar, without, redo, start and name"
                )
        return new


def _chain_insert(chain: Markov, activity: str, anchor: str, before: bool, p: float) -> Markov:
    if chain.order != 1:
        raise ModelError("insert() needs a first-order Markov chain")
    if activity in chain.activities:
        raise ModelError(f"the chain already has an activity {activity!r}")
    if not 0.0 <= p <= 1.0:
        raise ModelError(f"a probability must lie in [0, 1], got {p!r}")
    table = chain.transitions
    if before:
        for row in table.values():
            through = row.pop(anchor, 0.0)
            if through:
                row[anchor] = through * (1.0 - p)
                row[activity] = through * p
        table[(activity,)] = {anchor: 1.0}
    else:
        old = table[(anchor,)]
        table[(activity,)] = dict(old)
        table[(anchor,)] = {activity: p, **{t: q * (1.0 - p) for t, q in old.items()}}
    return Markov(table)


def _restore(state: dict[str, Any]) -> Process:
    new = object.__new__(Process)
    for name in _FIELDS:
        setattr(new, "name" if name == "name" else "_" + name, state[name])
    return new
