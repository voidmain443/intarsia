"""Roles: which column plays which part in an event log, and how they are inferred."""

from __future__ import annotations

import enum
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Final, Literal, TypeAlias

from intarsia.core.errors import MissingRoleError, SchemaError

__all__ = ["AUTO", "ROLE_NAMES", "Auto", "Roles", "infer_roles"]

ROLE_NAMES: Final = ("case", "activity", "timestamp", "start_timestamp", "resource")


class Auto(enum.Enum):
    """Type of the :data:`AUTO` sentinel.

    Examples
    --------
    Annotate an argument that accepts the sentinel with ``Literal[Auto.AUTO]``:

    >>> from intarsia.core import AUTO, Auto
    >>> AUTO is Auto.AUTO, repr(AUTO)
    (True, 'AUTO')
    >>> def column(role: "str | Auto" = AUTO) -> str:
    ...     return "inferred" if role is AUTO else role
    >>> column(), column("ts")
    ('inferred', 'ts')
    """

    AUTO = "auto"

    def __repr__(self) -> str:
        return "AUTO"


AUTO: Final = Auto.AUTO
"""Sentinel default of role arguments: "infer this role from the column names"."""

RoleArg: TypeAlias = str | Literal[Auto.AUTO]
OptionalRoleArg: TypeAlias = str | Literal[Auto.AUTO] | None


@dataclass(frozen=True, slots=True)
class Roles:
    """Mapping from roles to the user's column names.

    intarsia never renames your columns. A log keeps the names it was given and a ``Roles``
    object records which column is the case id, the activity, and so on.

    Attributes
    ----------
    case
        Column identifying the case (process instance). Required.
    activity
        Column naming the activity of each event. Required.
    timestamp
        Column with the (completion) time of each event, or ``None`` for an order-only log.
    start_timestamp
        Column with the start time of each event, or ``None``.
    resource
        Column naming who or what performed each event, or ``None``.
    case_attributes
        Keyword-only. The names of the case attributes of the log these roles belong to,
        in order, or ``None`` when that is not known (roles written by hand). The
        ``roles`` of a log always carry it, so ``ia.as_log(frame, roles=log.roles)``
        can put the case attributes back where they were. It is a note about the log,
        not a role: it takes no part in ``==``, ``hash``, ``repr``, :meth:`as_dict`,
        :meth:`items` or :meth:`columns`.

    Examples
    --------
    >>> import intarsia as ia
    >>> roles = ia.Roles(case="order", activity="step", timestamp="at")
    >>> roles.timestamp, roles.resource
    ('at', None)
    >>> roles.as_dict()
    {'case': 'order', 'activity': 'step', 'timestamp': 'at', 'start_timestamp': None, \
'resource': None}
    >>> log = ia.EventLog.from_text("ab").with_case_attr("channel", ["web"])
    >>> log.roles.case_attributes, roles.case_attributes
    (('channel',), None)
    """

    case: str
    activity: str
    timestamp: str | None = None
    start_timestamp: str | None = None
    resource: str | None = None
    case_attributes: tuple[str, ...] | None = field(
        default=None, compare=False, repr=False, kw_only=True
    )

    def __post_init__(self) -> None:
        if self.case_attributes is not None and not isinstance(self.case_attributes, tuple):
            if isinstance(self.case_attributes, str):
                raise SchemaError(
                    "case_attributes must be a tuple of column names, got the string "
                    f"{self.case_attributes!r}"
                )
            object.__setattr__(self, "case_attributes", tuple(self.case_attributes))
        used: dict[str, str] = {}
        for role, column in self.items():
            if column is None:
                if role in ("case", "activity"):
                    raise SchemaError(f"the {role!r} role is required and cannot be None")
                continue
            if not isinstance(column, str):
                raise SchemaError(f"role {role!r} must name a column (str), got {column!r}")
            if column in used:
                raise SchemaError(
                    f"column {column!r} cannot play two roles ({used[column]!r} and {role!r})"
                )
            used[column] = role
        if self.start_timestamp is not None and self.timestamp is None:
            raise SchemaError("a 'start_timestamp' role needs a 'timestamp' role as well")

    def as_dict(self) -> dict[str, str | None]:
        """Return ``{role: column or None}`` for all five roles."""
        return {name: getattr(self, name) for name in ROLE_NAMES}

    def items(self) -> Iterable[tuple[str, str | None]]:
        """Iterate over ``(role, column or None)`` pairs."""
        return self.as_dict().items()

    def columns(self) -> tuple[str, ...]:
        """Names of the columns that play a role."""
        return tuple(c for _, c in self.items() if c is not None)

    def role_of(self, column: str, /) -> str | None:
        """Return the role played by ``column``, or ``None``."""
        for role, name in self.items():
            if name == column:
                return role
        return None

    def replace(self, **changes: Any) -> Roles:
        """Return a copy with some roles changed; ``case_attributes`` is carried over."""
        return Roles(**{**self.as_dict(), "case_attributes": self.case_attributes, **changes})

    def __getstate__(self) -> list[Any]:
        return [getattr(self, name) for name in (*ROLE_NAMES, "case_attributes")]

    def __setstate__(self, state: list[Any]) -> None:
        # A pickle written before `case_attributes` existed holds five values.
        values = list(state) + [None] * (len(ROLE_NAMES) + 1 - len(state))
        for name, value in zip((*ROLE_NAMES, "case_attributes"), values, strict=True):
            object.__setattr__(self, name, value)

    def require(self, role: str, /, *, needed_for: str = "This operation") -> str:
        """Return the column of ``role`` or raise :class:`MissingRoleError`.

        Parameters
        ----------
        role
            One of ``case``, ``activity``, ``timestamp``, ``start_timestamp``, ``resource``.
        needed_for
            What needs the role, for the error message (e.g. ``"dfg(durations=True)"``).
        """
        column: str | None = getattr(self, role)
        if column is None:
            raise MissingRoleError(
                f"{needed_for} needs the {role!r} role, but this log has none. Build the log "
                f"with `{role}=<column name>`, or assign it with "
                f"`log.with_roles({role}=<column name>)`."
            )
        return column


# Aliases per role, in tiers. Inference takes the first tier with a match; two matches in
# the same tier are ambiguous. Names are compared lower-cased with separators normalized.
_ALIASES: dict[str, tuple[tuple[str, ...], ...]] = {
    "case": (
        ("case_id", "case", "caseid", "case:concept:name", "case_concept_name", "case_name"),
        ("trace_id", "trace", "traceid", "process_instance_id", "instance_id"),
        ("session_id", "session", "sessionid", "user_id", "userid", "user", "order_id"),
    ),
    "activity": (
        ("activity", "activity_name", "activity_id", "concept:name", "concept_name"),
        ("event", "event_name", "eventname", "event_type", "task", "action", "step"),
    ),
    "timestamp": (
        (
            "timestamp",
            "time:timestamp",
            "time_timestamp",
            "event_time",
            "event_timestamp",
            "eventtime",
            "ts",
            "time",
            "datetime",
        ),
        ("complete_timestamp", "end_timestamp", "end_time", "completed_at", "complete_time"),
        ("date", "created_at", "occurred_at"),
    ),
    "start_timestamp": (
        ("start_timestamp", "start_time", "started_at", "time:start_timestamp", "start"),
    ),
    "resource": (("resource", "org:resource", "org_resource", "performer", "assignee"),),
}


def _normalize(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_").replace(".", "_")


def _example_call(constructor: str, columns: list[str]) -> str:
    return (
        f"    {constructor}(data, case=<case column>, activity=<activity column>, "
        "timestamp=<timestamp column or None>)"
    )


def infer_roles(
    columns: Iterable[str],
    /,
    *,
    case: RoleArg = AUTO,
    activity: RoleArg = AUTO,
    timestamp: OptionalRoleArg = AUTO,
    start_timestamp: OptionalRoleArg = AUTO,
    resource: OptionalRoleArg = AUTO,
    constructor: str = "EventLog.from_columns",
) -> Roles:
    """Resolve roles against column names, inferring those left as :data:`AUTO`.

    A role given as a column name is checked to exist. A role given as ``None`` is absent.
    A role left as ``AUTO`` is inferred from well-known column names such as ``case_id``,
    ``case:concept:name``, ``session_id``, ``activity``, ``concept:name``, ``event_name``,
    ``timestamp``, ``time:timestamp``, ``ts``, ``org:resource`` (case-insensitive). Optional
    roles that cannot be inferred are simply absent; ``case`` and ``activity`` must resolve.

    Raises
    ------
    SchemaError
        If a named column does not exist, a required role cannot be inferred, or
        several columns are equally plausible for one role.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.infer_roles(["case:concept:name", "concept:name", "time:timestamp", "cost"])
    Roles(case='case:concept:name', activity='concept:name', timestamp='time:timestamp', \
start_timestamp=None, resource=None)
    >>> ia.infer_roles(["id", "what"], case="id", activity="what").timestamp is None
    True
    """
    names = list(columns)
    given = {
        "case": case,
        "activity": activity,
        "timestamp": timestamp,
        "start_timestamp": start_timestamp,
        "resource": resource,
    }
    resolved: dict[str, str | None] = {}
    for role, value in given.items():
        if value is AUTO:
            continue
        if value is None:
            if role in ("case", "activity"):
                raise SchemaError(f"the {role!r} role is required: pass {role}=<column name>")
            resolved[role] = None
        elif value not in names:
            raise SchemaError(f"{role}={value!r} is not a column. Available columns: {names}")
        else:
            resolved[role] = value
    taken = {c for c in resolved.values() if c is not None}
    normalized = {name: _normalize(name) for name in names}
    for role in ROLE_NAMES:
        if role in resolved:
            continue
        match: str | None = None
        for tier in _ALIASES[role]:
            hits = [n for n, norm in normalized.items() if norm in tier and n not in taken]
            if len(hits) > 1:
                raise SchemaError(
                    f"Cannot infer the {role!r} role: columns {hits} are equally plausible. "
                    f"Say which one you mean, for example:\n"
                    f"    {constructor}(data, {role}={hits[0]!r}, ...)"
                )
            if hits:
                match = hits[0]
                break
        if match is None and role in ("case", "activity"):
            raise SchemaError(
                f"Cannot infer the {role!r} role from the columns {names}. "
                f"Name the columns explicitly, for example:\n{_example_call(constructor, names)}"
            )
        resolved[role] = match
        if match is not None:
            taken.add(match)
    if resolved.get("start_timestamp") is not None and resolved.get("timestamp") is None:
        if given["start_timestamp"] is AUTO:
            resolved["start_timestamp"] = None
        else:
            raise SchemaError("a 'start_timestamp' role needs a 'timestamp' role as well")
    return Roles(**resolved)  # type: ignore[arg-type]
