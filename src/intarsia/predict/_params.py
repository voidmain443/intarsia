"""Shared behavior of encoders and models: parameters, copies, fitted state (internal)."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import MISSING, dataclass, field, fields
from typing import Any, Self

import numpy as np

from intarsia.core import PieceError, check_range

__all__ = ["Configured", "check_int", "freeze"]


def freeze(value: Any) -> Any:
    """Make the arrays of a fitted state read-only."""
    if isinstance(value, np.ndarray):
        value.flags.writeable = False
    elif isinstance(value, tuple | list):
        for item in value:
            freeze(item)
    return value


def check_int(value: Any, name: str, *, minimum: int = 1, optional: bool = False) -> None:
    """Raise unless ``value`` is an int of at least ``minimum`` (or ``None`` if optional)."""
    if not (optional and value is None):
        check_range(value, name, low=minimum, integer=True)


@dataclass(frozen=True, eq=False, repr=False)
class Configured:
    """An immutable value made of parameters and, after ``fit``, a fitted state.

    ``fit`` never changes the object; it returns a fitted copy.
    """

    _state: Mapping[str, Any] | None = field(default=None, init=False, repr=False)

    @property
    def is_fitted(self) -> bool:
        """Whether this object came out of ``fit``."""
        return self._state is not None

    def get_params(self, *, defaults: bool = False) -> dict[str, Any]:
        """Return the parameters that differ from their defaults, or all of them.

        Parameters of a nested encoder also appear, as ``"encoder.<parameter>"``.
        """
        out: dict[str, Any] = {}
        for f in fields(self):
            if not f.init:
                continue
            value = getattr(self, f.name)
            default = f.default_factory() if f.default_factory is not MISSING else f.default
            if defaults or f.default is MISSING or not _same(value, default):
                out[f.name] = value
                if isinstance(value, Configured):
                    nested = value.get_params(defaults=defaults)
                    out.update({f"{f.name}.{k}": v for k, v in nested.items()})
        return out

    def with_params(self, params: Mapping[str, Any] | None = None, /, **kwargs: Any) -> Self:
        """Return an **unfitted** copy with some parameters changed.

        Accepts the keys of :meth:`get_params`, including ``"encoder.<parameter>"``.
        """
        own = {f.name: getattr(self, f.name) for f in fields(self) if f.init}
        nested: dict[str, dict[str, Any]] = {}
        for key, value in {**(params or {}), **kwargs}.items():
            head, dot, tail = key.partition(".")
            if head not in own:
                raise PieceError(
                    f"{type(self).__name__} has no parameter {key!r}; it has {', '.join(own)}"
                )
            if dot:
                nested.setdefault(head, {})[tail] = value
            else:
                own[head] = value
        for head, changes in nested.items():
            if not isinstance(own[head], Configured):
                raise PieceError(
                    f"cannot set {[f'{head}.{k}' for k in changes]}: {head} is {own[head]!r}, "
                    "which has no parameters of its own"
                )
            own[head] = own[head].with_params(changes)
        return type(self)(**own)

    def _fitted(self, **state: Any) -> Self:
        out = copy.copy(self)
        object.__setattr__(out, "_state", {k: freeze(v) for k, v in state.items()})
        return out

    def _need(self) -> Mapping[str, Any]:
        if self._state is None:
            raise PieceError(
                f"{self!r} is not fitted. fit() returns a fitted copy and leaves the original "
                "alone, so keep its result: `fitted = x.fit(log)`"
            )
        return self._state

    def __repr__(self) -> str:
        params = self.get_params()
        shown = []
        for f in fields(self):
            if f.init and f.name in params:
                value = params[f.name]
                if isinstance(value, tuple) and len(value) == 1:
                    value = value[0]  # options that take several names also take one
                shown.append(repr(value) if f.default is MISSING else f"{f.name}={value!r}")
        return f"{type(self).__name__}({', '.join(shown)})"

    def __eq__(self, other: object) -> bool:
        """Equal parameters and equal fitted state."""
        if type(self) is not type(other) or not isinstance(other, Configured):
            return NotImplemented
        mine = {f.name: getattr(self, f.name) for f in fields(self)}
        return _same(mine, {f.name: getattr(other, f.name) for f in fields(other)})

    def __hash__(self) -> int:
        return hash((type(self).__name__, repr(self), self.is_fitted))


def _same(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray):
            return False
        return a.dtype == b.dtype and bool(np.array_equal(a, b, equal_nan=a.dtype.kind == "f"))
    numbers = (int, float, np.integer, np.floating)
    if isinstance(a, numbers) and isinstance(b, numbers):
        return isinstance(a, bool) is isinstance(b, bool) and bool(a == b or (a != a and b != b))
    if type(a) is not type(b):
        return False
    if isinstance(a, tuple | list):
        return len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, Mapping):
        return a.keys() == b.keys() and all(_same(v, b[k]) for k, v in a.items())
    return bool(a == b)
