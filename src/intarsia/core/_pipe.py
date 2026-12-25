"""``Pipeable``: lets a subject stand on the left of ``|`` before any callable."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

__all__ = ["Pipeable"]

_S = TypeVar("_S", bound="Pipeable")
_R = TypeVar("_R")


class Pipeable:
    """Mixin for subjects of pieces: ``subject | f`` is ``f(subject)`` for any callable.

    A :class:`~intarsia.core.Piece` on the right of ``|`` already applies itself to whatever
    stands on the left. This mixin makes the other cases work the same way, as they do
    inside a pipeline: a plain function, a lambda, a class, or a piece factory used
    without parentheses.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc*2, ab")
    >>> log | len
    3
    >>> (log | ia.DFG.from_log | (lambda dfg: dfg.n_edges))
    2
    >>> log | 3
    Traceback (most recent call last):
        ...
    TypeError: unsupported operand type(s) for |: 'EventLog' and 'int'
    """

    __slots__ = ()
    __array_ufunc__ = None  # keep NumPy from broadcasting `array | subject`

    def __or__(self: _S, other: Callable[[_S], _R]) -> _R:
        if callable(other):
            return other(self)
        return NotImplemented
