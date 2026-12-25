"""Helpers shared by the filters (internal)."""

from __future__ import annotations

from typing import TypeVar

from intarsia.core import OptionError

__all__ = ["keep_or_drop"]

V = TypeVar("V")


def keep_or_drop(name: str, keep: V | None, drop: V | None) -> tuple[V, bool]:
    """Return the given option and whether it was ``keep``; exactly one must be given."""
    if keep is not None and drop is None:
        return keep, True
    if drop is not None and keep is None:
        return drop, False
    raise OptionError(f"{name}() needs exactly one of keep=... or drop=...")
