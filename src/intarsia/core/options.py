"""Checks of option values, with one wording for the whole library.

An option whose value has the right type but is not allowed raises
:class:`~intarsia.core.errors.OptionError` (a ``ValueError``); an option of the wrong type
raises :class:`~intarsia.core.errors.PieceError` (a ``TypeError``). The helpers here build
the message so that it always names the option, says what is allowed and shows the value:

    option `noise` must be between 0 and 1, got 2
"""

from __future__ import annotations

import difflib
import math
from collections.abc import Iterable
from typing import Any

import numpy as np

from intarsia.core.errors import OptionError, PieceError

__all__ = ["check_choice", "check_range", "option_error"]


def option_error(
    name: str, value: Any, expected: str, /, *, where: str | None = None
) -> OptionError:
    """Build the :class:`OptionError` for option ``name`` holding the disallowed ``value``.

    Returns the error; ``raise`` it yourself, so that type checkers see the function end.

    Parameters
    ----------
    name
        The option as the user writes it (``"noise"``).
    value
        What was given; shown with ``repr``.
    expected
        What is allowed, completing the sentence "must be ..." (``"between 0 and 1"``).
    where
        The function, as in ``"inductive()"``; put in front of the message.

    Examples
    --------
    >>> from intarsia.core import option_error
    >>> print(option_error("noise", 2, "between 0 and 1", where="inductive()"))
    inductive(): option `noise` must be between 0 and 1, got 2
    >>> raise option_error("k", 0, "at least 1")
    Traceback (most recent call last):
        ...
    intarsia.core.errors.OptionError: option `k` must be at least 1, got 0
    """
    prefix = f"{where}: " if where else ""
    shown = repr(value)
    if len(shown) > 80:
        shown = shown[:77] + "..."
    return OptionError(f"{prefix}option `{name}` must be {expected}, got {shown}")


def check_choice(
    value: Any, choices: Iterable[Any], name: str, /, *, where: str | None = None
) -> None:
    """Raise :class:`OptionError` unless ``value`` is one of ``choices``.

    A misspelled string gets a suggestion.

    Examples
    --------
    >>> from intarsia.core import check_choice
    >>> check_choice("mean", ("mean", "median"), "metric")
    >>> check_choice("medain", ("mean", "median"), "metric", where="bottlenecks()")
    Traceback (most recent call last):
        ...
    intarsia.core.errors.OptionError: bottlenecks(): option `metric` must be one of 'mean', \
'median', got 'medain'. Did you mean 'median'?
    """
    options = list(choices)
    try:
        if any(value is option or value == option for option in options):
            return
    except (TypeError, ValueError):  # a value that cannot be compared (an array)
        pass
    error = option_error(name, value, "one of " + ", ".join(map(repr, options)), where=where)
    if isinstance(value, str):
        close = difflib.get_close_matches(value, [o for o in options if isinstance(o, str)], n=1)
        if close:
            error = OptionError(f"{error}. Did you mean {close[0]!r}?")
    raise error


def check_range(
    value: Any,
    name: str,
    /,
    *,
    low: float | None = None,
    high: float | None = None,
    low_open: bool = False,
    high_open: bool = False,
    integer: bool = False,
    where: str | None = None,
) -> None:
    """Raise unless ``value`` is a number between ``low`` and ``high``.

    Parameters
    ----------
    value, name
        The option's value and its name.
    low, high
        The bounds, inclusive unless ``low_open`` / ``high_open``; ``None`` is unbounded.
    integer
        Require a whole number (``int`` or a NumPy integer; ``True`` is not a number).
    where
        The function, as in ``"inductive()"``; put in front of the message.

    Raises
    ------
    PieceError
        If ``value`` is not a number at all (wrong type).
    OptionError
        If it is a number outside the range, or ``nan``.

    Examples
    --------
    >>> from intarsia.core import check_range
    >>> check_range(0.2, "noise", low=0, high=1)
    >>> check_range(2, "noise", low=0, high=1, where="inductive()")
    Traceback (most recent call last):
        ...
    intarsia.core.errors.OptionError: inductive(): option `noise` must be between 0 and 1, got 2
    >>> check_range(0, "k", low=1, integer=True)
    Traceback (most recent call last):
        ...
    intarsia.core.errors.OptionError: option `k` must be an integer of at least 1, got 0
    """
    kinds: tuple[type, ...] = (
        (int, np.integer) if integer else (int, float, np.integer, np.floating)
    )
    noun = "an integer" if integer else "a number"
    if isinstance(value, bool | np.bool_) or not isinstance(value, kinds):
        prefix = f"{where}: " if where else ""
        raise PieceError(
            f"{prefix}option `{name}` must be {noun}, got {type(value).__name__} {value!r}"
        )
    if low is not None and high is not None:
        if low_open or high_open:
            left = "above" if low_open else "at least"
            right = "below" if high_open else "at most"
            expected = f"{left} {low:g} and {right} {high:g}"
        else:
            expected = f"between {low:g} and {high:g}"
    elif low is not None:
        expected = f"{'above' if low_open else 'at least'} {low:g}"
    elif high is not None:
        expected = f"{'below' if high_open else 'at most'} {high:g}"
    else:
        expected = "finite"
    if integer:
        expected = "an integer" if expected == "finite" else f"an integer of {expected}"
        if low is not None and high is not None and not (low_open or high_open):
            expected = f"an integer between {low:g} and {high:g}"
    number = float(value)  # type: ignore[arg-type]  # a number: checked above
    inside = (
        not math.isnan(number)
        and (low is None or (number > low if low_open else number >= low))
        and (high is None or (number < high if high_open else number <= high))
        and (low is not None or high is not None or math.isfinite(number))
    )
    if not inside:
        raise option_error(name, value, expected, where=where)
