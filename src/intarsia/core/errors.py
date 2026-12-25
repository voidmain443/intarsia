"""The intarsia error hierarchy.

Every error raised on purpose by the library derives from :class:`IntarsiaError`, so
``except ia.IntarsiaError`` catches all of them. Each class also derives from the built-in
exception a Python programmer would expect (``ValueError``, ``KeyError``, ``ImportError``,
``TypeError``), so idiomatic ``except ValueError`` code keeps working.

Error messages are part of the user interface: say what went wrong, show the offending
values, and show the call that fixes it.
"""

from __future__ import annotations

__all__ = [
    "ColumnNotFoundError",
    "EmptyLogError",
    "FeatureNotAvailableError",
    "IntarsiaError",
    "MissingRoleError",
    "MissingValueError",
    "ModelError",
    "OptionError",
    "OptionalDependencyError",
    "ParseError",
    "PieceError",
    "SchemaError",
    "SearchBudgetError",
]


class IntarsiaError(Exception):
    """Base class of every error raised deliberately by intarsia."""


class SchemaError(IntarsiaError, ValueError):
    """The shape of the data does not fit what was asked.

    Raised for unknown or ambiguous roles, columns of unequal length, clashing column
    names, values that cannot be parsed as timestamps, and similar problems.
    """


class ColumnNotFoundError(SchemaError, KeyError):
    """A column or case attribute name does not exist."""

    def __str__(self) -> str:
        # KeyError.__str__ shows repr(args[0]); show the plain message instead.
        return str(self.args[0]) if self.args else ""


class MissingRoleError(SchemaError):
    """An operation needs a role (for example ``timestamp``) the log does not have."""


class MissingValueError(SchemaError):
    """Missing case, activity or timestamp values were found under ``missing="error"``."""


class EmptyLogError(IntarsiaError, ValueError):
    """An operation that needs at least one case or event received an empty log."""


class OptionalDependencyError(IntarsiaError, ImportError):
    """An optional third-party package is needed but not installed."""


class FeatureNotAvailableError(IntarsiaError, AttributeError, NotImplementedError):
    """A part of intarsia that is declared but not shipped in this build was requested."""


class PieceError(IntarsiaError, TypeError):
    """A piece was defined, parameterized or applied incorrectly.

    Also the error for an argument of the wrong *type* anywhere in the library (a list
    where a log is expected, a ``bool`` where a duration is expected): the ``TypeError``
    of intarsia. A value of the right type that is not allowed is an :class:`OptionError`.
    """


class OptionError(IntarsiaError, ValueError):
    """An option was given a value that is not allowed.

    The value has the right type but is out of range (``noise=2`` where a share between
    0 and 1 is expected), is not one of the choices (``method="fastest"``), or
    contradicts another option (both ``n=`` and ``frac=``). The message names the option,
    says what is allowed and shows what was given. Data that does not fit (a missing
    column, an unparsable timestamp) is a :class:`SchemaError` instead.

    Build the message with :func:`intarsia.core.option_error`, or let
    :func:`intarsia.core.check_choice` and :func:`intarsia.core.check_range` raise it.

    Examples
    --------
    >>> import intarsia as ia
    >>> try:
    ...     ia.datasets.request_handling().sample(frac=7)
    ... except ia.OptionError as error:
    ...     print(type(error).__name__, isinstance(error, ValueError))
    OptionError True
    """


class ModelError(IntarsiaError, ValueError):
    """A process model is malformed or was used against its semantics."""


class ParseError(IntarsiaError, ValueError):
    """A text notation (toy log, process tree, duration) could not be parsed."""


class SearchBudgetError(IntarsiaError, RuntimeError):
    """The computation was stopped because it exceeded the budget you allowed.

    Searches and enumerations whose cost can explode (alignments, state spaces, the
    language of a process tree) take a budget: a number of states, a time, a size. When
    the budget runs out they stop with this error instead of running on or returning a
    partial answer. Raise the budget, or simplify the input.

    The input is not wrong and neither is the library: catch this error where a fallback
    exists (a cheaper method, a sample of the log).
    """
