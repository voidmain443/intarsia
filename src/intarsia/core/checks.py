"""Shared checks of user input against a log: names that do not occur in it.

One rule for the whole library (see ``docs/dev/architecture.md``):

* An activity name that does not occur in the log is **not an error**: a pipeline runs on
  many logs and on the arms of an experiment, where an activity may legitimately be
  absent from one part. The function carries on and treats the name as "no match".
* It is **not silent** either, because the usual cause is a typo and a funnel of zeros
  looks like a finding. The function calls :func:`warn_missing_activities`, which emits
  one :class:`MissingActivityWarning` naming the unknown activities and their closest
  existing spellings.
* A caller that has already checked the names against the whole data (an experiment
  evaluating its arms, a grid) wraps the per-part calls in
  :func:`ignore_missing_activities`.
* Functions for which an absent activity makes the call meaningless keep raising.
"""

from __future__ import annotations

import contextlib
import contextvars
import difflib
import os
import sys
import warnings
from collections.abc import Iterable, Iterator
from typing import Any

from intarsia.core._text import pluralize
from intarsia.core.errors import PieceError

__all__ = ["MissingActivityWarning", "ignore_missing_activities", "warn_missing_activities"]

_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep
_SILENCED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "intarsia_ignore_missing_activities", default=False
)


class MissingActivityWarning(UserWarning):
    """An activity name given to a function does not occur in the log.

    The function went on and treated the name as "no match" (zero counts, an empty
    selection), which is right when the activity is legitimately absent and wrong when
    the name is misspelled. The message shows the closest existing names.

    Examples
    --------
    Turn the warning into an error while developing an analysis, or switch it off:

    >>> import warnings
    >>> import intarsia as ia
    >>> warnings.simplefilter("error", ia.MissingActivityWarning)  # doctest: +SKIP
    >>> warnings.simplefilter("ignore", ia.MissingActivityWarning)  # doctest: +SKIP
    """


def _user_stacklevel() -> int:
    """Stack level, for ``warnings.warn``, of the first frame outside the intarsia package."""
    level = 1  # the frame that calls warnings.warn (inside warn_missing_activities)
    frame = sys._getframe(1)
    while frame is not None and frame.f_code.co_filename.startswith(_PACKAGE_DIR):
        frame = frame.f_back  # type: ignore[assignment]
        level += 1
    return level


def _known_activities(source: Any) -> tuple[str, ...]:
    activities = getattr(source, "activities", None)
    if activities is None:
        if isinstance(source, str):
            raise PieceError("expected a log, a model or an iterable of activity names, got a str")
        activities = source
    return tuple(activities)


def warn_missing_activities(
    source: Any,
    names: str | Iterable[str | None] | None,
    /,
    *,
    where: str | None = None,
    what: str = "activity",
) -> tuple[str, ...]:
    """Warn if some of ``names`` are not activities of ``source``; return those names.

    Call it once per public function, with everything the user named, before computing.
    It never raises and never changes the result: the caller treats unknown names as
    "no match" exactly as before.

    Parameters
    ----------
    source
        What the names are checked against: an :class:`~intarsia.core.EventLog`, any object
        with an ``activities`` attribute (a ``DFG``, a ``ProcessTree``...), or an
        iterable of the known names.
    names
        The name or names the user gave. ``None`` (an option left unset) is skipped, and
        so are duplicates.
    where
        The function the user called, for the message: ``"funnel()"``.
    what
        The kind of name, when it is not an activity: ``"resource"``.

    Returns
    -------
    tuple of str
        The unknown names, in the order given (empty if all are known). Returned even
        when the warning is suppressed.

    Warns
    -----
    MissingActivityWarning
        Once per call, listing every unknown name with its closest known names, unless
        the call happens inside :func:`ignore_missing_activities`. Never for a source
        without any activity (an empty log): there is nothing to compare a name with,
        so a correctly spelled name must not be reported once a filter upstream has
        left no case. The names are still returned.

    Examples
    --------
    >>> import warnings
    >>> import intarsia as ia
    >>> log = ia.datasets.request_handling()
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     ia.warn_missing_activities(log, ["decide", "decdie"], where="funnel()")
    ('decdie',)
    >>> print(caught[0].message)
    funnel(): activity 'decdie' does not occur in this log and is treated as no match. \
Did you mean 'decide'? If it is absent on purpose, silence this with \
warnings.simplefilter("ignore", ia.MissingActivityWarning) or run the call inside \
`with ia.ignore_missing_activities():`.
    >>> with ia.ignore_missing_activities():
    ...     ia.warn_missing_activities(log, "decdie")
    ('decdie',)
    """
    if names is None:
        return ()
    wanted = (names,) if isinstance(names, str) else tuple(names)
    known = _known_activities(source)
    known_set = set(known)
    unknown = tuple(dict.fromkeys(n for n in wanted if n is not None and n not in known_set))
    if not unknown or _SILENCED.get():
        return unknown
    if not known:
        # Nothing to compare with: an empty log (a filter upstream left no case) or an
        # empty model gives no ground to call a name misspelled. The names are still
        # returned, since none of them occurs.
        return unknown
    labels = [str(k) for k in known]
    guesses: list[str] = []
    for name in unknown:
        close = difflib.get_close_matches(str(name), labels, n=2, cutoff=0.6)
        if close:
            guesses.extend(c for c in close if c not in guesses)
    listed = ", ".join(repr(n) for n in unknown[:5]) + (
        f" and {len(unknown) - 5} more" if len(unknown) > 5 else ""
    )
    plural = len(unknown) > 1
    noun = pluralize(what) if plural else what
    verb = "do" if plural else "does"
    target = "this log" if hasattr(source, "n_cases") else "the known names"
    if guesses:
        hint = " Did you mean " + " or ".join(repr(g) for g in guesses[:3]) + "?"
    elif known:
        shown = ", ".join(repr(k) for k in labels[:8]) + (", ..." if len(labels) > 8 else "")
        hint = f" Known: {shown}."
    else:
        hint = ""
    prefix = f"{where}: " if where else ""
    message = (
        f"{prefix}{noun} {listed} {verb} not occur in {target} and "
        f"{'are' if plural else 'is'} treated as no match.{hint} If "
        f"{'they are' if plural else 'it is'} absent on purpose, silence this with "
        'warnings.simplefilter("ignore", ia.MissingActivityWarning) or run the call inside '
        "`with ia.ignore_missing_activities():`."
    )
    warnings.warn(message, MissingActivityWarning, stacklevel=_user_stacklevel())
    return unknown


@contextlib.contextmanager
def ignore_missing_activities() -> Iterator[None]:
    """Suppress :class:`MissingActivityWarning` inside the ``with`` block.

    For code that applies one analysis to several parts of the data (the arms of an
    experiment, the cells of a grid, the logs of a split) after checking the names
    against the whole: an activity missing from one part is then expected.

    Unlike ``warnings.catch_warnings`` this is safe with threads and ``asyncio``: it
    affects only the current context. A worker process or a thread started inside the
    block does not inherit it; enter the block again in the worker.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.datasets.request_handling()
    >>> ia.warn_missing_activities(log, ["decide", "pay compensation"], where="my_metric()")
    ()
    >>> with ia.ignore_missing_activities():
    ...     for part in log.split_by("channel").values():
    ...         _ = ia.warn_missing_activities(part, ["pay compensation"])
    """
    token = _SILENCED.set(True)
    try:
        yield
    finally:
        _SILENCED.reset(token)
