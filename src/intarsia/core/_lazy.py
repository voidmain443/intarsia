"""Late binding to parts of intarsia that live in other subpackages (internal)."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

from intarsia.core.errors import FeatureNotAvailableError

__all__ = ["resolve_feature"]


def resolve_feature(module: str, name: str, /, *, purpose: str) -> Callable[..., Any]:
    """Return ``module.name``, or raise a clear error when it is not shipped yet.

    Core classes use this to delegate to subpackages built on top of them (for example
    ``EventLog.to_pandas`` -> ``intarsia.interop.to_pandas``) without importing them eagerly.

    Raises
    ------
    FeatureNotAvailableError
        If the module or the function does not exist in this build.

    Examples
    --------
    >>> from intarsia.core import resolve_feature
    >>> resolve_feature("intarsia.core", "count_noun", purpose="demo()")(2, "case")
    '2 cases'
    >>> resolve_feature("intarsia.nowhere", "f", purpose="demo()")
    Traceback (most recent call last):
        ...
    intarsia.core.errors.FeatureNotAvailableError: demo() needs intarsia.nowhere.f(), but the \
    module 'intarsia.nowhere' is not part of this build of intarsia yet.
    """
    try:
        mod = importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name != module:
            raise  # the module exists but one of its own imports failed
        raise FeatureNotAvailableError(
            f"{purpose} needs {module}.{name}(), but the module {module!r} is not part of "
            "this build of intarsia yet."
        ) from None
    func = getattr(mod, name, None)
    if func is None:
        raise FeatureNotAvailableError(
            f"{purpose} needs {module}.{name}(), which is not part of this build of intarsia yet."
        )
    return func  # type: ignore[no-any-return]
