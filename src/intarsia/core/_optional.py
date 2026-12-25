"""Lazy imports of optional third-party packages."""

from __future__ import annotations

import importlib
from types import ModuleType

from intarsia.core.errors import OptionalDependencyError

__all__ = ["import_optional"]

# top-level module -> intarsia extra that installs it
_EXTRAS: dict[str, str] = {
    "matplotlib": "plot",
    "pandas": "pandas",
    "polars": "polars",
    "pyarrow": "arrow",
    "duckdb": "duckdb",
}


def import_optional(module: str, /, *, extra: str | None = None, purpose: str = "") -> ModuleType:
    """Import an optional dependency, or explain how to install it.

    This is the only way library code may import anything other than NumPy and the
    standard library. Call it *inside* the function that needs the package, never at
    module import time.

    Parameters
    ----------
    module
        Dotted module name, e.g. ``"pandas"`` or ``"matplotlib.pyplot"``.
    extra
        The intarsia extra that provides the package. Inferred for the known optional
        dependencies (pandas, polars, pyarrow, duckdb, matplotlib).
    purpose
        Short description of what needs the package, used in the error message
        (e.g. ``"Table.to_pandas()"``).

    Returns
    -------
    module
        The imported module.

    Raises
    ------
    OptionalDependencyError
        If the package is not installed.

    Examples
    --------
    >>> from intarsia.core import import_optional
    >>> import_optional("not_a_real_package", purpose="the demo")
    Traceback (most recent call last):
        ...
    intarsia.core.errors.OptionalDependencyError: the demo needs the optional package \
'not_a_real_package', which is not installed. Install it with: pip install not_a_real_package
    """
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        top = module.partition(".")[0]
        if exc.name is not None and exc.name.partition(".")[0] != top:
            raise  # the package exists but one of *its* imports is broken
        extra = extra or _EXTRAS.get(top)
        hint = f'pip install "intarsia[{extra}]"' if extra else f"pip install {top}"
        what = purpose or "This feature"
        raise OptionalDependencyError(
            f"{what} needs the optional package {top!r}, which is not installed. "
            f"Install it with: {hint}",
            name=top,  # like the ImportError it wraps: `error.name` is the missing package
        ) from exc
