"""Root pytest configuration (shared file: do not edit from module work).

Applies to the doctests collected from ``src/intarsia`` as well as to ``tests/``.
"""

from __future__ import annotations

import doctest
import sys
from collections.abc import Generator
from typing import Any

import numpy as np
import pytest

# The optional packages of the extras in pyproject.toml (top-level module names).
OPTIONAL_PACKAGES = frozenset({"matplotlib", "pandas", "polars", "pyarrow", "duckdb"})


@pytest.fixture(autouse=True)
def _doctest_namespace(doctest_namespace: dict[str, object]) -> None:
    """Names available in every docstring example without an import."""
    doctest_namespace["np"] = np


@pytest.fixture(autouse=True)
def _font_warning_is_new() -> None:
    """Let every test meet the once-per-process warning about a missing font by itself.

    Otherwise the first test that draws such a character gets it, and which one that is
    depends on the order and on the pytest-xdist worker.
    """
    backend = sys.modules.get("intarsia.viz._mpl")
    if backend is not None and backend._warned:
        backend.clear_font_caches()


def missing_optional_package(error: BaseException | None) -> str | None:
    """Name of the optional package whose absence caused ``error``, else ``None``.

    That is the case for intarsia's ``OptionalDependencyError`` (raised by
    ``ia.import_optional``) and for a ``ModuleNotFoundError`` naming one of the optional
    packages of the extras, as raised by an example that imports the package itself. The
    cause chain is followed, so an error raised ``from`` such an import counts too. Any
    other error, including a missing module that is not an optional package, is not.
    """
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, ImportError):
            top = (error.name or "").partition(".")[0]
            if type(error).__name__ == "OptionalDependencyError":
                return top or "an optional package"
            if isinstance(error, ModuleNotFoundError) and top in OPTIONAL_PACKAGES:
                return top
        error = error.__cause__ or error.__context__
    return None


def _doctest_errors(failure: BaseException) -> list[BaseException | None]:
    """The exceptions behind a failed doctest item; ``None`` for a plain wrong output."""
    if isinstance(failure, doctest.UnexpectedException):
        return [failure.exc_info[1]]
    failures: Any = getattr(failure, "failures", None)  # pytest's MultipleDoctestFailures
    if isinstance(failures, list) and failures:
        return [
            f.exc_info[1] if isinstance(f, doctest.UnexpectedException) else None for f in failures
        ]
    return [None]


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, Any, Any]:
    """Skip a docstring example that needs an optional package which is not installed.

    The library runs on NumPy alone, and so must its doctests: an example of a chart or
    of a pandas conversion is skipped, with the name of the missing package, where that
    package is absent. Every other failure of an example stays a failure.
    """
    try:
        return (yield)
    except Exception as failure:
        if isinstance(item, pytest.DoctestItem):
            missing = [missing_optional_package(error) for error in _doctest_errors(failure)]
            if all(missing):
                names = ", ".join(sorted({name for name in missing if name}))
                pytest.skip(
                    f"this example needs the optional package {names}, which is not installed"
                )
        raise
