"""Root pytest configuration (shared file: do not edit from module work).

Applies to the doctests collected from ``src/intarsia`` as well as to ``tests/``.

A text file opened without ``encoding=`` is read as cp1252 on Windows and as UTF-8 elsewhere, so
such a mistake would fail on Windows only. Python reports it on every platform when it starts
with ``PYTHONWARNDEFAULTENCODING=1``, and warnings are errors here. This file sets the variable
for the workers of ``pytest -n``. Without ``-n``, set it yourself to get the check. Programs that
tests start do not inherit it.
"""

from __future__ import annotations

import doctest
import os
import sys
import warnings
from collections.abc import Generator
from typing import Any

import numpy as np
import pytest

# The optional packages of the extras in pyproject.toml (top-level module names).
OPTIONAL_PACKAGES = frozenset({"matplotlib", "pandas", "polars", "pyarrow", "duckdb"})

ENCODING_CHECK = "PYTHONWARNDEFAULTENCODING"

# Modules of this project, and the examples of the documentation: only they are checked.
OURS = r"(intarsia|tests|test_\w+|conftest|__main__)(\.|$)"
ENCODING_FILTERS = (("ignore", ""), ("error", OURS))  # action, module; the last match counts


def _protect_font_list() -> None:
    """Keep the encoding check away from matplotlib's list of installed fonts.

    matplotlib opens that file, in the cache folder of the user, without an encoding. Where the
    warning is an error, writing stops after the file was emptied. That can happen at the first
    import of ``font_manager``, so it is imported here, before any test can change the filters,
    and later when matplotlib misses a font file and writes a new list, hence the wrapper.

    Any other warning during this import stays what pyproject.toml makes of it, an error: pytest
    applies those filters while it loads this file. So the suite still notices a matplotlib, or
    a package that it needs, that no longer imports cleanly.
    """
    with warnings.catch_warnings():
        for action, module in ENCODING_FILTERS:
            warnings.filterwarnings(action, "", EncodingWarning, module)
        try:
            from matplotlib import font_manager
        except ImportError:  # the tests run without matplotlib too
            return
    write = font_manager.json_dump

    def json_dump(*args: Any, **kwargs: Any) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", EncodingWarning)
            write(*args, **kwargs)

    font_manager.json_dump = json_dump


if sys.flags.warn_default_encoding:
    _protect_font_list()


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    # This process has read the variable; the programs that tests start shall not.
    os.environ.pop(ENCODING_CHECK, None)
    # Other packages open files without an encoding too, and what they do is not for us to
    # fix. Both ways are needed: pytest reads its option anew for each test, but other plugins
    # may import such a package right after this function.
    for action, module in ENCODING_FILTERS:
        config.addinivalue_line("filterwarnings", f"{action}::EncodingWarning:{module}")
        warnings.filterwarnings(action, "", EncodingWarning, module)


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_setupnodes() -> None:
    """Let the workers of ``pytest -n`` start with the check. This process runs no tests."""
    os.environ[ENCODING_CHECK] = "1"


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
