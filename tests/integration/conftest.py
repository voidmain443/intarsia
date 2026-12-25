"""Shared pieces of the integration suite: the logs every end-to-end test runs on."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable, Generator, Iterator
from typing import Any

import pytest

import intarsia as ia

OPTIONAL = ("matplotlib", "pandas", "polars", "pyarrow", "duckdb", "scipy")
#: The optional packages that this environment lacks (none in the development environment).
ABSENT = tuple(name for name in OPTIONAL if importlib.util.find_spec(name) is None)

if "matplotlib" not in ABSENT:
    import matplotlib

    matplotlib.use("Agg")


def _skip_what_needs_an_absent_package() -> Generator[None, Any, Any]:
    """Skip a test that ends in ``OptionalDependencyError``, but only where a package is absent.

    The library has to work with NumPy alone, and so has this suite: a file that cannot do
    anything without a package says so with ``pytest.importorskip`` at its top; a test that
    reaches an optional feature somewhere on its way is skipped here. Where every optional
    package is installed the error is never swallowed.
    """
    try:
        return (yield)
    except ia.OptionalDependencyError as error:
        if not ABSENT:
            raise
        pytest.skip(f"needs an optional package: {error}")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item: pytest.Item) -> Generator[None, Any, Any]:
    return (yield from _skip_what_needs_an_absent_package())


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, Any, Any]:
    return (yield from _skip_what_needs_an_absent_package())


SIMPLE = ("L1", "L2", "L3", "L4", "L5")
GENERATED = (
    "order_to_cash",
    "purchase_to_pay",
    "loan_application",
    "support_tickets",
    "web_shop",
    "ab_test_example",
)
DATASETS = (*SIMPLE, "request_handling", *GENERATED)


def load_dataset(name: str, n_cases: int = 150) -> ia.EventLog:
    """A built-in log by name; generated ones are kept small so the suite stays fast."""
    if name in SIMPLE:
        return ia.datasets.simple(name)
    if name == "request_handling":
        return ia.datasets.request_handling()
    maker: Callable[..., ia.EventLog] = getattr(ia.datasets, name)
    return maker(n_cases=n_cases)


@pytest.fixture(params=DATASETS)
def dataset(request: pytest.FixtureRequest) -> ia.EventLog:
    """Every built-in dataset in turn."""
    return load_dataset(request.param)


@pytest.fixture
def requests_log() -> ia.EventLog:
    return ia.datasets.request_handling()


@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    """No test leaves matplotlib figures behind."""
    yield
    if "matplotlib" not in ABSENT:
        import matplotlib.pyplot as plt

        plt.close("all")
