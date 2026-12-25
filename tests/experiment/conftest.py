"""SciPy as an oracle: tests that ask for it are skipped where it is not installed."""

from __future__ import annotations

from typing import Any

import pytest


@pytest.fixture(scope="session")
def ss() -> Any:
    return pytest.importorskip("scipy.stats")


@pytest.fixture(scope="session")
def sp() -> Any:
    return pytest.importorskip("scipy.special")
