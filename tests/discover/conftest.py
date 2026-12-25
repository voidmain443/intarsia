"""Fixtures shared by the discovery tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture(scope="session")
def oracle() -> ModuleType:
    """Independent reference semantics of process trees (``_oracle.py``)."""
    path = Path(__file__).with_name("_oracle.py")
    spec = importlib.util.spec_from_file_location("intarsia_tests_tree_oracle", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
