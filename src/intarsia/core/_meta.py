"""Free-form, immutable, JSON-serializable metadata, as carried by ``Table`` and ``DFG``.

``meta`` says things about an object that its values cannot hold (where it came from,
which two arms a table of differences compares). It is never part of equality.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np

from intarsia.core.errors import IntarsiaError, SchemaError

__all__ = ["freeze_meta", "thaw_meta"]


def freeze_meta(value: Any, where: str = "meta", error: type[IntarsiaError] = SchemaError) -> Any:
    """Deep-copy a JSON-like value into immutable containers (mappingproxy, tuple).

    Allowed are ``None``, ``bool``, ``int``, finite ``float``, ``str``, and lists (tuples)
    and str-keyed dicts of those; NumPy scalars become Python scalars. Anything else
    raises ``error`` with a message that starts with ``where``.

    Examples
    --------
    >>> from intarsia.core._meta import freeze_meta, thaw_meta
    >>> frozen = freeze_meta({"arms": ["control", "treatment"], "alpha": 0.05})
    >>> frozen["arms"], thaw_meta(frozen)
    (('control', 'treatment'), {'arms': ['control', 'treatment'], 'alpha': 0.05})
    """
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, str | bool | int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise error(f"{where}: {value!r} is not JSON-serializable; use None")
        return value
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise error(f"{where}: keys must be str, got {key!r}")
            out[key] = freeze_meta(item, f"{where}[{key!r}]", error)
        return MappingProxyType(out)
    if isinstance(value, list | tuple):
        return tuple(freeze_meta(item, f"{where}[{i}]", error) for i, item in enumerate(value))
    raise error(
        f"{where}: {type(value).__name__} value {value!r} is not JSON-serializable; meta "
        "holds None, bool, int, float, str, and lists and str-keyed dicts of those"
    )


def thaw_meta(value: Any) -> Any:
    """Inverse of :func:`freeze_meta`: plain dicts and lists, ready for ``json.dumps``."""
    if isinstance(value, Mapping):
        return {key: thaw_meta(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw_meta(item) for item in value]
    return value
