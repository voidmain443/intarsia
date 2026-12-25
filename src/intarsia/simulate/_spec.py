"""``by``: parameters that depend on case attributes."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core.errors import ModelError, OptionError, PieceError

__all__ = ["By", "by", "by_bins", "leaves", "map_leaves", "split"]

Lookup = Callable[[str], NDArray[Any]]
Index = NDArray[np.intp]


def as_mapping(value: Any, what: str, example: str) -> Mapping[Any, Any]:
    """``value`` if it is a mapping; otherwise a PieceError that says what to pass."""
    if isinstance(value, Mapping):
        return value
    shown = repr(value) if len(repr(value)) <= 40 else repr(value)[:37] + "..."
    raise PieceError(
        f"{what} must be a mapping such as {example}, got {type(value).__name__} {shown}"
    )


@dataclass(frozen=True, slots=True, repr=False)
class By:
    """A parameter whose value depends on a case attribute.

    Wherever a :class:`~intarsia.simulate.Process` takes a probability, a duration or an
    attribute distribution, it also takes a ``By``: the value is then looked up per case.
    Build with :func:`by` (one value per attribute value) or :func:`by_bins` (one value
    per numeric range). The values may themselves be ``By`` objects.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> p = sim.by("device", mobile=0.2, desktop=0.5)
    >>> p
    by('device', {'mobile': 0.2, 'desktop': 0.5})
    >>> p.attribute
    'device'
    """

    attribute: str
    cases: tuple[tuple[Any, Any], ...]
    default: Any = None
    has_default: bool = False
    edges: tuple[float, ...] | None = None

    def groups(self, values: NDArray[Any], /) -> list[tuple[NDArray[np.bool_], Any]]:
        """Split per-case attribute values into ``(mask, value for those cases)`` pairs."""
        if self.edges is not None:
            bins = np.searchsorted(np.asarray(self.edges), values, side="right")
            return [(bins == k, sub) for k, sub in self.cases]
        out: list[tuple[NDArray[np.bool_], Any]] = []
        rest = np.ones(values.shape[0], dtype=bool)
        for key, sub in self.cases:
            mask = np.asarray(values == key, dtype=bool)
            if mask.shape != rest.shape:  # incomparable types: numpy answered with a scalar
                mask = np.zeros(rest.shape, dtype=bool)
            out.append((mask, sub))
            rest &= ~mask
        if rest.any():
            if not self.has_default:
                example = values[int(np.argmax(rest))]
                example = example.item() if isinstance(example, np.generic) else example
                raise ModelError(
                    f"by({self.attribute!r}, ...) has no value for {self.attribute}="
                    f"{example!r} and no default; cases cover {[k for k, _ in self.cases]}. "
                    "Add the value or pass default=..."
                )
            out.append((rest, self.default))
        return out

    def __repr__(self) -> str:
        if self.edges is not None:
            return (
                f"by_bins({self.attribute!r}, {list(self.edges)!r}, "
                f"{[sub for _, sub in self.cases]!r})"
            )
        table = "{" + ", ".join(f"{k!r}: {v!r}" for k, v in self.cases) + "}"
        tail = f", default={self.default!r}" if self.has_default else ""
        return f"by({self.attribute!r}, {table}{tail})"


_NO_DEFAULT: Any = object()


def by(
    attribute: str,
    mapping: Mapping[Any, Any] | None = None,
    /,
    *,
    default: Any = _NO_DEFAULT,
    **named: Any,
) -> By:
    """Make a parameter depend on a case attribute.

    Parameters
    ----------
    attribute
        Name of a case attribute of the process.
    mapping
        ``{attribute value: parameter value}``. String keys may also be given as keyword
        arguments: ``by("device", mobile=0.2, desktop=0.4)``.
    default
        The value for cases whose attribute value is not listed. Without it, an unlisted
        attribute value is an error when the process generates.

    Examples
    --------
    >>> from intarsia import simulate as sim
    >>> sim.by("device", {"mobile": 0.25, "desktop": 0.4})
    by('device', {'mobile': 0.25, 'desktop': 0.4})
    >>> sim.by("tier", gold=sim.constant("1h"), default=sim.constant("4h"))
    by('tier', {'gold': constant('1h')}, default=constant('4h'))
    """
    if not isinstance(attribute, str):
        raise PieceError(f"the attribute name must be a str, got {attribute!r}")
    if mapping is not None:
        mapping = as_mapping(
            mapping, f"the values of by({attribute!r}, ...)", "{'mobile': 0.2, 'desktop': 0.5}"
        )
    table = {**dict(mapping or {}), **named}
    if not table:
        raise OptionError("by() needs at least one attribute value, e.g. by('device', mobile=0.2)")
    if default is _NO_DEFAULT:
        return By(attribute, tuple(table.items()))
    return By(attribute, tuple(table.items()), default, True)


def by_bins(attribute: str, edges: Sequence[float], values: Sequence[Any], /) -> By:
    """Make a parameter depend on the range a numeric case attribute falls into.

    Parameters
    ----------
    attribute
        Name of a numeric case attribute.
    edges
        Increasing boundaries ``e1 < e2 < ...``.
    values
        One more value than edges: for ``x < e1``, ``e1 <= x < e2``, ..., ``x >= e_last``.

    Examples
    --------
    >>> from intarsia import simulate as sim
    >>> sim.by_bins("amount", [1000], [0.05, 0.6])  # large amounts need approval more often
    by_bins('amount', [1000.0], [0.05, 0.6])
    """
    cuts = tuple(float(e) for e in edges)
    if not cuts or any(b <= a for a, b in pairwise(cuts)):
        raise OptionError(f"by_bins needs strictly increasing edges, got {list(edges)!r}")
    if len(values) != len(cuts) + 1:
        raise OptionError(
            f"by_bins needs one more value than edges: {len(cuts)} edges, {len(values)} values"
        )
    return By(attribute, tuple(enumerate(values)), edges=cuts)


def leaves(spec: Any, /) -> Iterator[Any]:
    """Iterate over the concrete values a (possibly nested) ``By`` can take."""
    stack = [spec]
    while stack:
        item = stack.pop()
        if isinstance(item, By):
            stack.extend(sub for _, sub in reversed(item.cases))
            if item.has_default:
                stack.append(item.default)
        else:
            yield item


def map_leaves(spec: Any, convert: Callable[[Any], Any], /) -> Any:
    """Apply ``convert`` to every concrete value of a (possibly nested) ``By``."""
    if not isinstance(spec, By):
        return convert(spec)
    return By(
        spec.attribute,
        tuple((key, map_leaves(sub, convert)) for key, sub in spec.cases),
        map_leaves(spec.default, convert) if spec.has_default else None,
        spec.has_default,
        spec.edges,
    )


def split(spec: Any, lookup: Lookup, /) -> list[tuple[Index | None, Any]]:
    """Resolve ``spec`` for a batch: ``[(positions or None for all, concrete value)]``.

    ``lookup(attribute)`` returns the attribute value of every item of the batch.
    """
    if not isinstance(spec, By):
        return [(None, spec)]
    out: list[tuple[Index | None, Any]] = []
    stack: list[tuple[Any, Index | None]] = [(spec, None)]
    while stack:
        item, index = stack.pop()
        if not isinstance(item, By):
            out.append((index, item))
            continue
        values = lookup(item.attribute)
        if index is not None:
            values = values[index]
        for mask, sub in item.groups(values):
            chosen = np.flatnonzero(mask) if index is None else index[mask]
            if chosen.size:
                stack.append((sub, chosen))
    return out
