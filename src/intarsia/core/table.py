"""``Table``: the tiny immutable result container used for every tabular result."""

from __future__ import annotations

import csv
import html
import io
import json
import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from intarsia.core._arrays import nested_lists as _nested_lists
from intarsia.core._arrays import plain_scalars as _plain_scalars
from intarsia.core._arrays import read_only as _frozen
from intarsia.core._arrays import unmasked as _unmasked
from intarsia.core._meta import freeze_meta, thaw_meta
from intarsia.core._optional import import_optional
from intarsia.core._pipe import Pipeable
from intarsia.core._text import display_width, format_cell, format_grid, format_timestamps, pad
from intarsia.core.errors import ColumnNotFoundError, PieceError, SchemaError
from intarsia.core.time import humanize_duration

__all__ = [
    "COUNT",
    "PVALUE",
    "SECONDS",
    "SHARE",
    "SHARE_POINTS",
    "Table",
    "UnitFrom",
    "as_column",
    "format_difference",
    "format_unit",
    "unit_from",
]

_MAX_REPR_ROWS = 20

SECONDS = "seconds"
"""Unit of a duration column: float seconds, displayed as ``2d 3h``."""
SHARE = "share"
"""Unit of a fraction of a whole between 0 and 1, displayed as ``12.5%``."""
COUNT = "count"
"""Unit of a number of things, displayed with thousands separators."""
SHARE_POINTS = "share_points"
"""Unit of a difference of two shares, displayed in percentage points: ``+6.3 pp``."""
PVALUE = "pvalue"
"""Unit of a p-value, displayed with three decimals: ``0.082``, and ``<0.001`` below that."""


@dataclass(frozen=True, slots=True)
class UnitFrom:
    """Says that a column takes its unit **per row** from another column.

    Made by :func:`unit_from`; see there.

    Attributes
    ----------
    column
        The column that names the unit of each row (``"share"``, ``"seconds"``...).
    difference
        Whether the values are differences of two quantities of that unit.
    unsigned
        Units whose differences have no direction and print without a plus sign.

    Examples
    --------
    >>> from intarsia.core import UnitFrom, unit_from
    >>> unit_from("unit", difference=True)
    UnitFrom(column='unit', difference=True)
    >>> unit_from("unit") == UnitFrom("unit")
    True
    """

    column: str
    difference: bool = False
    unsigned: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        names = self.unsigned
        if isinstance(names, str):
            names = (names,)
        names = tuple(names)
        if not all(isinstance(name, str) and name for name in names):
            raise PieceError(f"unsigned takes the names of units (str), got {self.unsigned!r}")
        object.__setattr__(self, "unsigned", names)

    def __repr__(self) -> str:
        extra = f", unsigned={self.unsigned!r}" if self.unsigned else ""
        return f"UnitFrom(column={self.column!r}, difference={self.difference!r}{extra})"

    def _as_dict(self) -> dict[str, Any]:
        """The form stored by ``Table.to_dict`` and in pandas ``attrs``."""
        out: dict[str, Any] = {"column": self.column, "difference": self.difference}
        if self.unsigned:
            out["unsigned"] = list(self.unsigned)
        return out


def unit_from(
    column: str, /, *, difference: bool = False, unsigned: Iterable[str] = ()
) -> UnitFrom:
    """Let a column take its unit per row from the column ``column``.

    For tables whose rows measure different things: one row a share, the next a
    duration, with the unit of each row named in a column of its own. Pass the result
    where a unit is expected (``Table(..., units=...)``, :meth:`Table.with_units`,
    ``with_column(unit=...)``). The display then formats each cell by the unit of its
    row, exactly as a column with that unit would; the values stay numbers.

    Parameters
    ----------
    column
        The column holding the unit of each row. A row whose unit is missing or not one
        of the known units is displayed as a plain number.
    difference
        The values are differences of two quantities of the row's unit, such as
        ``treatment - control``. They are displayed with a sign, and a difference of two
        shares reads in **percentage points** (``+6.3 pp``), because ``+6.3%`` would
        read as a relative change. See :func:`format_difference`.
    unsigned
        Names of units whose rows have **no direction**, for a column of differences
        that also holds distances: a divergence between two distributions (``"JSD"``)
        is zero or more, and ``+0.005102`` would read as "went up". A cell whose row
        has one of these units prints without the plus sign (``0.005102``); a negative
        value still shows its minus. Without ``difference=True`` it changes nothing.

    Notes
    -----
    Such a column has **no entry** in :attr:`Table.units` and :meth:`Table.unit` returns
    ``None`` for it: those two only ever hold plain strings that are true for the whole
    column. The link is in :attr:`Table.row_units`.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.core import unit_from
    >>> t = ia.Table(
    ...     {
    ...         "metric": ["conversion", "duration"],
    ...         "unit": ["share", "seconds"],
    ...         "control": [0.299, 246.9],
    ...         "treatment": [0.362, 203.0],
    ...         "difference": [0.063, -43.9],
    ...     },
    ...     units={
    ...         "control": unit_from("unit"),
    ...         "treatment": unit_from("unit"),
    ...         "difference": unit_from("unit", difference=True),
    ...     },
    ... )
    >>> t
    metric      unit     control  treatment  difference
    conversion  share      29.9%      36.2%     +6.3 pp
    duration    seconds    4m 7s      3m 23s       -44s
    [2 rows × 5 columns]
    >>> t.units, t.unit("control"), t.row_units["difference"]
    (mappingproxy({}), None, UnitFrom(column='unit', difference=True))
    >>> float(t["difference"][0])
    0.063
    """
    if not isinstance(column, str) or not column:
        raise PieceError(f"unit_from() takes the name of a column (str), got {column!r}")
    names = (unsigned,) if isinstance(unsigned, str) else tuple(unsigned)
    return UnitFrom(column, bool(difference), names)


def format_unit(value: Any, unit: str | None, /) -> str:
    """Render one value the way a :class:`Table` displays a column of that unit.

    ==================  =================================  =====================
    unit                the value is                       displayed as
    ==================  =================================  =====================
    ``"seconds"``       a duration in seconds              ``2d 3h``
    ``"share"``         a fraction of a whole, 0 to 1      ``12.5%``
    ``"count"``         a number of things                 ``12,500``, ``2.518``
    ``"share_points"``  a difference of two shares         ``+6.3 pp``
    ``"pvalue"``        a p-value                          ``0.082``, ``<0.001``
    any other text      a number in that unit (``"EUR"``)  ``4.353``
    ==================  =================================  =====================

    A count that is not a whole number (a mean number of events per case) prints with
    four significant digits, never with fewer digits than its integer part has
    (``0.1655``, ``2.518``, ``12,500`` for 12500.4).

    A number in a unit the library does not know prints with **four significant
    digits** (``4.353``, ``0.005102``; whole numbers and numbers from 1000 up print
    without decimals), the precision that the summaries of results use. The name of the
    unit is not added to the cell: the header or the unit column of the row names it.

    A **missing number** (``None``, ``nan``) prints as ``–`` whatever the unit. Values
    that are not numbers print like an untagged cell, and so does everything when
    ``unit`` is ``None``.

    Negative numbers carry the ASCII hyphen-minus (``-44s``, ``-1.5%``), not the
    typographic minus sign of the diagrams: a table is text that is pasted into
    terminals, logs and spreadsheets, and the plain numbers of its untagged columns
    (``-1.5``) must stay numbers there. Every formatted cell of a table uses the same
    sign; the missing marker ``–`` is longer and never stands before a digit.

    Examples
    --------
    >>> from intarsia.core import format_unit
    >>> format_unit(183600, "seconds"), format_unit(0.125, "share"), format_unit(12500, "count")
    ('2d 3h', '12.5%', '12,500')
    >>> format_unit(0.0004, "share"), format_unit(float("nan"), "seconds"), format_unit(3.5, "EUR")
    ('<0.1%', '–', '3.5')
    >>> format_unit(4.35327, "events"), format_unit(0.00510232, "JSD"), format_unit(None, "JSD")
    ('4.353', '0.005102', '–')
    >>> format_unit(0.0823416, "pvalue"), format_unit(0.00049975, "pvalue")
    ('0.082', '<0.001')
    >>> format_unit(-451e-3, "seconds"), format_unit(0.5, None)
    ('-451ms', '0.5')
    >>> format_unit(0.165528, "count"), format_unit(2.51779, "count"), format_unit(12500.4, "count")
    ('0.1655', '2.518', '12,500')
    """
    if unit is None:
        return format_cell(value)
    return _format_number(value, unit, False)


def format_difference(value: Any, unit: str | None, /) -> str:
    """Render the difference of two values of ``unit``, with its sign.

    A difference of two shares is given in percentage points (``+6.3 pp``): the same
    number shown as ``+6.3%`` would be read as a relative change. A difference of two
    durations reads ``+1h 30m`` or ``-44s``, of two counts ``+1,250``, and of two
    numbers in any other unit, or in none, ``+0.1001`` (four significant digits, as
    :func:`format_unit` prints them). Zero has no sign. A missing number prints as
    ``–``; values that are not numbers print like an untagged cell. The minus is the
    ASCII hyphen-minus, as everywhere in a table (see :func:`format_unit`).

    Examples
    --------
    >>> from intarsia.core import format_difference
    >>> format_difference(0.063, "share"), format_difference(-43.9, "seconds")
    ('+6.3 pp', '-44s')
    >>> format_difference(1250, "count"), format_difference(0.0, "share")
    ('+1,250', '0.0 pp')
    >>> format_difference(0.100067, "events"), format_difference(-2.5, "EUR")
    ('+0.1001', '-2.5')
    >>> format_difference(None, "share"), format_difference(float("nan"), None)
    ('–', '–')
    """
    return _format_number(value, unit, True)


_MISSING_MARK = "–"


def _format_number(value: Any, unit: str | None, difference: bool) -> str:
    """One formatted cell: ``value`` in ``unit``, as a quantity or as a difference."""
    if value is None:
        return _MISSING_MARK
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        return format_cell(value)
    number = float(value)
    if number != number:
        return _MISSING_MARK
    if unit == SHARE_POINTS:
        unit, difference = SHARE, True
    size = abs(number)
    sign = "-" if number < 0 else "+" if difference and number > 0 else ""
    if size == float("inf"):
        return f"{sign}∞"
    if unit == SECONDS:
        return sign + humanize_duration(size)
    if unit == SHARE:
        percent = size * 100
        mark = " pp" if difference else "%"
        if 0 < percent < 0.05:
            return f"{'>' if number < 0 else '<'}{sign}0.1{mark}"
        return f"{sign}{percent:.1f}{mark}"
    if unit == COUNT:
        if size == int(size) and size < 1e15:
            return f"{sign}{int(size):,}"
        # a count that is not whole (a mean per case): four significant digits, but
        # never fewer digits than its integer part has
        return f"{sign}{size:,.0f}" if size >= 1000 else f"{sign}{size:.4g}"
    if unit == PVALUE and not difference:
        return "<0.001" if 0 <= number < 0.001 else f"{number:.3f}"
    # a unit the library does not know, or none: four significant digits
    if isinstance(value, int | np.integer) or (size == int(size) and size < 1e15):
        return f"{sign}{int(size)}"
    return f"{sign}{size:.0f}" if size >= 1000 else f"{sign}{size:.4g}"


_MASKED = type(np.ma.masked)
_UINT64_MAX = 2**64 - 1


def as_column(values: ArrayLike | Iterable[Any], /) -> NDArray[Any]:
    """Convert values to a one-dimensional column array.

    Unlike ``numpy.asarray`` this never builds a 2-D array from a list of equal-length
    tuples: sequences, sets, dicts and mixed-type cells become an ``object`` column with
    one cell per element. Bytes are decoded to ``str``. Masked entries of a
    ``numpy.ma.MaskedArray`` become ordinary missing values (see
    :func:`intarsia.core.unmasked`). Values that are instances of a ``float``, ``int`` or
    ``str`` subclass (a float that carries details, an ``IntEnum`` member) give the
    column that the plain values give, and plain values are what is stored.

    Examples
    --------
    >>> from intarsia.core import as_column
    >>> as_column([("a", "b"), ("a", "c")]).shape
    (2,)
    >>> as_column([1, 2, 3]).dtype.kind, as_column(["x", None]).dtype.kind
    ('i', 'O')
    """
    values = _unmasked(values)
    if isinstance(values, np.ndarray):
        arr = values
        if arr.ndim != 1:
            raise SchemaError(f"a column must be one-dimensional, got shape {arr.shape}")
        if arr.dtype.kind == "S":
            arr = np.char.decode(arr, "utf-8")
        elif arr.dtype.kind == "V":
            raise SchemaError("structured arrays are not supported as columns")
        return arr
    if isinstance(values, str | bytes) or not isinstance(values, Iterable):
        raise SchemaError(
            f"a column must be an array or a sequence of values, got {type(values).__name__}"
        )
    seq: Sequence[Any] = values if isinstance(values, list | tuple) else list(values)
    # a float subclass, an IntEnum or a StrEnum member is stored as the plain value
    seq, types = _plain_scalars(seq)
    if _MASKED in types:  # numpy.ma.masked in a list: a missing value
        seq = [None if value is np.ma.masked else value for value in seq]
        types = set(map(type, seq))
    simple = types <= {int, float, bool} or types == {str}
    if not simple and all(issubclass(t, np.generic) for t in types):
        simple = True
    if not simple and all(
        t in (int, float, bool) or issubclass(t, np.number | np.bool_) for t in types
    ):
        simple = True  # Python numbers next to NumPy numbers are still numbers
    if simple and types:
        arr = np.asarray(seq)
        if arr.dtype.kind == "f" and float not in types and types <= {int, bool}:
            # integers beyond int64: NumPy answers with float64, which changes values
            # above 2**53. Keep them exact: uint64 when they fit, Python integers if not.
            if min(seq) >= 0 and max(seq) <= _UINT64_MAX:
                return np.asarray(seq, dtype=np.uint64)
            return np.fromiter(seq, dtype=object, count=len(seq))
        if arr.ndim == 1 and arr.dtype.kind in "biufUMm":
            return arr
    return np.fromiter(seq, dtype=object, count=len(seq))


def _rank(arr: NDArray[Any]) -> NDArray[np.int64]:
    """Dense ranks of a column (ties share a rank); works for object columns too."""
    if arr.dtype.kind != "O":
        _, inverse = np.unique(arr, return_inverse=True)
        return np.asarray(inverse, dtype=np.int64).ravel()
    cells = arr.tolist()
    try:
        order = {v: i for i, v in enumerate(sorted(set(cells)))}
    except TypeError:
        # Mixed, unorderable cells (e.g. None among strings): missing first, then by text.
        order = {
            v: i for i, v in enumerate(sorted(set(cells), key=lambda v: (v is not None, str(v))))
        }
    return np.fromiter((order[v] for v in cells), dtype=np.int64, count=len(cells))


def _columns_equal(a: NDArray[Any], b: NDArray[Any], rtol: float, atol: float) -> bool:
    if a.shape != b.shape:
        return False
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        if a.dtype.kind not in "iufb" or b.dtype.kind not in "iufb":
            return False
        return bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))
    if a.dtype.kind in "Mm" and b.dtype.kind == a.dtype.kind:
        return bool(np.array_equal(a, b, equal_nan=True))
    if a.dtype.kind == "O" or b.dtype.kind == "O":
        return bool(a.tolist() == b.tolist())
    if (a.dtype.kind in "US") != (b.dtype.kind in "US"):
        return False
    return bool(np.array_equal(a, b))


class Table(Pipeable):
    """A small immutable table: an ordered mapping of column names to NumPy arrays.

    ``Table`` is a **result container, not a dataframe library**. Every tabular result in
    intarsia is a ``Table``, so the library never needs pandas, yet a result converts to
    pandas, polars or Arrow in one call. It offers just enough to look at a result
    (sorting, filtering, selecting, pretty printing). For joins, group-bys or reshaping,
    call :meth:`to_pandas` or :meth:`to_polars` and use a real dataframe library.

    Columns are read-only one-dimensional arrays of equal length. A cell may hold any
    Python object; in particular a *variant* is stored as a tuple of activity labels in an
    ``object`` column.

    Parameters
    ----------
    columns
        Mapping of column name to array-like. All columns must have the same length.
    units
        Optional mapping of column name to a short unit string (see :attr:`units`).
    meta
        Optional free-form, JSON-serializable facts about the table (see :attr:`meta`).

    Examples
    --------
    >>> import intarsia as ia
    >>> t = ia.Table({"activity": ["a", "b", "c"], "count": [3, 1, 2]})
    >>> t
    activity  count
    a             3
    b             1
    c             2
    [3 rows × 2 columns]
    >>> t.sort("count", descending=True).head(2).to_records()
    [{'activity': 'a', 'count': 3}, {'activity': 'c', 'count': 2}]
    >>> int(t["count"].sum())
    6

    Columns may carry a unit. The values stay plain numbers; only the display changes:

    >>> waits = ia.Table(
    ...     {"activity": ["a", "b"], "mean_duration": [183600.0, 45.0], "share": [0.8, 0.2]},
    ...     units={"mean_duration": "seconds", "share": "share"},
    ... )
    >>> waits
    activity  mean_duration  share
    a                 2d 3h  80.0%
    b                   45s  20.0%
    [2 rows × 3 columns]
    >>> waits["mean_duration"].tolist()
    [183600.0, 45.0]
    >>> print(waits.to_text(raw=True))
    activity  mean_duration [seconds]  share [share]
    a                          183600            0.8
    b                              45            0.2
    [2 rows × 3 columns]
    """

    __slots__ = ("_data", "_meta", "_row_units", "_units")
    __array_ufunc__ = None

    def __init__(
        self,
        columns: Mapping[str, ArrayLike | Iterable[Any]] | None = None,
        /,
        *,
        units: Mapping[str, str | UnitFrom] | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        data: dict[str, NDArray[Any]] = {}
        length: int | None = None
        for name, values in (columns or {}).items():
            if not isinstance(name, str):
                raise SchemaError(f"column names must be str, got {name!r}")
            arr = as_column(values)
            if length is None:
                length = arr.shape[0]
            elif arr.shape[0] != length:
                raise SchemaError(
                    f"all columns must have the same length: {name!r} has {arr.shape[0]} "
                    f"values, expected {length}"
                )
            data[name] = _frozen(arr)
        self._data = data
        plain, links = _split_units(units)
        self._units = _check_units(plain, data)
        self._row_units = _check_row_units(links, data)
        self._meta = _check_meta(meta)

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_records(
        cls,
        records: Iterable[Mapping[str, Any]] | Iterable[Sequence[Any]],
        /,
        *,
        columns: Sequence[str] | None = None,
        units: Mapping[str, str] | None = None,
    ) -> Table:
        """Build a table from row dicts, or from row tuples plus ``columns``.

        Examples
        --------
        >>> import intarsia as ia
        >>> ia.Table.from_records([{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]).columns
        ('a', 'b')
        >>> ia.Table.from_records([(1, "x")], columns=["a", "b"]).to_dict()
        {'a': [1], 'b': ['x']}
        """
        rows: list[Any] = list(records)
        if rows and isinstance(rows[0], Mapping):
            names = (
                list(columns)
                if columns is not None
                else list(dict.fromkeys(key for row in rows for key in row))
            )
            return cls({n: [row.get(n) for row in rows] for n in names}, units=units)
        if columns is None:
            if not rows:
                return cls({}, units=units)
            raise SchemaError("records given as tuples need columns=[...] to name them")
        names = list(columns)
        for row in rows:
            if len(row) != len(names):
                raise SchemaError(f"row {row!r} does not have {len(names)} values")
        return cls({n: [row[j] for row in rows] for j, n in enumerate(names)}, units=units)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], /) -> Table:
        """Rebuild a table from :meth:`to_dict` output, with or without units.

        Accepts both forms: ``{column: values}`` and ``{"columns": {column: values},
        "units": {column: unit}, "row_units": {...}, "meta": {...}}`` (all but
        ``columns`` optional).

        Examples
        --------
        >>> import intarsia as ia
        >>> t = ia.Table({"wait": [60.0]}, units={"wait": "seconds"})
        >>> ia.Table.from_dict(t.to_dict(units=True)).units
        mappingproxy({'wait': 'seconds'})
        >>> ia.Table.from_dict(t.to_dict()).units
        mappingproxy({})
        """
        if (
            "columns" in data
            and set(data) <= {"columns", "units", "row_units", "meta"}
            and isinstance(data["columns"], Mapping)
        ):
            units: dict[str, str | UnitFrom] = dict(data.get("units") or {})
            for name, link in (data.get("row_units") or {}).items():
                units[name] = UnitFrom(
                    link["column"],
                    bool(link.get("difference", False)),
                    tuple(link.get("unsigned", ())),
                )
            return cls(data["columns"], units=units, meta=data.get("meta"))
        return cls(data)

    # ------------------------------------------------------------------ units

    @property
    def units(self) -> Mapping[str, str]:
        """Units of the columns that have one: a read-only ``{column: unit}`` mapping.

        A unit is a short string that says what the numbers of a column are. Three units
        are known to the library, and its displays and charts act on them:

        ============  ==================================  =====================
        unit          the column holds                    displayed as
        ============  ==================================  =====================
        ``seconds``   durations in (float) seconds        ``2d 3h``
        ``share``     fractions of a whole, 0 to 1        ``12.5%``
        ``count``     numbers of things                   ``12,500``
        ``pvalue``    p-values                            ``0.082``, ``<0.001``
        ============  ==================================  =====================

        ``share_points`` (differences of shares, ``+6.3 pp``) is known as well. Any other
        text is allowed (``"EUR"``, ``"cases/day"``) and shown in the column header; its
        numbers print with four significant digits. A missing number prints as ``–`` in
        every column that has a unit.

        Units describe the values and never change them: ``table["col"]``,
        :meth:`to_dict`, :meth:`to_csv`, :meth:`to_pandas` and the others give plain
        numbers. Units follow their column through :meth:`select`, :meth:`drop`,
        :meth:`rename`, :meth:`sort`, :meth:`filter`, :meth:`take`, :meth:`head` and
        :meth:`tail`, survive pickling, and are **not part of equality**.
        """
        return MappingProxyType(self._units)

    def unit(self, name: str, /) -> str | None:
        """Return the unit of column ``name``, or ``None`` if it has none.

        Also ``None`` for a column whose unit differs from row to row (see
        :attr:`row_units`): the answer is always one plain string for the whole column.
        """
        self[name]
        return self._units.get(name)

    @property
    def row_units(self) -> Mapping[str, UnitFrom]:
        """Columns that take their unit per row: a read-only ``{column: UnitFrom}``.

        ``table.row_units["control"].column`` names the column that holds the unit of
        each row and ``.difference`` says whether the values are differences. Set with
        :func:`intarsia.core.unit_from`. Such columns are *not* in :attr:`units`. The link
        follows its columns through :meth:`rename`, :meth:`sort`, :meth:`filter`,
        :meth:`take`, :meth:`head` and :meth:`tail` and survives pickling,
        :meth:`to_dict` / :meth:`from_dict` and :meth:`to_pandas`; it ends when
        :meth:`select` or :meth:`drop` removes either of its two columns.

        Examples
        --------
        >>> import intarsia as ia
        >>> from intarsia.core import unit_from
        >>> t = ia.Table({"unit": ["share", "count"], "value": [0.25, 1200]})
        >>> t = t.with_units(value=unit_from("unit"))
        >>> t
        unit   value
        share  25.0%
        count  1,200
        [2 rows × 2 columns]
        >>> dict(t.row_units), t.unit("value")
        ({'value': UnitFrom(column='unit', difference=False)}, None)
        >>> print(t.to_text(raw=True))
        unit   value
        share   0.25
        count   1200
        [2 rows × 2 columns]
        """
        return MappingProxyType(self._row_units)

    def with_units(
        self,
        units: Mapping[str, str | UnitFrom | None] | None = None,
        /,
        **more: str | UnitFrom | None,
    ) -> Table:
        """Return a table with the units of some columns set, replaced or removed.

        Parameters
        ----------
        units
            ``{column: unit}``; a unit of ``None`` removes the column's unit. A unit is
            a string, or :func:`intarsia.core.unit_from` ``("other column")`` for a column
            whose unit differs from row to row.
        **more
            The same as keywords, for column names that are identifiers.

        Examples
        --------
        >>> import intarsia as ia
        >>> t = ia.Table({"activity": ["a"], "wait": [5400.0], "cost": [3.5]})
        >>> t.with_units(wait="seconds", cost="EUR")
        activity    wait  cost [EUR]
        a         1h 30m         3.5
        [1 row × 3 columns]
        """
        merged: dict[str, str] = dict(self._units)
        links: dict[str, UnitFrom] = dict(self._row_units)
        for name, unit in {**(units or {}), **more}.items():
            self[name]
            merged.pop(name, None)
            links.pop(name, None)
            if isinstance(unit, UnitFrom):
                links[name] = unit
            elif unit is not None:
                merged[name] = unit
        return self._wrap(
            self._data,
            _check_units(merged, self._data),
            self._meta,
            _check_row_units(links, self._data),
        )

    def without_units(self, *names: str) -> Table:
        """Return a table without the units of the given columns (of all, if none is given).

        A table without units displays its raw values.
        """
        for name in names:
            self[name]
        kept = {k: u for k, u in self._units.items() if k not in names} if names else {}
        links = {k: u for k, u in self._row_units.items() if k not in names} if names else {}
        return self._wrap(self._data, kept, self._meta, links)

    def _keep(self, data: dict[str, NDArray[Any]]) -> Table:
        """Wrap columns that come from this table: units of those that remain, and meta."""
        units = self._units
        kept = {k: units[k] for k in data if k in units} if units else None
        links = (
            {k: u for k, u in self._row_units.items() if k in data and u.column in data}
            if self._row_units
            else None
        )
        return self._wrap(data, kept, self._meta, links)

    # ------------------------------------------------------------------ meta

    @property
    def meta(self) -> Mapping[str, Any]:
        """Free-form facts about the table that no column can hold; read-only.

        For example the two arms that a table of differences compares
        (``meta["arms"] == ("control", "treatment")``), so that a chart can name them.
        Values are JSON-serializable (``None``, ``bool``, ``int``, ``float``, ``str``, and
        lists and str-keyed dicts of those) and are stored immutably: lists read back as
        tuples, dicts as read-only mappings. Like :attr:`units`, meta is **not part of
        equality**, follows the table through the operations that keep its rows or
        columns (:meth:`select`, :meth:`sort`, :meth:`filter`, :meth:`head`,
        :meth:`rename`, :meth:`with_column`...) and survives :meth:`to_dict` (with
        ``meta=True``) and pickling.
        """
        return MappingProxyType(self._meta)

    def with_meta(self, items: Mapping[str, Any] | None = None, /, **more: Any) -> Table:
        """Return a table with entries of :attr:`meta` added or replaced.

        Parameters
        ----------
        items
            Entries as a mapping, for keys that are not valid keyword names.
        **more
            Entries as keywords. A value of ``None`` is stored like any other; use
            :meth:`without_meta` to remove keys.

        Examples
        --------
        >>> import intarsia as ia
        >>> diff = ia.Table({"metric": ["conversion"], "difference": [0.027]})
        >>> diff = diff.with_meta(arms=["control", "treatment"])
        >>> diff.sort("difference").meta["arms"]
        ('control', 'treatment')
        """
        if items is not None and not isinstance(items, Mapping):
            raise SchemaError(
                f"with_meta() takes a mapping or keywords, got {type(items).__name__}"
            )
        merged = _check_meta({**self._meta, **(items or {}), **more})
        return self._wrap(self._data, self._units, merged, self._row_units)

    def without_meta(self, *keys: str) -> Table:
        """Return a table without the given :attr:`meta` keys (all of them if none is given)."""
        kept = {k: v for k, v in self._meta.items() if k not in keys} if keys else {}
        return self._wrap(self._data, self._units, kept, self._row_units)

    # ------------------------------------------------------------------ basics

    @property
    def columns(self) -> tuple[str, ...]:
        """Column names, in order."""
        return tuple(self._data)

    @property
    def n_rows(self) -> int:
        """Number of rows."""
        return next(iter(self._data.values())).shape[0] if self._data else 0

    @property
    def n_columns(self) -> int:
        """Number of columns."""
        return len(self._data)

    @property
    def shape(self) -> tuple[int, int]:
        """``(n_rows, n_columns)``."""
        return (self.n_rows, self.n_columns)

    def __len__(self) -> int:
        return self.n_rows

    def __contains__(self, name: object) -> bool:
        return name in self._data

    def __iter__(self) -> Iterator[str]:
        """Iterate over column names (like a mapping). Use :meth:`rows` for rows."""
        return iter(self._data)

    def __getitem__(self, name: str) -> NDArray[Any]:
        """Return the read-only array of column ``name``."""
        try:
            return self._data[name]
        except (KeyError, TypeError):
            raise ColumnNotFoundError(
                f"no column {name!r} in this table; columns are {list(self._data)}"
            ) from None

    def row(self, index: int, /) -> dict[str, Any]:
        """Return row ``index`` as a dict of Python values."""
        n = self.n_rows
        if not -n <= index < n:
            raise IndexError(f"row index {index} out of range for a table with {n} rows")
        return {name: _item(arr[index]) for name, arr in self._data.items()}

    def rows(self) -> Iterator[dict[str, Any]]:
        """Iterate over rows as dicts of Python values."""
        names = list(self._data)
        lists = [_to_list(arr) for arr in self._data.values()]
        for values in zip(*lists, strict=True):
            yield dict(zip(names, values, strict=True))

    # ------------------------------------------------------------------ transformations

    def select(self, *names: str) -> Table:
        """Return a table with only the given columns, in the given order."""
        return self._keep({name: self[name] for name in names})

    def drop(self, *names: str) -> Table:
        """Return a table without the given columns."""
        for name in names:
            self[name]
        return self._keep({k: v for k, v in self._data.items() if k not in names})

    def rename(self, mapping: Mapping[str, str], /) -> Table:
        """Return a table with columns renamed by ``mapping`` (old name -> new name)."""
        for name in mapping:
            self[name]
        out = {mapping.get(k, k): v for k, v in self._data.items()}
        if len(out) != len(self._data):
            raise SchemaError(f"renaming with {dict(mapping)!r} would create duplicate columns")
        units = {mapping.get(k, k): u for k, u in self._units.items()}
        links = {
            mapping.get(k, k): UnitFrom(mapping.get(u.column, u.column), u.difference, u.unsigned)
            for k, u in self._row_units.items()
        }
        return self._wrap(out, units, self._meta, links)

    def with_column(
        self,
        name: str,
        values: ArrayLike | Iterable[Any],
        /,
        *,
        unit: str | UnitFrom | None = None,
    ) -> Table:
        """Return a table with column ``name`` added or replaced.

        ``unit`` is the unit of the new values (a string, or
        :func:`intarsia.core.unit_from` for a unit per row). A replaced column does not
        keep its old unit: new values may mean something else.
        """
        arr = as_column(values)
        if self._data and arr.shape[0] != self.n_rows:
            raise SchemaError(
                f"column {name!r} has {arr.shape[0]} values, the table has {self.n_rows} rows"
            )
        data = {**self._data, name: _frozen(arr.copy())}
        units = {k: u for k, u in self._units.items() if k != name}
        links = {k: u for k, u in self._row_units.items() if k != name}
        if isinstance(unit, UnitFrom):
            links[name] = unit
        elif unit is not None:
            units[name] = unit
        return self._wrap(
            data, _check_units(units, data), self._meta, _check_row_units(links, data)
        )

    def take(self, indices: ArrayLike, /) -> Table:
        """Return the rows at ``indices`` (in that order)."""
        idx = np.asarray(indices, dtype=np.intp)
        return self._keep({k: _frozen(v[idx]) for k, v in self._data.items()})

    def filter(self, mask: ArrayLike, /) -> Table:
        """Return the rows where the boolean ``mask`` is true."""
        m = np.asarray(mask)
        if m.dtype.kind != "b" or m.shape != (self.n_rows,):
            raise SchemaError(
                f"mask must be a boolean array of length {self.n_rows}, got dtype {m.dtype} "
                f"and shape {m.shape}"
            )
        return self._keep({k: _frozen(v[m]) for k, v in self._data.items()})

    def head(self, n: int = 5, /) -> Table:
        """Return the first ``n`` rows."""
        return self._keep({k: v[: max(n, 0)] for k, v in self._data.items()})

    def tail(self, n: int = 5, /) -> Table:
        """Return the last ``n`` rows."""
        start = max(self.n_rows - max(n, 0), 0)
        return self._keep({k: v[start:] for k, v in self._data.items()})

    def sort(
        self, by: str | Sequence[str], /, *, descending: bool | Sequence[bool] = False
    ) -> Table:
        """Return the rows sorted by one or more columns (stable).

        Parameters
        ----------
        by
            Column name, or names in priority order.
        descending
            One flag for all keys, or one flag per key.

        Examples
        --------
        >>> import intarsia as ia
        >>> t = ia.Table({"k": ["b", "a", "b"], "v": [1, 2, 3]})
        >>> t.sort(["k", "v"], descending=[False, True]).to_dict()
        {'k': ['a', 'b', 'b'], 'v': [2, 3, 1]}
        """
        keys = [by] if isinstance(by, str) else list(by)
        flags = [descending] * len(keys) if isinstance(descending, bool) else list(descending)
        if len(flags) != len(keys):
            raise SchemaError("descending must have one flag per sort key")
        order = np.arange(self.n_rows)
        for key, desc in reversed(list(zip(keys, flags, strict=True))):
            rank = _rank(self[key])[order]
            order = order[np.argsort(-rank if desc else rank, kind="stable")]
        return self.take(order)

    # ------------------------------------------------------------------ comparison

    def equals(
        self, other: object, /, *, rtol: float = 0.0, atol: float = 0.0, check_units: bool = False
    ) -> bool:
        """Whether ``other`` is a table with the same columns, order and values.

        Float columns compare with ``numpy.allclose`` (``nan`` equals ``nan``) using
        ``rtol`` / ``atol``; the defaults demand exact equality. Units describe the
        values without being part of them: they are compared only with
        ``check_units=True`` (``==`` ignores them). :attr:`meta` is never compared.
        """
        if not isinstance(other, Table) or self.columns != other.columns:
            return False
        if check_units and (self._units != other._units or self._row_units != other._row_units):
            return False
        return all(_columns_equal(self._data[k], other._data[k], rtol, atol) for k in self._data)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Table):
            return NotImplemented
        return self.equals(other)

    __hash__ = None  # type: ignore[assignment]

    # ------------------------------------------------------------------ exports

    def to_dict(self, *, units: bool = False, meta: bool = False) -> dict[str, Any]:
        """Return ``{column: list of Python values}``.

        With ``units=True`` and/or ``meta=True`` the result is the longer form
        ``{"columns": {column: values}, "units": {column: unit}, "meta": {...}}`` (with
        the keys that were asked for), which :meth:`from_dict` reads back. ``units``
        holds plain strings only; columns with a unit per row (:attr:`row_units`) are
        listed under a further key ``"row_units"`` as ``{column: {"column": unit column,
        "difference": bool}}``, present only when there are any.
        """
        columns = {name: _to_list(arr) for name, arr in self._data.items()}
        if not units and not meta:
            return columns
        out: dict[str, Any] = {"columns": columns}
        if units:
            out["units"] = dict(self._units)
            if self._row_units:
                out["row_units"] = {name: link._as_dict() for name, link in self._row_units.items()}
        if meta:
            out["meta"] = thaw_meta(self._meta)
        return out

    def to_records(self) -> list[dict[str, Any]]:
        """Return a list of row dicts."""
        return list(self.rows())

    def to_pandas(self) -> Any:
        """Return a ``pandas.DataFrame`` (needs the ``pandas`` extra).

        Units and meta, if any, are stored in ``frame.attrs["units"]`` and
        ``frame.attrs["meta"]``; units per row (:attr:`row_units`) in
        ``frame.attrs["row_units"]``, in the form :meth:`to_dict` gives them.
        """
        pd = import_optional("pandas", purpose="Table.to_pandas()")
        frame = pd.DataFrame({name: arr.copy() for name, arr in self._data.items()})
        if self._units:
            frame.attrs["units"] = dict(self._units)
        if self._row_units:
            frame.attrs["row_units"] = {
                name: link._as_dict() for name, link in self._row_units.items()
            }
        if self._meta:
            frame.attrs["meta"] = thaw_meta(self._meta)
        return frame

    def to_polars(self) -> Any:
        """Return a ``polars.DataFrame`` (needs the ``polars`` extra).

        Tuple cells become polars lists. A polars frame has no place for units.
        """
        pl = import_optional("polars", purpose="Table.to_polars()")
        return pl.DataFrame(
            {
                name: _nested_lists(arr) if arr.dtype.kind == "O" else arr
                for name, arr in self._data.items()
            },
            strict=False,
        )

    def to_arrow(self) -> Any:
        """Return a ``pyarrow.Table`` (needs the ``arrow`` extra).

        Tuple cells become Arrow lists. A unit is stored in the metadata of its field,
        under the key ``unit`` (a unit per row under ``unit_column`` and
        ``unit_difference``); :attr:`meta` is stored as JSON in the schema metadata,
        under the key ``intarsia.meta``.
        """
        pa = import_optional("pyarrow", purpose="Table.to_arrow()")
        table = pa.table(
            {
                name: pa.array(_nested_lists(arr)) if arr.dtype.kind in "OU" else pa.array(arr)
                for name, arr in self._data.items()
            }
        )
        if self._units or self._row_units:
            fields = [
                field.with_metadata({"unit": self._units[field.name]})
                if field.name in self._units
                else field.with_metadata(
                    {
                        "unit_column": self._row_units[field.name].column,
                        "unit_difference": str(self._row_units[field.name].difference).lower(),
                        "unit_unsigned": json.dumps(list(self._row_units[field.name].unsigned)),
                    }
                )
                if field.name in self._row_units
                else field
                for field in table.schema
            ]
            table = table.cast(pa.schema(fields))
        if self._meta:
            table = table.replace_schema_metadata(
                {"intarsia.meta": json.dumps(thaw_meta(self._meta), ensure_ascii=False)}
            )
        return table

    def to_csv(self, path: str | os.PathLike[str] | None = None, /) -> str | None:
        """Write CSV to ``path``, or return it as a string when ``path`` is ``None``.

        Tuple cells are written as JSON arrays, timestamps as ISO-8601, missing values as
        empty fields.
        """
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(self.columns)
        lists = [[_csv_cell(v) for v in _to_list(arr)] for arr in self._data.values()]
        writer.writerows(zip(*lists, strict=True))
        text = buffer.getvalue()
        if path is None:
            return text
        with open(path, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        return None

    def to_markdown(self, *, raw: bool = False) -> str:
        """Return the table as a GitHub-flavored Markdown table.

        Columns with a unit are formatted as in ``repr``; ``raw=True`` writes the plain
        values instead.

        Examples
        --------
        >>> import intarsia as ia
        >>> print(ia.Table({"activity": ["a", "b"], "count": [3, 1]}).to_markdown())
        | activity | count |
        |:---------|------:|
        | a        |     3 |
        | b        |     1 |
        """
        header, rows, right = self._text_cells(None, raw)
        escaped = [[c.replace("|", "\\|").replace("\n", " ") for c in row] for row in rows]
        widths = [
            max(3, *(display_width(c) for c in col)) for col in zip(header, *escaped, strict=True)
        ]
        out = []
        for row in [header, *escaped]:
            cells = [
                pad(c, w, "right" if r else "left")
                for c, w, r in zip(row, widths, right, strict=True)
            ]
            out.append("| " + " | ".join(cells) + " |")
        rule = [
            "-" * (w + 1) + ":" if r else ":" + "-" * (w + 1)
            for w, r in zip(widths, right, strict=True)
        ]
        out.insert(1, "|" + "|".join(rule) + "|")
        return "\n".join(out)

    # ------------------------------------------------------------------ display

    def _text_cells(
        self, limit: int | None, raw: bool = False
    ) -> tuple[list[str], list[list[str]], list[bool]]:
        n = self.n_rows
        if limit is not None and n > limit:
            half = limit // 2
            picks = [*range(half), None, *range(n - half, n)]
        else:
            picks = list(range(n))
        units = self._units
        links = self._row_units
        right = [arr.dtype.kind in "iufc" for arr in self._data.values()]
        known = (SECONDS, SHARE, COUNT, SHARE_POINTS, PVALUE)
        header = [
            f"{name} [{units[name]}]"
            if name in units and (raw or units[name] not in known)
            else name
            for name in self._data
        ]
        shown = [i for i in picks if i is not None]
        columns: list[list[str]] = []
        for name, arr in self._data.items():
            if arr.dtype.kind == "M":
                # one precision for the whole column: see format_timestamps
                cells = format_timestamps([arr[i] for i in shown])
            elif raw or (name not in units and name not in links):
                cells = [format_cell(arr[i]) for i in shown]
            elif name in units:
                unit = units[name]
                cells = [format_unit(arr[i], unit) for i in shown]
            else:  # the unit of each row is named in another column
                link = links[name]
                named = self._data[link.column]
                cells = [
                    _format_number(
                        arr[i],
                        named[i] if isinstance(named[i], str) else None,
                        link.difference and named[i] not in link.unsigned,
                    )
                    for i in shown
                ]
            columns.append(cells)
        position = {i: k for k, i in enumerate(shown)}
        rows = [
            ["…"] * len(header) if i is None else [cells[position[i]] for cells in columns]
            for i in picks
        ]
        return header, rows, right

    def to_text(self, *, raw: bool = False, max_rows: int | None = _MAX_REPR_ROWS) -> str:
        """Return the table as aligned text: what ``repr`` and ``print`` show.

        Parameters
        ----------
        raw
            Show the plain values of columns that have a unit (seconds as numbers, shares
            as fractions) and name every unit in the header, instead of formatting them.
        max_rows
            Longer tables show their first and last rows around an ellipsis; ``None``
            shows every row.
        """
        if not self._data:
            return "Table(empty)"
        header, rows, right = self._text_cells(max_rows, raw)
        lines = format_grid(header, rows, right)
        rows_word = "row" if self.n_rows == 1 else "rows"
        cols_word = "column" if self.n_columns == 1 else "columns"
        lines.append(f"[{self.n_rows:,} {rows_word} × {self.n_columns} {cols_word}]")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.to_text()

    def _repr_html_(self) -> str:
        header, rows, right = self._text_cells(_MAX_REPR_ROWS)
        style = ' style="text-align:right"'
        titles = [
            f' title="{html.escape(self._units[name], quote=True)}"'
            if name in self._units
            else f' title="{html.escape(self._row_units[name].column, quote=True)} of the row"'
            if name in self._row_units
            else ""
            for name in self._data
        ]
        head = "".join(
            f"<th{style if r else ''}{t}>{html.escape(h)}</th>"
            for h, r, t in zip(header, right, titles, strict=True)
        )
        body = "".join(
            "<tr>"
            + "".join(
                f"<td{style if r else ''}>{html.escape(c)}</td>"
                for c, r in zip(row, right, strict=True)
            )
            + "</tr>"
            for row in rows
        )
        caption = f"{self.n_rows:,} rows × {self.n_columns} columns"
        return (
            '<table class="intarsia-table"><thead><tr>'
            f"{head}</tr></thead><tbody>{body}</tbody>"
            f'<caption style="caption-side:bottom">{caption}</caption></table>'
        )

    # ------------------------------------------------------------------ internals

    @classmethod
    def _wrap(
        cls,
        data: dict[str, NDArray[Any]],
        units: Mapping[str, str] | None = None,
        meta: Mapping[str, Any] | None = None,
        row_units: Mapping[str, UnitFrom] | None = None,
    ) -> Table:
        """Build a table from already validated, already frozen columns (no copies).

        ``units`` must already be valid for ``data`` (see ``_check_units``) and ``meta``
        already frozen (see ``_check_meta``).
        """
        table = object.__new__(cls)
        table._data = {k: _frozen(v) for k, v in data.items()}
        table._units = dict(units) if units else {}
        table._row_units = dict(row_units) if row_units else {}
        table._meta = dict(meta) if meta else {}
        return table

    def __getstate__(self) -> Any:
        # A plain dict of columns, as always, unless there are units or meta to carry.
        if not self._units and not self._meta and not self._row_units:
            return self._data
        if not self._row_units:
            return (self._data, self._units, thaw_meta(self._meta))
        return (self._data, self._units, thaw_meta(self._meta), self._row_units)

    def __setstate__(self, state: Any) -> None:
        parts: tuple[Any, ...] = state if isinstance(state, tuple) else (state,)
        data: dict[str, NDArray[Any]] = parts[0]
        units: dict[str, str] = parts[1] if len(parts) > 1 else {}
        meta: dict[str, Any] = parts[2] if len(parts) > 2 else {}
        self._data = {k: _frozen(v) for k, v in data.items()}
        self._units = dict(units)
        self._row_units = dict(parts[3]) if len(parts) > 3 else {}
        self._meta = _check_meta(meta)


def _check_meta(meta: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate and freeze ``meta``; returns a new dict of immutable values."""
    if not meta:
        return {}
    if not isinstance(meta, Mapping):
        raise SchemaError(f"meta must be a mapping with str keys, got {type(meta).__name__}")
    return dict(freeze_meta(meta, "meta", SchemaError))


def _split_units(
    units: Mapping[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, UnitFrom]]:
    """Separate ``{column: unit}`` into the plain units and the units per row."""
    if not units or not isinstance(units, Mapping):
        return units, {}  # type: ignore[return-value]
    links = {name: unit for name, unit in units.items() if isinstance(unit, UnitFrom)}
    if not links:
        return dict(units), {}
    return {name: unit for name, unit in units.items() if name not in links}, links


def _check_row_units(
    links: Mapping[str, UnitFrom] | None, data: Mapping[str, Any]
) -> dict[str, UnitFrom]:
    """Validate ``{column: UnitFrom}`` against the columns; a new dict in column order."""
    if not links:
        return {}
    for name, link in links.items():
        if name not in data:
            raise ColumnNotFoundError(
                f"units name the column {name!r}, which is not in this table; columns are "
                f"{list(data)}"
            )
        if link.column not in data:
            raise ColumnNotFoundError(
                f"column {name!r} is to take its unit per row from column {link.column!r}, "
                f"which is not in this table; columns are {list(data)}"
            )
        if link.column == name:
            raise SchemaError(f"column {name!r} cannot take its unit from itself")
        if link.column in links:
            raise SchemaError(
                f"column {name!r} takes its unit from {link.column!r}, which itself takes "
                "its unit from another column; name a column that holds unit names"
            )
    return {name: links[name] for name in data if name in links}


def _check_units(units: Mapping[str, str] | None, data: Mapping[str, Any]) -> dict[str, str]:
    """Validate ``{column: unit}`` against the columns; returns a new dict in column order."""
    if not units:
        return {}
    if not isinstance(units, Mapping):
        raise SchemaError(f"units must be a mapping of column name to unit, got {units!r}")
    for name, unit in units.items():
        if name not in data:
            raise ColumnNotFoundError(
                f"units name the column {name!r}, which is not in this table; columns are "
                f"{list(data)}"
            )
        if not isinstance(unit, str) or not unit.strip():
            raise SchemaError(
                f"the unit of column {name!r} must be a non-empty str such as 'seconds', "
                f"'share' or 'count', got {unit!r}"
            )
    return {name: units[name] for name in data if name in units}


def _item(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) and value.dtype.kind != "M" else value


def _to_list(arr: NDArray[Any]) -> list[Any]:
    """Column to a list of Python values; timestamps stay ``numpy.datetime64``."""
    if arr.dtype.kind in "Mm":
        return list(arr)
    return arr.tolist()  # type: ignore[no-any-return]


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, tuple | list):
        return json.dumps(list(value), ensure_ascii=False)
    if isinstance(value, float) and value != value:
        return ""
    if isinstance(value, np.datetime64):
        return "" if np.isnat(value) else str(value)
    return value
