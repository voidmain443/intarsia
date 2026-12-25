"""``Result``: what every result object of the library has in common.

A *result object* is what an analysis returns when a single table is not enough: the
outcome of an A/B test, a set of alignments, a conformance verdict, the runs of an
experiment. The convention (see ``docs/dev/architecture.md``):

* ``table()`` is a **method** returning the main :class:`~intarsia.core.Table` of the result;
* ``repr(result)`` is **one line**, the summary: ``"ABResult(2 arms · 1 metric · ...)"``;
* in a notebook the result shows that line followed by the table, and ``print(result)``
  shows the same as text. Inherit :class:`Result` to get both.
"""

from __future__ import annotations

import html
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from intarsia.core.table import Table

__all__ = ["Result", "result_html", "result_text"]

_SUMMARY_STYLE = "margin:0 0 6px 0;font-family:monospace;white-space:pre-wrap"


def _table_of(result: Any) -> Table | None:
    """``result.table()`` if it yields a Table; ``None`` when there is none or it fails."""
    from intarsia.core.table import Table

    table = getattr(result, "table", None)
    if not callable(table):
        return None
    try:
        value = table()
    except Exception:  # a display hook must never raise: fall back to the summary line
        return None
    return value if isinstance(value, Table) else None


def result_html(summary: str, table: Table | None = None, /) -> str:
    """HTML for a result: the summary line, then the table. Everything is escaped.

    The building block of :meth:`Result._repr_html_`, for classes that cannot inherit
    :class:`Result`.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.core import result_html
    >>> print(result_html("Check(1 rule · <ok>)", ia.Table({"rule": ["a<b"], "holds": [True]})))
    <div class="intarsia-result"><p style="margin:0 0 6px 0;font-family:monospace;\
white-space:pre-wrap">Check(1 rule · &lt;ok&gt;)</p><table class="intarsia-table"><thead>\
<tr><th>rule</th><th>holds</th></tr></thead><tbody><tr><td>a&lt;b</td><td>True</td></tr>\
</tbody><caption style="caption-side:bottom">1 rows × 2 columns</caption></table></div>
    """
    body = table._repr_html_() if table is not None and table.n_columns else ""
    return (
        f'<div class="intarsia-result"><p style="{_SUMMARY_STYLE}">{html.escape(summary)}</p>'
        f"{body}</div>"
    )


def result_text(summary: str, table: Table | None = None, /) -> str:
    """Plain text for a result: the summary line, then the table.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.core import result_text
    >>> print(result_text("Fit(0.50)", ia.Table({"metric": ["fitness"], "value": [0.5]})))
    Fit(0.50)
    metric   value
    fitness    0.5
    [1 row × 2 columns]
    """
    if table is None or not table.n_columns:
        return summary
    return f"{summary}\n{table}"


class Result:
    """Mixin for result objects: one look in notebooks and when printed.

    A subclass provides

    * ``table()``, a method returning the main :class:`~intarsia.core.Table`, and
    * ``__repr__``, the one-line summary.

    and gets

    * ``_repr_html_()``: the summary line followed by the table, for notebooks;
    * ``__str__``: the same as text, so ``print(result)`` shows the table too, while
      ``repr(result)``, and with it logs, error messages and containers, stay one line.

    The mixin has no state (``__slots__ = ()``), so it combines with dataclasses, frozen
    or with slots. If ``table()`` fails or returns nothing, only the summary is shown.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.core import Result, count_noun
    >>> class Coverage(Result):
    ...     def __init__(self, counts: dict[str, int]) -> None:
    ...         self.counts = counts
    ...
    ...     def table(self) -> ia.Table:
    ...         names, cases = list(self.counts), list(self.counts.values())
    ...         return ia.Table({"activity": names, "cases": cases})
    ...
    ...     def __repr__(self) -> str:
    ...         return f"Coverage({count_noun(len(self.counts), 'activity')})"
    >>> result = Coverage({"pay": 3, "ship": 2})
    >>> result
    Coverage(2 activities)
    >>> print(result)
    Coverage(2 activities)
    activity  cases
    pay           3
    ship          2
    [2 rows × 2 columns]
    >>> result._repr_html_().startswith('<div class="intarsia-result"><p')
    True
    """

    __slots__ = ()

    def _repr_html_(self) -> str:
        """The summary line and the main table as HTML (used by Jupyter)."""
        return result_html(repr(self), _table_of(self))

    def __str__(self) -> str:
        return result_text(repr(self), _table_of(self))
