"""Event data in and out: any dataframe library, any table shape.

:func:`as_log` is the front door for data with one row per event (or per trace).
:func:`from_wide`, :func:`from_paths`, :func:`from_intervals` and :func:`from_edges` read
tables that are not event logs yet. :func:`to_pandas`, :func:`to_polars`, :func:`to_arrow`
and :func:`to_duckdb` export a log. No dataframe library is required; those installed are
recognized when you pass their objects.
"""

from intarsia.interop._aslog import as_log
from intarsia.interop._export import to_arrow, to_duckdb, to_pandas, to_polars
from intarsia.interop._shapes import from_edges, from_intervals, from_paths, from_wide

__all__ = [
    "as_log",
    "from_edges",
    "from_intervals",
    "from_paths",
    "from_wide",
    "to_arrow",
    "to_duckdb",
    "to_pandas",
    "to_polars",
]
