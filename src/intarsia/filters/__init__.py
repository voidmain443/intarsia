"""Filters: pieces that turn an event log into a smaller event log.

A filter works either at *case level* (it keeps or removes whole cases) or at *event
level* (it removes events, and with them cases that become empty); every docstring says
which. Filters never add or change events, and they chain with ``|``::

    log | ia.filters.contains(activity="pay") | ia.filters.top_variants(k=5)
"""

from intarsia.filters._cases import (
    case_duration,
    case_length,
    contains,
    end_activities,
    excludes,
    outlier_cases,
    sample,
    start_activities,
    top_variants,
    variant_coverage,
    variants,
)
from intarsia.filters._events import (
    activities,
    attribute,
    between,
    prefix,
    rare_activities,
    since,
    suffix,
    time_range,
    until,
    where,
)

__all__ = [
    "activities",
    "attribute",
    "between",
    "case_duration",
    "case_length",
    "contains",
    "end_activities",
    "excludes",
    "outlier_cases",
    "prefix",
    "rare_activities",
    "sample",
    "since",
    "start_activities",
    "suffix",
    "time_range",
    "top_variants",
    "until",
    "variant_coverage",
    "variants",
    "where",
]
