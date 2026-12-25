"""Statistics of event logs: overview, flow, time and behavioral analytics.

Every function is a piece: call it on a log, or leave the log out to get a step for a
pipeline (``log | ia.stats.funnel(steps=["view", "buy"])``). Tabular results are
:class:`intarsia.Table` objects, durations are float seconds.

An activity name that does not occur in the log counts as "no match" and gives an
:class:`intarsia.MissingActivityWarning`. The vectorized building blocks behind these functions
are public in :mod:`intarsia.stats.toolkit`.
"""

from intarsia.stats._behavior import conversion, drop_off, funnel, reaches, time_between
from intarsia.stats._cases import (
    case_durations,
    case_lengths,
    case_table,
    duration_quantiles,
    length_quantiles,
)
from intarsia.stats._flow import (
    directly_follows,
    eventually_follows,
    temporal_profile,
    transition_times,
)
from intarsia.stats._overview import (
    activity_frequency,
    activity_position,
    end_activities,
    rework,
    rework_rate,
    self_loops,
    start_activities,
    summary,
    variant_coverage,
    variants,
)
from intarsia.stats._time import (
    active_cases_over_time,
    arrivals_over_time,
    bottlenecks,
    events_over_time,
    service_times,
    sojourn_times,
    throughput_over_time,
    waiting_times,
    weekday_hour_matrix,
)

__all__ = [
    "active_cases_over_time",
    "activity_frequency",
    "activity_position",
    "arrivals_over_time",
    "bottlenecks",
    "case_durations",
    "case_lengths",
    "case_table",
    "conversion",
    "directly_follows",
    "drop_off",
    "duration_quantiles",
    "end_activities",
    "events_over_time",
    "eventually_follows",
    "funnel",
    "length_quantiles",
    "reaches",
    "rework",
    "rework_rate",
    "self_loops",
    "service_times",
    "sojourn_times",
    "start_activities",
    "summary",
    "temporal_profile",
    "throughput_over_time",
    "time_between",
    "transition_times",
    "variant_coverage",
    "variants",
    "waiting_times",
    "weekday_hour_matrix",
]
