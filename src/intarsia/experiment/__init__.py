"""Experiments: compare logs, and run pipelines in many variants.

=========================  ==========================================================
:func:`ab_test`            compare the arms of an experiment, metric by metric
:func:`compare_logs`       the same for any two logs
:func:`compare_funnel`     step by step conversion per arm
:func:`segment_test`       the same test inside segments (exploratory)
:func:`compare_process`    a directly-follows graph of the differences
:func:`metric`, ...        what to compare: ready-made and custom metrics
:class:`Experiment`        a pipeline over a grid of parameters, logs and repetitions
:func:`stability`          which parts of a model survive resampling
:func:`train_test_split`   and :func:`kfold`, :func:`bootstrap_logs`: resampling logs
:mod:`~.experiment.stats`  the statistics toolkit underneath
=========================  ==========================================================

Statistics treat the **case** as the independent observation, never the event.
"""

from __future__ import annotations

from intarsia.experiment import stats
from intarsia.experiment._ab import (
    ABResult,
    Comparison,
    ab_test,
    compare_funnel,
    compare_logs,
    segment_test,
)
from intarsia.experiment._cache import Cache
from intarsia.experiment._grid import Experiment, ExperimentResult
from intarsia.experiment._metrics import (
    Metric,
    activities,
    attribute,
    case_length,
    conversion,
    count,
    directly_follows,
    distribution,
    duration,
    ends_with,
    follows,
    metric,
    reach,
    service_time,
    starts_with,
    time_between,
    time_to,
    variants,
    waiting_time,
)
from intarsia.experiment._process import compare_process, process_differences
from intarsia.experiment._resample import bootstrap_logs, kfold, stability, train_test_split

__all__ = [
    "ABResult",
    "Cache",
    "Comparison",
    "Experiment",
    "ExperimentResult",
    "Metric",
    "ab_test",
    "activities",
    "attribute",
    "bootstrap_logs",
    "case_length",
    "compare_funnel",
    "compare_logs",
    "compare_process",
    "conversion",
    "count",
    "directly_follows",
    "distribution",
    "duration",
    "ends_with",
    "follows",
    "kfold",
    "metric",
    "process_differences",
    "reach",
    "segment_test",
    "service_time",
    "stability",
    "starts_with",
    "stats",
    "time_between",
    "time_to",
    "train_test_split",
    "variants",
    "waiting_time",
]


def __dir__() -> list[str]:
    return list(__all__)
