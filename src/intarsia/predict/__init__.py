"""Predictive process monitoring: what happens next, how long it takes, how it ends.

The pieces, in the order they are used:

* :func:`temporal_split` separates past from future without overlap;
* the label functions :func:`next_activity`, :func:`remaining_time`,
  :func:`remaining_events`, :func:`time_to_next_event` and :func:`outcome` say what to
  predict;
* :func:`encode` and the encoders turn prefixes into matrices for any library;
* the models are baselines that need nothing but NumPy;
* :func:`evaluate` and :func:`benchmark` tell what the predictions are worth.

Everywhere, a plain log stands for all prefixes of its cases: row ``i`` of a matrix, a label
array or a prediction belongs to the prefix that ends with event ``i``. :func:`prefixes`
builds an explicit prefix log when you want to choose or inspect them.
"""

from intarsia.predict._encoded import Estimator, LogisticRegression, NearestPrefixes, Ridge
from intarsia.predict._encoders import (
    Aggregate,
    Bag,
    CaseAttributes,
    Combined,
    Encoder,
    Features,
    IndexBased,
    LastState,
    NGrams,
    Sequence,
    encode,
)
from intarsia.predict._evaluate import benchmark, evaluate, score
from intarsia.predict._labels import (
    next_activity,
    outcome,
    remaining_events,
    remaining_time,
    time_to_next_event,
)
from intarsia.predict._models import (
    BaseRate,
    Classifier,
    Markov,
    MeanBaseline,
    Model,
    Regressor,
    TransitionSystem,
    fit,
)
from intarsia.predict._prefixes import (
    CENSORED,
    ORIGINAL_CASE,
    PREFIX_LENGTH,
    prefixes,
    temporal_folds,
    temporal_split,
)

__all__ = [
    "CENSORED",
    "ORIGINAL_CASE",
    "PREFIX_LENGTH",
    "Aggregate",
    "Bag",
    "BaseRate",
    "CaseAttributes",
    "Classifier",
    "Combined",
    "Encoder",
    "Estimator",
    "Features",
    "IndexBased",
    "LastState",
    "LogisticRegression",
    "Markov",
    "MeanBaseline",
    "Model",
    "NGrams",
    "NearestPrefixes",
    "Regressor",
    "Ridge",
    "Sequence",
    "TransitionSystem",
    "benchmark",
    "encode",
    "evaluate",
    "fit",
    "next_activity",
    "outcome",
    "prefixes",
    "remaining_events",
    "remaining_time",
    "score",
    "temporal_folds",
    "temporal_split",
    "time_to_next_event",
]
