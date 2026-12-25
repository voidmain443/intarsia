"""Conformance checking: does the log do what the model says, and where does it not?

Every function takes the log as its subject and the model as ``model=``; a
:class:`~intarsia.models.ProcessTree`, :class:`~intarsia.models.DFG`,
:class:`~intarsia.models.HeuristicsNet` or :class:`~intarsia.models.BPMN` is converted to a Petri
net once. Work is done per
variant and broadcast to cases, and results are rich objects with ``table()`` methods,
not bare numbers, so they can serve as metrics inside experiments.

=============================  ===========================================================
:func:`alignments`             exact optimal alignments: cost, fitness, deviations
:func:`token_replay`           fast token-based replay with per-place diagnostics
:func:`fitness`                one number, by alignments or by token replay
:func:`precision`              escaping edges over the prefix automaton
:func:`generalization`         how often each part of the model is used
:func:`simplicity`             inverse arc degree of the model
:func:`quality`                all four dimensions and the F-score as a one-row table
:func:`footprint_conformance`  compare footprint matrices of log and model
:func:`dfg_conformance`        vectorized check against a directly-follows graph
:func:`soundness`              soundness of a workflow net, with witnesses
:func:`temporal_profile`       mean and deviation of the time between activities
:func:`temporal_deviations`    durations that deviate from a temporal profile
:mod:`intarsia.conform.rules`  declarative one-line rules and :func:`rules.check`
=============================  ===========================================================

Examples
--------
>>> import intarsia as ia
>>> log = ia.datasets.request_handling()
>>> model = ia.discover.inductive(log)
>>> log | ia.conform.fitness(model=model)
1.0
"""

from intarsia.conform import rules
from intarsia.conform._align import SKIP, Alignments, Move, MoveCosts, alignments
from intarsia.conform._checks import (
    DFGConformance,
    FootprintConformance,
    Soundness,
    dfg_conformance,
    footprint_conformance,
    soundness,
)
from intarsia.conform._quality import (
    Precision,
    fitness,
    generalization,
    precision,
    quality,
    simplicity,
)
from intarsia.conform._replay import InexactReplayWarning, TokenReplay, token_replay
from intarsia.conform._temporal import TemporalProfile, temporal_deviations, temporal_profile
from intarsia.core.errors import SearchBudgetError

__all__ = [
    "SKIP",
    "Alignments",
    "DFGConformance",
    "FootprintConformance",
    "InexactReplayWarning",
    "Move",
    "MoveCosts",
    "Precision",
    "SearchBudgetError",
    "Soundness",
    "TemporalProfile",
    "TokenReplay",
    "alignments",
    "dfg_conformance",
    "fitness",
    "footprint_conformance",
    "generalization",
    "precision",
    "quality",
    "rules",
    "simplicity",
    "soundness",
    "temporal_deviations",
    "temporal_profile",
    "token_replay",
]
