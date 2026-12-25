"""Process discovery: from an event log to a process model.

================================  =====================================================
:func:`dfg`                       directly-follows graph, with optional metric layers
:func:`process_map`               simplified directly-follows graph (activity and path
                                  sliders) that never leaves an activity dangling
:func:`footprints`                footprint matrix of a log or a model
                                  (:class:`Footprints`)
:func:`alpha`                     alpha algorithm (classic and alpha+) -> Petri net
:func:`heuristics`                heuristics miner -> heuristics net
:func:`inductive`                 inductive miner (IM, IMf, IMd) -> process tree
================================  =====================================================

Every function is a piece, so it also works as a deferred step::

    import intarsia as ia

    log = ia.datasets.simple("L1")
    tree = log | ia.discover.inductive(noise=0.2)
    net = log | ia.discover.inductive() | ia.convert.to_petri()
"""

from __future__ import annotations

from intarsia.discover._alpha import alpha
from intarsia.discover._dfg import dfg, process_map
from intarsia.discover._footprints import (
    CAUSES,
    CHOICE,
    FOLLOWS,
    PARALLEL,
    Footprints,
    footprints,
)
from intarsia.discover._heuristics import heuristics
from intarsia.discover._inductive import inductive

__all__ = [
    "CAUSES",
    "CHOICE",
    "FOLLOWS",
    "PARALLEL",
    "Footprints",
    "alpha",
    "dfg",
    "footprints",
    "heuristics",
    "inductive",
    "process_map",
]


def __dir__() -> list[str]:
    return list(__all__)
