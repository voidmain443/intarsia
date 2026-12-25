"""Process model data structures: plain objects with semantics, no mining algorithms.

Algorithms that *produce* these models live in ``intarsia.discover``; conversions between
them in ``intarsia.convert``; drawing in ``intarsia.plot``.
"""

from intarsia.models.bpmn import BPMN, BPMNFlow, BPMNNode
from intarsia.models.dfg import DFG, END, START
from intarsia.models.dfg import metric_unit as metric_unit
from intarsia.models.heuristics import HeuristicsEdge, HeuristicsNet
from intarsia.models.petri import Marking, PetriNet, Place, Transition
from intarsia.models.tree import (
    LanguageBudgetError,
    Operator,
    ProcessTree,
    loop,
    par,
    seq,
    tau,
    xor,
)

__all__ = [
    "BPMN",
    "DFG",
    "END",
    "START",
    "BPMNFlow",
    "BPMNNode",
    "HeuristicsEdge",
    "HeuristicsNet",
    "LanguageBudgetError",
    "Marking",
    "Operator",
    "PetriNet",
    "Place",
    "ProcessTree",
    "Transition",
    "loop",
    "metric_unit",
    "par",
    "seq",
    "tau",
    "xor",
]


def __dir__() -> list[str]:
    return list(__all__)
