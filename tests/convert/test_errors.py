"""Errors of discover and convert derive from IntarsiaError; budgets stop with SearchBudgetError."""

from __future__ import annotations

from collections.abc import Callable

import pytest

import intarsia as ia
from intarsia.convert import StateBudgetError, reachability_graph, to_bpmn, to_dfg

LOG = ia.EventLog.from_text("abcd*3, acbd*2, aed")
NET = ia.convert.to_petri(ia.seq("a", ia.par("b", "c")))


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: ia.discover.inductive(LOG, noise=2), r"noise must lie in \[0, 1\), got 2"),
        (lambda: ia.discover.inductive(LOG, variant="fast"), "variant must be one of"),  # type: ignore[arg-type]
        (lambda: ia.discover.alpha(LOG, variant="omega"), "variant must be one of"),  # type: ignore[arg-type]
        (lambda: ia.discover.heuristics(LOG, dependency_threshold=3), "dependency_threshold"),
        (lambda: ia.discover.heuristics(LOG, and_threshold=-1), "and_threshold"),
        (lambda: ia.discover.heuristics(LOG, min_edge_count=0), "min_edge_count"),
        (lambda: ia.discover.process_map(LOG, paths=7), "paths must be a share"),
        (lambda: reachability_graph(NET, max_states=0), "max_states must be at least 1, got 0"),
        (lambda: reachability_graph(NET).traces(max_length=-1), "max_length must not be negative"),
    ],
)
def test_a_bad_option_value_is_an_option_error(call: Callable[[], object], message: str) -> None:
    with pytest.raises(ia.OptionError, match=message) as caught:
        call()
    assert isinstance(caught.value, ia.IntarsiaError)
    assert isinstance(caught.value, ValueError)  # as before


def unbounded() -> ia.PetriNet:
    return ia.PetriNet(["p"], ["a"], [("a", "p")])  # a fires forever


def test_a_state_space_over_budget_is_a_search_budget_error() -> None:
    with pytest.raises(ia.SearchBudgetError, match="max_states") as caught:
        reachability_graph(unbounded(), max_states=50)
    assert isinstance(caught.value, StateBudgetError)
    assert isinstance(caught.value, ia.ModelError)  # as before
    with pytest.raises(ia.SearchBudgetError, match="max_states"):
        to_dfg(NET, max_states=2)
    system = reachability_graph(ia.convert.to_petri(ia.loop("a", "b")))
    with pytest.raises(ia.SearchBudgetError, match="limit"):
        system.traces(max_length=60, limit=10)


def test_checking_a_net_for_bpmn_stops_on_its_budget() -> None:
    net = ia.discover.alpha(LOG)  # not free-choice: its diagram has to be played through
    with pytest.raises(ia.SearchBudgetError, match=r"to_bpmn\(net, max_states=\.\.\.\)") as caught:
        to_bpmn(net, max_states=3)
    assert "free-choice" in str(caught.value)
    with pytest.raises(ia.ModelError, match="can no longer finish") as refused:
        to_bpmn(net)
    assert not isinstance(refused.value, ia.SearchBudgetError)


def test_reprs_count_with_the_right_number() -> None:
    assert repr(reachability_graph(ia.convert.to_petri(ia.seq("a")))) == (
        "TransitionSystem(2 states · 1 step · 1 final)"
    )
    assert repr(to_bpmn(ia.seq("a"))) == "BPMN(1 task · 0 gateways · 2 flows)"
