"""Pieces across modules: everything that takes a log composes, pickles and re-parameterizes."""

from __future__ import annotations

import importlib
import inspect
import pickle
from typing import Any

import pytest

import intarsia as ia
from intarsia import filters as f
from intarsia import simulate as sim
from intarsia.core.piece import PieceFactory
from intarsia.testing import assert_log_equal, assert_table_equal

MODULES = (
    "stats",
    "filters",
    "prep",
    "org",
    "discover",
    "convert",
    "conform",
    "predict",
    "simulate",
    "experiment",
    "plot",
    "plot.charts",
    "ocel",
)
SUBJECTS = ("EventLog", "OCEL", "PetriNet", "ProcessTree", "DFG", "HeuristicsNet", "Model")

#: Public functions whose first argument is a log or a model and that are not pieces, with
#: the reason. Anything else that is not a piece fails the test below.
NOT_A_PIECE = {
    "experiment.compare_logs": "takes two logs",
    "simulate.evaluate": "takes two logs",
    "plot.activity_colors": "returns the color registry, not a result of the log",
    "plot.charts.activity_colors": "returns the color registry, not a result of the log",
    "simulate.drift": "takes a Process",
    "simulate.repeat": "builds a part of a flow, it is not an operation on a model",
    "ocel.write": "writer",
    "ocel.write_json": "writer",
    "ocel.write_sqlite": "writer",
    "ocel.write_xml": "writer",
}
#: Single-subject functions that should be pieces and are not (none since the fix round).
KNOWN_GAPS: dict[str, str] = {}


def public_functions() -> list[tuple[str, Any]]:
    found = []
    for name in MODULES:
        module = importlib.import_module(f"intarsia.{name}")
        for attribute in module.__all__:
            found.append((f"{name}.{attribute}", getattr(module, attribute)))
    return found


def takes_a_subject(function: Any) -> bool:
    parameters = list(inspect.signature(function).parameters.values())
    if not parameters:
        return False
    annotation = str(parameters[0].annotation)
    return any(subject in annotation for subject in SUBJECTS)


def test_every_function_of_a_log_or_model_is_a_piece() -> None:
    offenders = []
    for name, function in public_functions():
        if isinstance(function, PieceFactory) or not inspect.isfunction(function):
            continue
        if takes_a_subject(function) and name not in NOT_A_PIECE and name not in KNOWN_GAPS:
            offenders.append(name)
    assert offenders == []


@pytest.mark.parametrize("name", sorted({**NOT_A_PIECE, **KNOWN_GAPS}))
def test_the_exceptions_are_still_exceptions(name: str) -> None:
    """Flips when a function becomes a piece: then remove its entry from the list."""
    module, _, attribute = name.rpartition(".")
    function = getattr(importlib.import_module(f"intarsia.{module}"), attribute)
    assert not isinstance(function, PieceFactory), f"{name} is a piece now"


def test_a_pipeline_can_end_in_a_picture_of_any_model(requests_log: ia.EventLog) -> None:
    """F-005: every drawing is a piece."""
    drawn = requests_log | ia.discover.inductive() | ia.plot.process_tree()
    assert "<svg" in drawn.to_svg()
    net = requests_log | ia.discover.inductive() | ia.convert.to_petri()
    assert "<svg" in (net | ia.plot.petri_net()).to_svg()
    assert "<svg" in (requests_log | ia.org.handover_of_work() | ia.plot.network()).to_svg()
    assert "<svg" in (requests_log | ia.discover.dfg() | ia.plot.process_map()).to_svg()
    ocel = ia.ocel.datasets.order_management()
    assert "<svg" in (ocel | ia.ocel.discover_ocdfg() | ia.plot.ocdfg()).to_svg()
    experiment = ia.datasets.ab_test_example(n_cases=400)
    assert "<svg" in (experiment | ia.plot.difference_map(by="arm")).to_svg()


def test_a_pipeline_ends_in_a_process_map_or_a_chart(requests_log: ia.EventLog) -> None:
    diagram = requests_log | f.top_variants(k=3) | ia.plot.process_map(metric="median_duration")
    assert "<svg" in diagram.to_svg()
    axes = requests_log | f.top_variants(k=3) | ia.plot.variants_chart(k=2)
    assert axes.get_title(loc="left")


def test_eager_and_deferred_calls_agree(requests_log: ia.EventLog) -> None:
    log = requests_log
    assert_log_equal(log | f.top_variants(k=2), f.top_variants(log, k=2))
    assert_table_equal(log | ia.stats.variants(), ia.stats.variants(log))
    assert (log | ia.discover.inductive(noise=0.2)) == ia.discover.inductive(log, noise=0.2)
    tree = ia.discover.inductive(log)
    assert (log | ia.conform.fitness(model=tree)) == ia.conform.fitness(log, model=tree)
    assert (tree | ia.convert.to_petri()) == ia.convert.to_petri(tree)
    assert log.pipe(f.top_variants(k=2)).n_cases == f.top_variants(log, k=2).n_cases


def cross_module_pipelines() -> dict[str, Any]:
    tree = ia.discover.inductive(ia.datasets.request_handling())
    return {
        "filters-discover-convert": f.top_variants(k=3)
        | ia.discover.inductive(noise=0.1)
        | ia.convert.to_petri(),
        "prep-filters-stats": ia.prep.collapse_repeats()
        | f.case_length(min=2)
        | ia.stats.variants(),
        "simulate-discover": sim.add_noise(swap=0.1, seed=1) | ia.discover.dfg(),
        "filters-conform": f.top_variants(k=4) | ia.conform.fitness(model=tree),
        "filters-rules": f.case_length(min=1)
        | ia.conform.rules.check(rules=[ia.conform.rules.starts_with("register request")]),
        "filters-plot": f.top_variants(k=2) | ia.plot.process_map(metric="median_duration"),
        "filters-chart": f.top_variants(k=4) | ia.plot.variants_chart(k=3),
        "simulate-fit": f.top_variants(k=4) | sim.fit(flow="markov"),
        "predict": f.case_length(min=2) | ia.predict.fit(model=ia.predict.Markov()),
        "discover-conform": ia.discover.heuristics() | ia.conform.soundness(),
        "org": f.top_variants(k=5) | ia.org.handover_of_work(),
    }


PIPELINES = cross_module_pipelines()


@pytest.mark.parametrize("name", list(PIPELINES))
def test_cross_module_pipelines_run_pickle_and_keep_their_parameters(
    name: str, requests_log: ia.EventLog
) -> None:
    pipeline = PIPELINES[name]
    result = requests_log | pipeline
    assert result is not None

    restored = pickle.loads(pickle.dumps(pipeline))
    assert restored == pipeline
    assert repr(restored) == repr(pipeline)
    assert restored.get_params(defaults=True).keys() == pipeline.get_params(defaults=True).keys()

    everything = pipeline.get_params(defaults=True)
    assert set(pipeline.get_params()) <= set(everything)
    again = pipeline.with_params(everything)
    assert repr(again.with_params(pipeline.get_params())) == repr(again)
    assert again.names == pipeline.names


def test_pickled_pipelines_give_the_same_result(requests_log: ia.EventLog) -> None:
    for name in ("filters-discover-convert", "prep-filters-stats", "simulate-discover"):
        pipeline = PIPELINES[name]
        restored = pickle.loads(pickle.dumps(pipeline))
        before, after = requests_log | pipeline, requests_log | restored
        if isinstance(before, ia.Table):
            assert_table_equal(after, before)
        else:
            assert after == before


def test_with_params_changes_exactly_what_was_asked(requests_log: ia.EventLog) -> None:
    pipeline = f.top_variants(k=1) | ia.discover.inductive(noise=0.0)
    wider = pipeline.with_params({"top_variants.k": 3, "inductive.noise": 0.2})
    assert wider.get_params() == {"top_variants.k": 3, "inductive.noise": 0.2}
    assert pipeline.get_params() == {"top_variants.k": 1, "inductive.noise": 0.0}  # immutable
    assert pipeline.with_params(k=3).get_params()["top_variants.k"] == 3  # bare name
    with pytest.raises(ia.PieceError, match="top_variants.k"):
        pipeline.with_params(kk=2)
    assert (requests_log | wider) == ia.discover.inductive(
        f.top_variants(requests_log, k=3), noise=0.2
    )


def test_a_wrong_order_of_steps_is_explained(requests_log: ia.EventLog) -> None:
    with pytest.raises(ia.PieceError, match="order of the steps"):
        requests_log | ia.stats.variants() | f.top_variants(k=2)  # type: ignore[operator]
    with pytest.raises(ia.PieceError, match="keyword-only"):
        ia.stats.funnel(requests_log, ["register request"])  # type: ignore[call-overload]


def test_a_positional_option_in_a_deferred_call_names_the_keyword() -> None:
    """F-004: the error names the keyword to write."""
    cases = {
        "top_variants(k=5)": lambda: f.top_variants(5),  # type: ignore[call-overload]
        "contains(": lambda: f.contains("decide"),  # type: ignore[call-overload]
        "sessionize(gap=": lambda: ia.prep.sessionize("30min"),  # type: ignore[call-overload]
        "variant_coverage(fraction=0.8)": lambda: f.variant_coverage(0.8),  # type: ignore[call-overload]
    }
    for expected, call in cases.items():
        with pytest.raises(ia.PieceError) as caught:
            call()
        assert expected in str(caught.value), str(caught.value)
        assert "order of the steps" not in str(caught.value)


def test_plain_functions_join_a_pipeline_through_as_piece(requests_log: ia.EventLog) -> None:
    n_events = ia.as_piece(lambda log: log.n_events, name="n_events")
    assert (requests_log | f.top_variants(k=1) | n_events) == 10
    assert (requests_log | ia.as_piece(ia.DFG.from_log)).n_cases == requests_log.n_cases
