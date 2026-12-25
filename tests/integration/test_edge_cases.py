"""Unusual logs through the whole pipeline: it works, or it says clearly why not."""

from __future__ import annotations

import pathlib
import xml.dom.minidom
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import intarsia as ia
from intarsia import filters as f
from intarsia import simulate as sim
from intarsia.testing import assert_log_equal

plt = pytest.importorskip("matplotlib.pyplot")

START = "2024-01-01"


def order_only() -> ia.EventLog:
    return ia.EventLog.from_text("abcd*3, acbd*2, aed")


def single_case() -> ia.EventLog:
    return ia.EventLog.from_text("abc", start=START)


def single_event() -> ia.EventLog:
    return ia.EventLog.from_text("a", start=START)


def one_activity() -> ia.EventLog:
    return ia.EventLog.from_text("a, aa, aaa*2", start=START)


def hangul() -> ia.EventLog:
    traces = [["접수", "서류 검토", "승인"], ["접수", "반려"], ["접수", "서류 검토", "반려"]]
    return ia.EventLog.from_traces(traces, start=START)


def emoji() -> ia.EventLog:
    return ia.EventLog.from_traces(
        [["start 🚀", "check 🔍", "done ✅"], ["start 🚀", "done ✅"]], start=START
    )


def duplicate_timestamps() -> ia.EventLog:
    return ia.as_log(
        {"case_id": [1, 1, 1, 2, 2], "activity": list("abcab"), "timestamp": [START] * 5}
    )


def integer_ids() -> ia.EventLog:
    return ia.as_log(
        {
            "case_id": [10, 10, 2, 2, 3],
            "activity": list("ababa"),
            "timestamp": ["2024-01-01", "2024-01-02", "2024-01-01", "2024-01-03", "2024-01-02"],
        }
    )


def string_ids() -> ia.EventLog:
    return ia.as_log(
        {
            "case_id": ["10", "10", "2", "2", "3"],
            "activity": list("ababa"),
            "timestamp": ["2024-01-01", "2024-01-02", "2024-01-01", "2024-01-03", "2024-01-02"],
        }
    )


def long_trace() -> ia.EventLog:
    return ia.EventLog.from_traces([list("abc") * 2000, list("abc") * 3], start=START, step="1s")


def markup_labels() -> ia.EventLog:
    traces = [["a<b>&\"c'", "x\ny", " ", "tau", "->", "X('a')"], ["a<b>&\"c'", "tau"]]
    return ia.EventLog.from_traces(traces, start=START)


EDGE_LOGS: dict[str, Callable[[], ia.EventLog]] = {
    "order_only": order_only,
    "single_case": single_case,
    "single_event": single_event,
    "one_activity": one_activity,
    "hangul": hangul,
    "emoji": emoji,
    "duplicate_timestamps": duplicate_timestamps,
    "integer_ids": integer_ids,
    "string_ids": string_ids,
    "long_trace": long_trace,
    "markup_labels": markup_labels,
}


@pytest.fixture(params=list(EDGE_LOGS))
def edge(request: pytest.FixtureRequest) -> ia.EventLog:
    return EDGE_LOGS[request.param]()


def well_formed(svg: str) -> None:
    xml.dom.minidom.parseString(svg)


# --- operations that need nothing but cases and activities ---------------------------------


def test_statistics_and_filters(edge: ia.EventLog) -> None:
    assert ia.stats.variants(edge)["cases"].sum() == edge.n_cases
    assert ia.stats.activity_frequency(edge)["events"].sum() == edge.n_events
    assert ia.stats.summary(edge).row(0)["cases"] == edge.n_cases
    assert edge.describe().n_rows >= 4
    assert ia.stats.case_table(edge).n_rows == edge.n_cases
    assert ia.stats.rework(edge).n_rows == edge.n_activities
    first = edge.activities[0]
    assert ia.stats.funnel(edge, steps=[first])["cases"][0] <= edge.n_cases
    assert f.top_variants(edge, k=1).n_cases >= 1
    assert f.contains(edge, activity=first).n_cases >= 1
    assert f.prefix(edge, n=1).n_events == edge.n_cases
    assert_log_equal(f.case_length(edge, min=1), edge)
    assert len(edge._repr_html_()) > 0


def test_discovery_conversion_and_conformance(edge: ia.EventLog) -> None:
    graph = ia.discover.dfg(edge)
    assert graph.n_cases == edge.n_cases
    tree = ia.discover.inductive(edge)
    net = ia.convert.to_petri(tree)
    assert ia.conform.soundness(net).sound
    assert ia.conform.fitness(edge, model=tree) == 1.0
    assert ia.conform.fitness(edge, model=tree, method="token_replay") == 1.0
    assert ia.conform.fitness(edge, model=graph) == 1.0
    for model in (ia.discover.heuristics(edge), ia.discover.alpha(edge)):
        assert 0.0 <= ia.conform.fitness(edge, model=model, method="token_replay") <= 1.0
    assert ia.ProcessTree.parse(str(tree)) == tree
    quality = ia.conform.quality(edge, model=tree).row(0)
    assert all(0.0 <= value <= 1.0 for value in quality.values())


def test_diagrams_are_valid_svg(edge: ia.EventLog) -> None:
    tree = ia.discover.inductive(edge)
    well_formed(ia.plot.process_map(edge, max_nodes=None).to_svg())
    well_formed(ia.plot.process_map(ia.discover.heuristics(edge)).to_svg())
    well_formed(ia.plot.process_tree(tree, max_nodes=None).to_svg())
    well_formed(ia.plot.petri_net(ia.convert.to_petri(tree), max_nodes=None).to_svg())
    well_formed(ia.plot.difference_map(edge, edge).to_svg())
    assert "<script" in ia.plot.process_map(edge, max_nodes=None).to_html()


def test_files_round_trip(edge: ia.EventLog, tmp_path: pathlib.Path) -> None:
    for extension in ("xes", "parquet", "json", "arrow"):
        path = tmp_path / f"log.{extension}"
        ia.io.write(edge, path)
        assert_log_equal(ia.io.read(path), edge)
    assert_log_equal(ia.as_log(edge.to_arrow()), edge)
    path = tmp_path / "log.csv"
    ia.write_csv(edge, path)
    assert ia.read_csv(path).to_variants() == edge.to_variants()


def test_simulation_and_prediction(edge: ia.EventLog) -> None:
    played = sim.play_out(ia.discover.dfg(edge), n_cases=5, seed=1, max_length=20_000)
    assert set(played.activities) <= set(edge.activities)
    prefixes = ia.predict.prefixes(edge)
    assert prefixes.n_cases == edge.n_events
    model = ia.predict.Markov().fit(edge)
    assert model.predict_proba(edge).shape[0] == edge.n_events


# --- operations that need time -------------------------------------------------------------

TIMED: dict[str, Callable[[ia.EventLog], Any]] = {
    "bottlenecks": lambda log: ia.stats.bottlenecks(log),
    "duration_quantiles": lambda log: ia.stats.duration_quantiles(log),
    "sessionize": lambda log: ia.prep.sessionize(log, gap="30min"),
    "enrich": lambda log: ia.prep.enrich(log),
    "time_range": lambda log: f.time_range(log, start=START),
    "dotted_chart": lambda log: ia.plot.dotted_chart(log),
    "duration_chart": lambda log: ia.plot.duration_chart(log),
    "timeseries_chart": lambda log: ia.plot.timeseries_chart(log),
    "weekday_hour_heatmap": lambda log: ia.plot.weekday_hour_heatmap(log),
    "animate": lambda log: ia.plot.animate(log).to_svg(),
    "fit": lambda log: sim.fit(log),
}


#: These also work on an order-only log (positions instead of times, an untimed twin).
ORDER_IS_ENOUGH = ("enrich", "fit")


@pytest.mark.draws_korean
@pytest.mark.parametrize("operation", list(TIMED))
def test_time_based_operations(edge: ia.EventLog, operation: str) -> None:
    if not edge.has_timestamps and operation not in ORDER_IS_ENOUGH:
        with pytest.raises(ia.MissingRoleError, match="timestamp"):
            TIMED[operation](edge)
        return
    if "🚀" in edge.activities[-1] and operation.endswith("chart"):
        pytest.skip("matplotlib has no emoji glyphs in its default fonts; SVG is tested above")
    assert TIMED[operation](edge) is not None


def test_charts_without_time_work_on_order_only_logs() -> None:
    log = order_only()
    assert ia.plot.variants_chart(log).get_title(loc="left")
    assert ia.plot.activity_chart(log).get_title(loc="left")
    assert ia.plot.dotted_chart(log, x="index") is not None
    assert ia.plot.matrix_chart(log) is not None


@pytest.mark.draws_korean
def test_hangul_labels_survive_every_output(tmp_path: pathlib.Path) -> None:
    log = hangul()
    svg = ia.plot.process_map(log).to_svg()
    assert "서류 검토" in svg
    assert "접수" in svg
    ia.plot.process_map(log).save(tmp_path / "map.png")
    ia.plot.process_map(log).save(tmp_path / "map.pdf")
    assert (tmp_path / "map.png").stat().st_size > 1000
    figure = ia.plot.summary_figure(log, title="심사 프로세스")
    figure.savefig(tmp_path / "summary.png")
    labels = [text.get_text() for axes in figure.axes for text in axes.texts]
    assert any("접수" in label for label in labels)
    assert "서류 검토" in str(ia.discover.inductive(log))
    assert "서류 검토" in ia.plot.animate(log).to_svg()
    plt.close(figure)


def test_integer_and_string_case_ids_describe_the_same_process() -> None:
    numbers, text = integer_ids(), string_ids()
    assert numbers.case_ids.dtype.kind == "i"
    assert text.case_ids.dtype.kind == "U"
    assert numbers.case_ids.tolist() == [2, 3, 10]  # numeric order
    assert text.case_ids.tolist() == ["10", "2", "3"]  # text order
    assert numbers.to_variants() == text.to_variants()
    assert ia.discover.dfg(numbers) == ia.discover.dfg(text)
    assert np.array_equal(np.sort(numbers.case_durations()), np.sort(text.case_durations()))
    assert ia.stats.variants(numbers).equals(ia.stats.variants(text))
    assert f.sample(numbers, n=2, seed=1).n_cases == f.sample(text, n=2, seed=1).n_cases == 2


def test_events_with_equal_timestamps_keep_their_input_order() -> None:
    log = duplicate_timestamps()
    assert log.to_traces() == [("a", "b", "c"), ("a", "b")]
    assert np.all(log.case_durations() == 0.0)
    assert np.all(ia.stats.bottlenecks(log)["mean_duration"] == 0.0)
    import pandas as pd
    import polars as pl

    columns = log.to_columns()
    assert ia.as_log(pd.DataFrame(columns)).to_traces() == log.to_traces()
    assert ia.as_log(pl.DataFrame(columns)).to_traces() == log.to_traces()


def test_a_very_long_trace_goes_through() -> None:
    log = long_trace()
    assert int(log.case_lengths.max()) == 6000
    tree = ia.discover.inductive(log)
    assert ia.conform.token_replay(log, model=tree).fitness == 1.0
    assert ia.conform.alignments(log, model=tree).cost == 0
    assert ia.stats.rework(log)["repetitions"].sum() == 6009 - 3 - 3
    well_formed(ia.plot.process_map(log).to_svg())


# --- a filter that removes everything ------------------------------------------------------


@pytest.fixture
def nothing(requests_log: ia.EventLog) -> ia.EventLog:
    with ia.ignore_missing_activities():  # the name is absent on purpose
        return requests_log | f.contains(activity="no such activity")


def test_an_empty_log_keeps_its_schema(nothing: ia.EventLog, requests_log: ia.EventLog) -> None:
    assert nothing.n_cases == 0
    assert nothing.n_events == 0
    assert nothing.roles == requests_log.roles
    assert nothing.columns == requests_log.columns
    assert nothing.case_columns == requests_log.case_columns
    assert list(nothing.to_pandas().columns) == list(requests_log.to_pandas().columns)
    assert_log_equal(ia.concat([nothing, requests_log]), requests_log)


EMPTY_TABLES: dict[str, Callable[[ia.EventLog], ia.Table]] = {
    "variants": lambda log: ia.stats.variants(log),
    "activity_frequency": lambda log: ia.stats.activity_frequency(log),
    "bottlenecks": lambda log: ia.stats.bottlenecks(log),
    "directly_follows": lambda log: ia.stats.directly_follows(log),
    "case_table": lambda log: ia.stats.case_table(log),
    "rework": lambda log: ia.stats.rework(log),
    "handover_of_work": lambda log: ia.org.handover_of_work(log),
    "start_activities": lambda log: ia.stats.start_activities(log),
}


@pytest.mark.parametrize("name", list(EMPTY_TABLES))
def test_statistics_of_an_empty_log_are_empty_tables_with_the_usual_columns(
    name: str, nothing: ia.EventLog, requests_log: ia.EventLog
) -> None:
    empty, full = EMPTY_TABLES[name](nothing), EMPTY_TABLES[name](requests_log)
    assert empty.n_rows == 0
    assert empty.columns == full.columns


def test_filters_and_preparation_pass_an_empty_log_on(nothing: ia.EventLog) -> None:
    chained = (
        nothing
        | f.top_variants(k=3)
        | f.case_length(min=2)
        | f.time_range(start=START)
        | ia.prep.sessionize(gap="1h")
        | ia.prep.collapse_repeats()
    )
    assert chained.n_cases == 0
    with ia.ignore_missing_activities():
        assert np.isnan(ia.stats.conversion(nothing, start="register request", goal="decide"))
    assert ia.discover.dfg(nothing).n_edges == 0
    assert np.isnan(ia.conform.fitness(nothing, model=ia.seq("a", "b")))


def test_an_empty_log_does_not_call_every_activity_misspelled(nothing: ia.EventLog) -> None:
    """R-001: a log without activities gives no ground to call a name misspelled."""
    assert np.isnan(ia.stats.conversion(nothing, start="register request", goal="decide"))
    assert ia.stats.funnel(nothing, steps=["register request", "decide"]).n_rows == 2
    assert f.contains(nothing, activity="decide").n_cases == 0


NEEDS_CASES: dict[str, Callable[[ia.EventLog], Any]] = {
    "inductive": lambda log: ia.discover.inductive(log),
    "heuristics": lambda log: ia.discover.heuristics(log),
    "alpha": lambda log: ia.discover.alpha(log),
    "variants_chart": lambda log: ia.plot.variants_chart(log),
    "dotted_chart": lambda log: ia.plot.dotted_chart(log),
    "summary_figure": lambda log: ia.plot.summary_figure(log),
    "fit": lambda log: sim.fit(log),
    "markov": lambda log: ia.predict.Markov().fit(log),
    "benchmark": lambda log: ia.predict.benchmark(log),
    "ab_test": lambda log: ia.experiment.compare_logs(log, log, seed=1),
}


@pytest.mark.parametrize("name", list(NEEDS_CASES))
def test_what_needs_cases_refuses_an_empty_log_with_one_kind_of_error(
    name: str, nothing: ia.EventLog
) -> None:
    with pytest.raises(ia.EmptyLogError) as caught:
        NEEDS_CASES[name](nothing)
    message = str(caught.value)
    assert "empty" in message or "no cases" in message or "0" in message or "no prefix" in message


def test_process_map_of_an_empty_log_is_consistent(nothing: ia.EventLog) -> None:
    """F-012: every way to a map of an empty log gives an empty map."""
    assert ia.discover.dfg(nothing).n_edges == 0
    well_formed(ia.plot.process_map(nothing).to_svg())
    assert ia.discover.process_map(nothing).n_edges == 0


def test_an_empty_step_in_an_experiment_is_recorded_not_raised(requests_log: ia.EventLog) -> None:
    flow = f.contains() | ia.discover.inductive()
    experiment = ia.experiment.Experiment(
        flow,
        logs=requests_log,
        params={"contains.activity": ["decide", "no such activity"]},
        metrics={"fitness": ia.conform.fitness},
    )
    with ia.ignore_missing_activities():
        run = experiment.run()
    errors = run.table()["error"].tolist()
    assert not errors[0]
    assert "EmptyLogError" in errors[1]
    assert "inductive" in errors[1]
    assert run.table()["fitness"][0] == 1.0
    assert np.isnan(run.table()["fitness"][1])


def test_the_summary_figure_copes_with_cases_of_one_event() -> None:
    """F-013: a panel without data says so; the figure is still drawn."""
    log = ia.EventLog.from_text("a*3, b", start=START)
    figure = ia.plot.summary_figure(log)
    texts = [text.get_text() for axes in figure.axes for text in axes.texts]
    assert any("no transitions" in text for text in texts)
