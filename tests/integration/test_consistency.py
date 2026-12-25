"""The same number computed by different modules is the same number."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import intarsia as ia
from intarsia.experiment import compare_logs, conversion, count, duration, reach, time_between

HOUR = 3600.0


@pytest.fixture(scope="module")
def log() -> ia.EventLog:
    return ia.datasets.order_to_cash(n_cases=400)


def test_case_durations_agree_everywhere(log: ia.EventLog) -> None:
    seconds = log.case_durations()
    assert np.array_equal(ia.stats.case_durations(log), seconds)
    assert np.array_equal(ia.stats.case_table(log)["duration"], seconds)
    assert np.allclose(duration()(log), seconds)

    summary = ia.stats.summary(log).row(0)
    assert summary["median_duration"] == pytest.approx(float(np.median(seconds)))
    assert summary["mean_duration"] == pytest.approx(float(seconds.mean()))
    quantiles = ia.stats.duration_quantiles(log)
    median = quantiles["duration"][quantiles["quantile"] == 0.5][0]
    assert median == pytest.approx(float(np.median(seconds)))

    compared = compare_logs(log, log, metrics=[duration()], seed=1).table().row(0)
    assert compared["unit"] == "seconds"
    assert compared["control"] == pytest.approx(float(seconds.mean()))


def test_durations_are_seconds_in_every_module() -> None:
    log = ia.EventLog.from_text("abc*4", start="2024-01-01", step="1h")
    assert np.allclose(log.case_durations(), 2 * HOUR)
    assert ia.stats.summary(log).row(0)["median_duration"] == 2 * HOUR
    assert np.allclose(ia.stats.time_between(log, source="a", target="c"), 2 * HOUR)
    assert np.allclose(ia.stats.transition_times(log)["duration"], HOUR)
    assert np.allclose(ia.stats.bottlenecks(log)["mean_duration"], HOUR)
    assert np.allclose(ia.stats.directly_follows(log)["mean_duration"], HOUR)
    assert np.allclose(ia.stats.temporal_profile(log)["mean_duration"], [HOUR, 2 * HOUR, HOUR])
    graph = ia.discover.dfg(log)
    assert graph.edge_metrics["mean_duration"]["a", "b"] == HOUR
    assert graph.edge_metrics["median_duration"]["b", "c"] == HOUR
    assert np.allclose(time_between("a", "c")(log), 2 * HOUR)
    assert np.allclose(ia.predict.remaining_time(log)[::3], 2 * HOUR)
    rich = ia.prep.enrich(log, features=["elapsed", "remaining", "since_previous"])
    assert np.allclose(rich["remaining"][::3], 2 * HOUR)
    assert np.allclose(rich["elapsed"][2::3], 2 * HOUR)
    assert ia.parse_duration("2h") == 2 * HOUR


def test_dfg_layers_agree_with_the_statistics(log: ia.EventLog) -> None:
    graph = ia.discover.dfg(log, case_frequency=True)
    pairs = ia.stats.directly_follows(log)
    for row in pairs.rows():
        edge = (row["source"], row["target"])
        assert graph.edges[edge] == row["frequency"]
        assert graph.edge_metrics["case_frequency"][edge] == row["cases"]
        assert graph.edge_metrics["mean_duration"][edge] == pytest.approx(row["mean_duration"])
        assert graph.edge_metrics["median_duration"][edge] == pytest.approx(row["median_duration"])
    assert pairs.n_rows == graph.n_edges

    starts = ia.stats.start_activities(log)
    assert dict(zip(starts["activity"].tolist(), starts["cases"].tolist(), strict=True)) == dict(
        graph.start_activities
    )
    ends = ia.stats.end_activities(log)
    assert dict(zip(ends["activity"].tolist(), ends["cases"].tolist(), strict=True)) == dict(
        graph.end_activities
    )


def waiting_and_map(log: ia.EventLog) -> tuple[dict[tuple[str, str], float], dict[Any, float]]:
    slow = ia.stats.bottlenecks(log, k=None)
    table = {(row["source"], row["target"]): row["mean_duration"] for row in slow.rows()}
    return table, dict(ia.discover.dfg(log).edge_metrics["mean_duration"])


def test_bottlenecks_agree_with_the_map_without_start_timestamps() -> None:
    log = ia.datasets.web_shop(n_cases=300)
    assert not log.has_start_timestamps
    table, drawn = waiting_and_map(log)
    assert table.keys() == drawn.keys()
    for edge, seconds in table.items():
        assert seconds == pytest.approx(drawn[edge])


def test_bottlenecks_agree_with_the_map_with_start_timestamps(log: ia.EventLog) -> None:
    """F-003: one name, one number: an arrow's time is the wait before the target starts."""
    assert log.has_start_timestamps
    table, drawn = waiting_and_map(log)
    for edge, seconds in table.items():
        assert seconds == pytest.approx(drawn[edge])


def test_shares_and_counts_of_activities_agree(log: ia.EventLog) -> None:
    frequency = {row["activity"]: row for row in ia.stats.activity_frequency(log).rows()}
    graph = ia.discover.dfg(log, case_frequency=True)
    for activity, row in frequency.items():
        assert graph.activity_counts[activity] == row["events"]
        assert graph.node_metrics["case_frequency"][activity] == row["cases"]
        reached = ia.stats.reaches(log, activity=activity)
        assert int(reached.sum()) == row["cases"]
        assert float(np.mean(reach(activity)(log))) == pytest.approx(row["case_share"])
        assert float(np.mean(count(activity)(log))) == pytest.approx(row["events"] / log.n_cases)
    assert sum(row["event_share"] for row in frequency.values()) == pytest.approx(1.0)


def test_conversion_agrees_between_stats_funnel_and_experiment(log: ia.EventLog) -> None:
    start, goal = "create order", "receive payment"
    share = ia.stats.conversion(log, start=start, goal=goal)
    funnel = ia.stats.funnel(log, steps=[start, goal])
    assert funnel["conversion"][1] == pytest.approx(share)
    assert funnel["cases"][1] == pytest.approx(share * funnel["cases"][0])
    per_case = np.asarray(conversion(start, goal)(log), dtype=float)
    assert float(np.nanmean(per_case)) == pytest.approx(share)
    compared = compare_logs(log, log, metrics=[conversion(start, goal)], seed=1).table().row(0)
    assert compared["control"] == pytest.approx(share)

    window = "5d"
    within = ia.stats.conversion(log, start=start, goal=goal, within=window)
    seconds = ia.stats.time_between(log, source=start, target=goal)
    assert within == pytest.approx(float(np.mean(seconds <= ia.parse_duration(window))))
    assert within == pytest.approx(
        float(np.nanmean(np.asarray(conversion(start, goal, within=window)(log), dtype=float)))
    )


def test_variant_numbers_agree(log: ia.EventLog) -> None:
    table = ia.stats.variants(log)
    assert int(table["cases"].sum()) == log.n_cases
    assert table["share"].sum() == pytest.approx(1.0)
    assert table["cumulative_share"][-1] == pytest.approx(1.0)
    counts = sorted(log.to_variants().values(), reverse=True)
    assert table["cases"].tolist() == counts

    top = ia.filters.top_variants(log, k=3)
    assert top.n_cases == sum(counts[:3])
    assert top.n_cases / log.n_cases == pytest.approx(table["cumulative_share"][2])
    covered = ia.filters.variant_coverage(log, fraction=0.8)
    needed = int(np.searchsorted(table["cumulative_share"], 0.8 - 1e-12)) + 1
    assert covered.n_cases == sum(counts[:needed])

    axes = ia.plot.variants_chart(log, k=3)
    percent = round(100 * table["cumulative_share"][2])
    assert f"{percent}%" in axes.get_title(loc="left")


def test_charts_show_the_numbers_of_the_statistics(log: ia.EventLog) -> None:
    frequency = ia.stats.activity_frequency(log)
    axes = ia.plot.activity_chart(log)
    drawn = sorted(round(patch.get_width()) for patch in axes.patches if patch.get_width() > 0)
    assert drawn == sorted(frequency["events"].tolist())

    steps = ["create order", "ship order", "receive payment"]
    funnel = ia.stats.funnel(log, steps=steps)
    axes = ia.plot.funnel_chart(log, steps=steps)
    texts = " ".join(text.get_text() for text in axes.texts)
    for cases in funnel["cases"].tolist():
        assert f"{cases:,}" in texts


def test_process_map_labels_are_the_dfg_numbers(log: ia.EventLog) -> None:
    graph = ia.discover.dfg(log)
    svg = ia.plot.process_map(log, max_nodes=None).to_svg()
    for frequency in set(graph.edges.values()) | set(graph.activity_counts.values()):
        assert f">{frequency:,}<" in svg


def test_fitness_metric_in_an_experiment_is_the_conformance_number(log: ia.EventLog) -> None:
    flow = ia.filters.top_variants() | ia.discover.inductive()
    run = ia.experiment.Experiment(
        flow,
        logs=log,
        params={"top_variants.k": [1, 2, 4]},
        metrics={"fitness": ia.conform.fitness, "precision": ia.conform.precision},
    ).run()
    assert not any(run.table()["error"].tolist())
    for k, fitness, precision in zip(
        run.table()["top_variants.k"].tolist(),
        run.table()["fitness"].tolist(),
        run.table()["precision"].tolist(),
        strict=True,
    ):
        tree = log | flow.with_params(k=k)
        assert fitness == pytest.approx(ia.conform.fitness(log, model=tree))
        assert precision == pytest.approx(float(ia.conform.precision(log, model=tree)))


def test_alignment_and_quality_report_the_same_fitness(dataset: ia.EventLog) -> None:
    model = ia.discover.heuristics(dataset)
    aligned = ia.conform.alignments(dataset, model=model)
    assert ia.conform.fitness(dataset, model=model) == pytest.approx(aligned.fitness)
    quality = ia.conform.quality(dataset, model=model).row(0)
    assert quality["fitness"] == pytest.approx(aligned.fitness)
    assert quality["precision"] == pytest.approx(float(ia.conform.precision(dataset, model=model)))
    assert quality["simplicity"] == pytest.approx(ia.conform.simplicity(model))
    table = aligned.table()
    assert int(table["cost"].sum()) == aligned.cost
    assert table.n_rows == dataset.n_cases


def test_ocel_projection_is_the_dfg_of_the_flattened_log() -> None:
    ocel = ia.ocel.datasets.order_management()
    graph = ia.ocel.discover_ocdfg(ocel)
    for object_type in ocel.object_types:
        flat = ia.ocel.flatten(ocel, object_type=object_type)
        assert graph.project(object_type) == ia.DFG.from_log(flat)
        stats = ia.ocel.object_type_stats(ocel)
        objects = stats["objects"][stats["object_type"] == object_type][0]
        assert flat.n_cases <= objects
