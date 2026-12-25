"""One rule for arms, names, units and result objects in all functions of the subpackage."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import intarsia as ia
from intarsia.experiment import (
    Experiment,
    ab_test,
    case_length,
    compare_funnel,
    compare_logs,
    compare_process,
    conversion,
    duration,
    process_differences,
    reach,
    segment_test,
    service_time,
    time_between,
    waiting_time,
)

OLD = ia.EventLog.from_text(
    "view cart pay*30, view cart*30, view*40", start="2024-01-01", step="1h"
)
NEW = ia.EventLog.from_text(
    "view cart pay*45, view cart*20, view*35", start="2024-01-01", step="2h"
)
OLD, NEW = (
    log.with_case_attr("device", np.array(["phone", "web"])[np.arange(100) % 2])
    for log in (OLD, NEW)
)


def merged(first: Any, second: Any) -> ia.EventLog:
    log = ia.concat([OLD, NEW], keys=["x", "y"], key_name="side")
    names = np.array([first, second], dtype=object)
    return log.with_case_attr("arm", names[(log.case_attr("side") == "y").astype(int)].tolist())


def arms_of(result: Any) -> list[str]:
    return [n for n, _ in result.arms] if hasattr(result, "arms") else list(result.meta["arms"])


FUNCTIONS: dict[str, Callable[..., Any]] = {
    "ab_test": lambda logs, **k: ab_test(logs, metrics=[duration(), reach("pay")], seed=1, **k),
    "compare_funnel": lambda logs, **k: compare_funnel(logs, steps=["view", "cart", "pay"], **k),
    "segment_test": lambda logs, **k: segment_test(
        logs, segment="device", metrics=reach("pay"), seed=1, **k
    ),
    "compare_process": compare_process,
}


@pytest.mark.parametrize("name", FUNCTIONS)
def test_control_of_one_log_is_only_guessed_from_telling_names(name: str) -> None:
    function = FUNCTIONS[name]
    telling = [
        ("control", "a new page"), ("Baseline", "a"), ("ctrl", "b"), ("A", "B"), ("a", "b"),
        (False, True), (0, 1), ("off", "on"), ("before", "after"), ("Old", "New"),
    ]  # fmt: skip
    for control, treatment in telling:
        assert arms_of(function(merged(control, treatment))) == [str(control), str(treatment)]
    for pair in [
        ("green", "blue"), ("old page", "new page"), (2023, 2024), ("A", "C"), ("a", "treatment"),
        ("control", "baseline"), ("before", "new"), ("1", "2"), ("A", "a"),
    ]:  # fmt: skip
        with pytest.raises(ia.OptionError) as error:
            function(merged(*pair))
        assert f"control={str(pair[0])!r}" in str(error.value)
        assert f"control={str(pair[1])!r}" in str(error.value)
        assert arms_of(function(merged(*pair), control=pair[1])) == [str(pair[1]), str(pair[0])]


@pytest.mark.parametrize("name", FUNCTIONS)
def test_one_log_a_sequence_and_a_mapping_mean_the_same(name: str) -> None:
    function = FUNCTIONS[name]
    one = function(merged("A", "B"))
    many = [function([OLD, NEW]), function({"A": OLD, "B": NEW})]
    for other in many:
        if isinstance(one, ia.DFG):
            assert one.node_table().equals(other.node_table(), rtol=1e-9)
            assert one.to_table().equals(other.to_table(), rtol=1e-9)
            assert one.meta["arms"] == other.meta["arms"]
        else:
            assert other == one
    # The first of several logs is the control, whatever the names suggest.
    assert arms_of(function({"new": NEW, "control": OLD})) == ["new", "control"]
    assert arms_of(function({"new": NEW, "control": OLD}, control="control"))[0] == "control"


def test_three_lettered_arms() -> None:
    log = ia.concat([OLD, NEW, NEW], keys=["C", "A", "B"], key_name="arm")
    assert arms_of(ab_test(log, metrics=case_length())) == ["A", "B", "C"]
    log = ia.concat([OLD, NEW, NEW], keys=["x", "A", "B"], key_name="arm")
    with pytest.raises(ia.OptionError, match="control="):
        ab_test(log)


def test_compare_logs_is_ab_test_without_a_planned_split() -> None:
    both = {"A": OLD, "B": NEW}
    assert compare_logs(OLD, NEW, seed=5) == ab_test(both, split=None, seed=5)
    assert compare_logs(OLD, NEW, seed=5).comparisons == ab_test(both, seed=5).comparisons


def test_the_sample_ratio_check_of_a_funnel_can_be_changed_or_switched_off() -> None:
    part = NEW.head(20)
    steps = ["view", "cart"]
    assert not compare_funnel([OLD, part], steps=steps).srm_ok
    assert compare_funnel([OLD, part], steps=steps, split=None).srm is None
    assert compare_funnel([OLD, part], steps=steps, split={"A": 5, "B": 1}).srm_ok


# ---------------------------------------------------------------------- what results carry


def test_the_difference_graph_says_what_was_compared() -> None:
    diff = compare_process(merged("control", "treatment"))
    assert list(diff.meta["arms"]) == ["control", "treatment"]
    assert diff.meta["by"] == "arm"
    assert compare_process([OLD, NEW]).meta["by"] is None
    units = diff.meta["units"]
    layers = {*diff.edge_metrics, *diff.node_metrics}
    values = {n for n in layers if n.endswith(("_a", "_b", "_delta"))}
    assert set(units) == values
    assert values == layers - {n for n in layers if n.endswith(("_pvalue", "_p_adjusted"))} - {
        "significant"
    }
    expected = {
        "frequency": "count", "per_case": "count", "case_share": "share", "probability": "share",
        "start_share": "share", "mean_duration": "seconds", "median_duration": "seconds",
    }  # fmt: skip
    assert expected.items() <= {n.removesuffix("_delta"): u for n, u in units.items()}.items()
    assert ia.DFG.from_dict(diff.to_dict()).meta == diff.meta
    table = process_differences(diff, metric="mean_duration")
    assert list(table.meta["arms"]) == ["control", "treatment"]
    shares = process_differences(diff)
    for found in (table, shares):
        assert {n: u.difference for n, u in found.row_units.items()} == {
            "a": False,
            "b": False,
            "delta": True,
        }
        assert found.units == {"pvalue": "pvalue", "p_adjusted": "pvalue"}
    # Every step takes an hour in one arm and two in the other.
    assert (table["delta"] == 3600).all()
    assert str(table).count("+1h") == table.n_rows
    assert " pp" in str(shares)


def test_tests_of_a_difference_graph_can_be_chosen() -> None:
    every, one, none = (compare_process([OLD, NEW], tests=t) for t in (None, "case_share", ()))
    assert "significant" not in {*none.edge_metrics, *none.node_metrics}
    assert {n for n in one.edge_metrics if n.endswith("_pvalue")} == {"case_share_pvalue"}
    for name, layer in none.edge_metrics.items():
        assert every.edge_metrics[name] == one.edge_metrics[name] == layer
    assert one.edge_metrics["case_share_pvalue"] == every.edge_metrics["case_share_pvalue"]
    assert process_differences(none)["pvalue"].tolist() != []
    with pytest.raises(ia.OptionError, match="tests"):
        compare_process([OLD, NEW], tests="median_duration")


def test_durations_on_the_map_run_from_completion_to_start() -> None:
    logs = [
        log.with_column("began", log.timestamps - np.timedelta64(m, "m")).with_roles(
            start_timestamp="began"
        )
        for log, m in ((OLD, 10), (NEW, 90))
    ]
    diff = compare_process(logs)
    edge = ("view", "cart")
    assert diff.edge_metrics["mean_duration_a"][edge] == 50 * 60
    assert diff.edge_metrics["mean_duration_b"][edge] == 30 * 60
    # The values and the tests see the same times: equal waits are no difference.
    same = compare_process(
        [logs[0], OLD.with_column("began", OLD.timestamps - np.timedelta64(10, "m")).with_roles(
            start_timestamp="began")]
    )  # fmt: skip
    assert same.edge_metrics["mean_duration_pvalue"][edge] == 1.0


def edges(dfg: ia.DFG) -> int:
    return dfg.n_edges


def test_results_look_alike() -> None:
    grid = Experiment(
        ia.filters.top_variants() | ia.as_piece(ia.DFG.from_log, name="dfg"),
        logs=OLD,
        params={"top_variants.k": [1, 2]},
    ).run()
    assert repr(grid) == "ExperimentResult(2 runs · 1 parameter · 0 metrics)"
    for result in (grid, ab_test([OLD, NEW], metrics=reach("pay"))):
        assert isinstance(result, ia.core.Result)
        assert "\n" not in repr(result)
        assert "<table" in result._repr_html_()
        assert str(result).startswith(repr(result) + "\n")
        assert isinstance(result.table(), ia.Table)
    assert grid.table().units == {"runtime": "seconds"}


def test_tables_carry_units() -> None:
    shares = ab_test([OLD, NEW], metrics=reach("pay")).table()
    assert shares.units == {
        "n_control": "count",
        "n_treatment": "count",
        "lift": "share",
        "pvalue": "pvalue",
        "p_adjusted": "pvalue",
    }
    assert list(shares.meta["arms"]) == ["A", "B"]
    mixed = ab_test([OLD, NEW], metrics=[reach("pay"), duration()]).table()
    assert {n for n, u in mixed.row_units.items() if u.difference} == {
        "difference",
        "ci_low",
        "ci_high",
    }
    assert {n for n, u in mixed.row_units.items() if not u.difference} == {"control", "treatment"}
    shown = str(mixed)
    assert all(text in shown for text in ("30.0%", "45.0%", "+15.0 pp", "1h", "2h"))
    assert mixed["difference"][0] == pytest.approx(0.15)
    assert mixed["unit"].tolist() == ["share", "seconds"]


def test_a_divergence_is_printed_without_a_sign() -> None:
    table = ab_test([OLD, NEW], metrics=["variants", reach("pay")], seed=1).table()
    assert table["difference"][0] > 0
    shown = table.select("metric", "unit", "difference").to_text().splitlines()
    assert "+" not in next(line for line in shown if line.startswith("variants"))
    assert "+15.0 pp" in next(line for line in shown if line.startswith("reach(pay)"))


def test_a_matrix_of_time_differences_is_written_in_time() -> None:
    plt = pytest.importorskip("matplotlib.pyplot")
    table = process_differences(compare_process([OLD, NEW]), metric="mean_duration")
    ax = ia.plot.matrix_chart(table)
    assert any("+1h" in text.get_text() for text in ax.texts)
    plt.close("all")


def test_results_draw_themselves() -> None:
    plt = pytest.importorskip("matplotlib.pyplot")
    result = ab_test([OLD, NEW], metrics=reach("pay"))
    assert result.plot(title="Paid").get_title(loc="left") == "Paid"
    plt.close("all")


# ---------------------------------------------------------------------- activity names


def test_unknown_activities_give_one_warning_and_absent_ones_none() -> None:
    names = [reach("pya"), time_between("view", "crat"), conversion("view", "pay")]
    with pytest.warns(ia.MissingActivityWarning) as caught:
        ab_test([OLD, NEW], metrics=names)
    assert len(caught) == 1
    assert "'pya', 'crat'" in str(caught[0].message)
    assert caught[0].filename == __file__
    for call in (
        lambda: ab_test([OLD, NEW], metrics=ia.stats.conversion(start="viw", goal="pay")),
        lambda: ab_test([OLD, NEW], metrics=reach("pay").after(ia.filters.contains(activity="x"))),
        lambda: segment_test([OLD, NEW], segment="device", metrics=reach("x")),
        lambda: compare_funnel([OLD, NEW], steps=["view", ("pay", "x")]),
        lambda: reach("x")(OLD),
    ):
        with pytest.warns(ia.MissingActivityWarning) as caught:
            call()
        assert len(caught) == 1
    # Warnings are errors in this test suite: an activity of one arm alone is silent, also
    # in the resamples of a number per log.
    only = ia.EventLog.from_text("view help*50, view*50", start="2024-01-01", step="1h")
    numbers = [reach("help"), time_between("view", "help"), conversion("help", "pay")]
    ab_test([OLD, only], metrics=[*numbers, ia.stats.conversion(start="view", goal="help")])
    compare_funnel([OLD, only], steps=["view", "help"])


# ---------------------------------------------------------------------- time per activity


def test_times_of_one_activity_agree_with_the_statistics() -> None:
    rng = np.random.default_rng(4)
    log = ia.EventLog.from_text("a b c b*20, b a*15, a c*5", start="2024-01-01", step="1h")
    work = rng.integers(0, 100, log.n_events).astype("timedelta64[m]")  # some overlap
    start = log.timestamps - work
    start[::7] = np.datetime64("NaT", "ns")
    timed = log.with_column("began", start).with_roles(start_timestamp="began")
    for metric, table in (
        (service_time("b", agg="sum"), ia.stats.service_times(timed)),
        (waiting_time("b", agg="sum"), ia.stats.waiting_times(timed)),
    ):
        row = next(r for r in table.rows() if r["activity"] == "b")
        assert np.nansum(metric(timed)) == pytest.approx(row["total_duration"])
    plain = next(r for r in ia.stats.waiting_times(log).rows() if r["activity"] == "b")
    assert np.nansum(waiting_time("b", agg="sum")(log)) == pytest.approx(plain["total_duration"])
    # Two visits of the same length are one mean, and twice as much in total.
    once = ia.EventLog.from_text("a b a b", start="2024-01-01", step="1h")
    assert waiting_time("b")(once).tolist() == [3600]
    assert waiting_time("b", agg="sum")(once).tolist() == [7200]
    assert np.isnan(waiting_time("a")(ia.EventLog.from_text("a b", start="2024-01-01"))).all()
    assert service_time("b", stat="median").name == "service time of b (median)"
    with pytest.raises(ia.MissingRoleError, match="start timestamps"):
        service_time("b")(log)
    with pytest.raises(ia.MissingRoleError):
        waiting_time("b")(ia.EventLog.from_text("a b"))
    with pytest.raises(ia.OptionError, match="agg"):
        waiting_time("b", agg="max")  # type: ignore[arg-type]
