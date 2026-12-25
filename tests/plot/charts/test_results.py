"""What `intarsia.experiment` and `intarsia.predict` return can be drawn as it is."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable, Iterator
from dataclasses import replace
from typing import Any

import pytest

pytest.importorskip("matplotlib")

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import intarsia as ia
from intarsia.core import unit_from
from intarsia.experiment import (
    Experiment,
    ab_test,
    compare_funnel,
    compare_process,
    duration,
    process_differences,
    reach,
    segment_test,
    stability,
)
from intarsia.plot import charts as c
from intarsia.viz import get_theme

SHOP = {
    "old": ia.EventLog.from_text("v c p*100, v c*200, v*700", start="2024-01-01", step="1h"),
    "new": ia.EventLog.from_text("v c p*160, v c*140, v*700", start="2024-01-01", step="50min"),
}
METRICS = [reach("p"), reach("c"), duration()]
AB = ab_test(SHOP, metrics=METRICS, control="old", seed=1)
LOG = ia.EventLog.from_text(
    "abcd, axyd, abbcd, " * 25, start="2024-01-01", step="1h", case_step="3h"
)
FLOW = ia.filters.top_variants() | ia.as_piece(ia.DFG.from_log, name="dfg")


def edges(dfg: ia.DFG) -> int:
    return dfg.n_edges


def coverage(dfg: ia.DFG, log: ia.EventLog) -> float:
    return dfg.n_cases / log.n_cases


GRID = Experiment(
    ia.filters.sample(n=10) | FLOW,
    logs=LOG,
    params={"top_variants.k": [1, 2, 3], "sample.n": [20, 60]},
    metrics=[coverage, edges],
    repeats=4,
).run()
ONE = Experiment(FLOW, logs=LOG, params={"top_variants.k": [1, 2]}, metrics=[coverage]).run()
LENGTHS = ia.predict.benchmark(LOG, by="prefix_length", encodings=["last_state"])
MODELS = ia.predict.benchmark(LOG, encodings=["last_state"])
TIMES = ia.predict.benchmark(LOG, task="remaining_time", by="earliness", encodings=["last_state"])

DRAWN: dict[str, Callable[..., Any]] = {
    "forest": lambda **k: c.forest_chart(AB, **k),
    "forest_table": lambda **k: c.forest_chart(AB.table(), **k),
    "forest_some": lambda **k: c.forest_chart(AB.comparisons[:2], **k),
    "forest_differences": lambda **k: c.forest_chart(
        process_differences(compare_process(SHOP)), **k
    ),
    "matrix_differences": lambda **k: c.matrix_chart(
        process_differences(compare_process(SHOP)), **k
    ),
    "matrix_process": lambda **k: c.matrix_chart(
        compare_process(SHOP), metric="mean_duration_delta", **k
    ),
    "matrix_grid": lambda **k: c.matrix_chart(GRID, **k),
    "grid": lambda **k: c.metric_chart(GRID, **k),
    "one": lambda **k: c.metric_chart(ONE, **k),
    "lengths": lambda **k: c.metric_chart(LENGTHS, **k),
    "models": lambda **k: c.metric_chart(MODELS, **k),
    "times": lambda **k: c.metric_chart(TIMES, **k),
}


@pytest.fixture(autouse=True)
def _clean() -> Iterator[None]:
    c.reset_colors()
    yield
    plt.close("all")


def lines(ax: Any, gid: str) -> list[Any]:
    return [line for line in ax.lines if line.get_gid() == gid]


def texts(ax: Any) -> str:
    return "\n".join(t.get_text() for t in ax.texts)


@pytest.mark.parametrize("theme", ["light", "dark", "paper"])
@pytest.mark.parametrize("name", DRAWN)
def test_draws(name: str, theme: str) -> None:
    before = dict(mpl.rcParams)
    ax = DRAWN[name](theme=theme)
    ax.figure.canvas.draw()
    assert ax.get_title(loc="left")
    assert dict(mpl.rcParams) == before
    box, page = ax.get_tightbbox(), ax.figure.bbox
    assert min(box.x0 - page.x0, box.y0 - page.y0, page.x1 - box.x1, page.y1 - box.y1) > -1


# ---------------------------------------------------------------------- A/B tests


def test_forest_of_metrics_with_one_unit() -> None:
    result = ab_test(SHOP, metrics=METRICS[:2], control="old", seed=1)
    ax = c.forest_chart(result)
    drawn = [tuple(line.get_xdata()) for line in lines(ax, "interval")]
    assert drawn == [x.ci for x in result]
    assert [line.get_xdata()[0] for line in lines(ax, "estimate")] == [x.difference for x in result]
    t = get_theme()
    assert [line.get_color() for line in lines(ax, "interval")] == [
        t.accent if x.significant else t.edge for x in result
    ]
    assert "+6.0 pp  [" in texts(ax)
    assert "new against old: difference with 95% confidence interval" in texts(ax)


def test_forest_of_metrics_with_different_units_is_relative() -> None:
    for data in (AB, AB.table()):
        ax = c.forest_chart(data)
        found = [line.get_xdata()[0] for line in lines(ax, "estimate")]
        np.testing.assert_allclose(found, [x.lift for x in AB])
        assert "relative to" in texts(ax)
    with pytest.raises(ia.IntarsiaError, match="different units"):
        c.forest_chart(AB, unit="percent")


def test_forest_uses_the_corrected_significance() -> None:
    # The interval excludes zero, but the test does not hold after correction.
    changed = replace(AB["reach(p)"], ci=(0.01, 0.2), significant=False)
    ax = c.forest_chart(replace(AB, comparisons=(changed,)))
    assert lines(ax, "interval")[0].get_color() == get_theme().edge
    assert ax.get_title(loc="left") == "reach(p) did not change significantly"


def test_forest_warns_about_a_broken_split() -> None:
    result = ab_test({"control": LOG, "new": LOG.sample(20, seed=1)}, metrics=[reach("x")], seed=1)
    assert not result.srm_ok
    assert "arm sizes do not fit" in c.forest_chart(result).get_title(loc="left")


def test_forest_names_arms_and_segments() -> None:
    three = ab_test({**SHOP, "other": SHOP["new"]}, metrics=[reach("p")], control="old", seed=1)
    labels = [x.get_text() for x in c.forest_chart(three).get_yticklabels()]
    assert labels == ["reach(p), new", "reach(p), other"]
    both = ia.concat(list(SHOP.values()), keys=["old", "new"], key_name="arm")
    both = both.with_case_attr("device", ["phone", "web"] * 1000)
    ax = c.forest_chart(segment_test(both, segment="device", control="old", metrics=reach("p")))
    assert [x.get_text() for x in ax.get_yticklabels()] == ["phone", "web"]
    assert "Exploratory" in texts(ax)


def test_forest_with_distributions() -> None:
    result = ab_test(SHOP, control="old", seed=1)
    ax = c.forest_chart(result)
    assert "divergence" in texts(ax)
    assert len(lines(ax, "interval")) == 2
    only = tuple(x for x in result if x.unit == "JSD")
    with pytest.raises(ia.IntarsiaError, match="summary"):
        c.forest_chart(only)


def test_forest_of_a_funnel() -> None:
    result = compare_funnel(SHOP, steps=["v", "c", "p"], control="old")
    assert len(lines(c.forest_chart(result), "interval")) == 3


def test_differences_are_drawn_not_the_first_number() -> None:
    dfg = compare_process(SHOP)
    table = process_differences(dfg)
    ax = c.matrix_chart(table)
    cells = ax.collections[0].get_array().filled(0)
    names = [x.get_text() for x in ax.get_yticklabels()]
    for row in table.rows():
        found = cells[names.index(row["source"]), names.index(row["target"])]
        assert found == pytest.approx(row["delta"])
    low, high = ax.collections[0].get_clim()
    assert low == -high, "zero is in the middle of the colors"
    assert any(" pp" in t.get_text() for t in ax.texts)
    points = [line.get_xdata()[0] for line in lines(c.forest_chart(table), "estimate")]
    np.testing.assert_allclose(points, table["delta"])
    with pytest.raises(ia.IntarsiaError, match="forest_chart"):
        c.matrix_chart(process_differences(dfg, of="activities"))
    times = process_differences(dfg, metric="mean_duration")
    assert "m" in texts(c.forest_chart(times))
    bare = times.without_units().drop("unit")
    with pytest.raises(ia.IntarsiaError, match="unit="):
        c.forest_chart(bare)
    assert texts(c.forest_chart(bare, unit="duration")) == texts(c.forest_chart(times))


def test_the_arms_and_the_metric_are_named() -> None:
    table = process_differences(compare_process(SHOP))
    assert "Case share: new − old" in texts(c.forest_chart(table.head(3)))
    ax = c.matrix_chart(table)
    assert ax.get_title(loc="left") == "Difference in case share"
    assert "new − old, from the row to the column" in texts(ax)
    ax = c.matrix_chart(compare_process(SHOP), metric="mean_duration_delta")
    assert "new − old" in texts(ax)
    assert "m" in "".join(t.get_text() for t in ax.texts if t.get_gid() == "cell")
    assert "Case share: Second log minus first log" in texts(c.forest_chart(table.without_meta()))


def test_units_of_metrics_are_written() -> None:
    result = ab_test(SHOP, metrics=[duration()], control="old", seed=1)
    ax = c.forest_chart(result)
    assert "m" in texts(ax).splitlines()[0], "seconds are durations"
    table = ia.Table({"k": [1, 2], "cost": [3.0, 5.0], "wait": [60.0, 90.0], "rate": [0.1, 0.2]})
    table = table.with_units(cost="EUR", wait="seconds", rate="share")

    def labels(metric: str) -> list[str]:
        ax = c.metric_chart(table, metric=metric, x="k")
        return [ax.get_title(loc="left"), *(t.get_text() for t in ax.get_yticklabels())]

    assert labels("cost")[0] == "Cost in EUR by k"
    assert "1m" in labels("wait")
    assert "10%" in labels("rate")
    effects = ia.Table(
        {"label": ["a"], "estimate": [90.0], "low": [30.0], "high": [150.0]},
        units={"estimate": "seconds"},
    )
    assert "+1m 30s  [+30s, +2m 30s]" in texts(c.forest_chart(effects))


@pytest.mark.parametrize("dpi", [72, 90, 100, 200])
def test_legend_entries_keep_their_distance(dpi: int) -> None:
    from matplotlib.offsetbox import AnnotationBbox, HPacker

    ax = c.forest_chart(ab_test(ia.datasets.ab_test_example(), seed=1))
    ax.figure.set_dpi(dpi)
    ax.figure.canvas.draw()
    (legend,) = [a for a in ax.artists if isinstance(a, AnnotationBbox)]
    (row,) = legend.offsetbox.get_children()
    entries = [e.get_window_extent() for e in row.get_children() if isinstance(e, HPacker)]
    assert len(entries) == 2
    assert (entries[1].x0 - entries[0].x1) * 72 / dpi > 12


# ---------------------------------------------------------------------- experiments


def test_grid_lines_are_means_and_bands_are_the_range() -> None:
    ax = c.metric_chart(GRID, metric="edges")
    table = GRID.table()
    series = lines(ax, "series")
    assert [s.get_label() for s in series] == ["n = 20", "n = 60"]
    for line, n in zip(series, (20, 60), strict=True):
        assert line.get_xdata().tolist() == [1, 2, 3]
        rows = table.filter(table["sample.n"] == n)
        expected = [rows["edges"][rows["top_variants.k"] == k].mean() for k in (1, 2, 3)]
        np.testing.assert_allclose(line.get_ydata(), expected)
    bands = [x for x in ax.collections if x.get_gid() == "band"]
    ends = np.concatenate([b.get_paths()[0].vertices[:, 1] for b in bands])
    assert ends.min() == table["edges"].min()
    assert ends.max() == table["edges"].max()
    assert "lowest to highest of 4 runs" in texts(ax)


def test_grid_axes_can_be_chosen() -> None:
    ax = c.metric_chart(GRID, x="n", by="k", metric="runtime")
    assert ax.get_title(loc="left") == "Runtime by n"
    assert len(lines(ax, "series")) == 3
    ax = c.metric_chart(GRID.table(), x="k", metric="edges")
    assert len(lines(ax, "series")) == 1
    np.testing.assert_allclose(
        lines(ax, "series")[0].get_ydata(),
        [GRID.table()["edges"][GRID.table()["top_variants.k"] == k].mean() for k in (1, 2, 3)],
    )
    with pytest.raises(ia.IntarsiaError, match="nope"):
        c.metric_chart(GRID, x="nope")


def test_unmentioned_parameters_are_named() -> None:
    result = Experiment(
        FLOW,
        logs={"a": LOG, "b": LOG.sample(40, seed=1)},
        params={"top_variants.k": [1, 2]},
        metrics=[edges],
    ).run()
    assert [s.get_label() for s in lines(c.metric_chart(result), "series")] == ["a", "b"]
    ax = c.metric_chart(GRID, x="n", by="log")
    assert "over all values of k" in texts(ax)
    names = [x.get_text() for x in c.metric_chart(result, x="log").get_yticklabels()]
    assert names == ["a", "b"]


def test_grid_as_matrix() -> None:
    pivot = GRID.pivot("top_variants.k", "sample.n", "coverage")
    expected = np.column_stack([pivot[x] for x in pivot.columns[1:]])
    for data in (GRID, pivot):
        ax = c.matrix_chart(data)
        np.testing.assert_allclose(ax.collections[0].get_array().filled(np.nan), expected)
        assert [x.get_text() for x in ax.get_xticklabels()] == ["20", "60"]
        assert [x.get_text() for x in ax.get_yticklabels()] == ["1", "2", "3"]
    with pytest.raises(ia.IntarsiaError, match="exactly two"):
        c.matrix_chart(ONE)


def test_failed_runs_are_counted() -> None:
    def fragile(dfg: ia.DFG) -> float:
        if dfg.n_cases < 30:
            raise ValueError("too small")
        return 1.0

    result = Experiment(FLOW, logs=LOG, params={"k": [1, 2]}, metrics=[fragile]).run()
    assert result.errors.n_rows == 1
    assert "1 value missing" in texts(c.metric_chart(result)).lower()


# ---------------------------------------------------------------------- predictions


def test_accuracy_by_prefix_length() -> None:
    ax = c.metric_chart(LENGTHS)
    series = lines(ax, "series")
    assert len(series) == len(set(zip(LENGTHS["model"], LENGTHS["encoding"], strict=True)))
    found = np.concatenate([s.get_ydata() for s in series])
    np.testing.assert_allclose(found, LENGTHS["accuracy"])
    overall = ia.predict.benchmark(LOG, encodings=["last_state"])
    assert f"({100 * overall['accuracy'].max():.1f}%)" in texts(ax)


def test_models_side_by_side() -> None:
    ax = c.metric_chart(MODELS, metric="log_loss")
    points = lines(ax, "estimate")
    np.testing.assert_allclose([p.get_xdata()[0] for p in points], MODELS["log_loss"])
    t = get_theme()
    assert [p.get_color() for p in points] == [
        t.edge if str(m).startswith("BaseRate") else t.accent for m in MODELS["model"]
    ]


def test_errors_in_time_are_durations() -> None:
    labels = [x.get_text() for x in c.metric_chart(TIMES).get_yticklabels()]
    assert any(x.endswith(("h", "m")) for x in labels)
    events = ia.predict.benchmark(LOG, task="remaining_events", encodings=["last_state"])
    labels = [x.get_text() for x in c.metric_chart(events).get_xticklabels()]
    assert not any(x.endswith(("h", "m", "s")) for x in labels)


def test_stability_as_matrix() -> None:
    dfg = stability(LOG, n=5, seed=1)
    cells = c.matrix_chart(dfg, metric="stability").collections[0].get_array()
    assert cells.max() == 1


# ---------------------------------------------------------------------- errors


@pytest.mark.parametrize(
    ("call", "advice"),
    [
        (lambda: c.variants_chart(AB), "forest_chart"),  # type: ignore[arg-type]
        (lambda: c.duration_chart(GRID), "metric_chart"),  # type: ignore[arg-type]
        (lambda: c.forest_chart(GRID), "metric_chart"),  # type: ignore[arg-type]
        (lambda: c.metric_chart(AB), "forest_chart"),  # type: ignore[arg-type]
        (lambda: c.forest_chart(LENGTHS), "metric_chart"),
        (lambda: c.metric_chart(GRID.table()), "metric= and x="),
        (lambda: c.metric_chart(LENGTHS, metric="nope"), "accuracy"),
        (lambda: c.metric_chart(LENGTHS, metric="model"), "not numeric"),
    ],
)
def test_errors_say_what_to_do(call: Callable[[], object], advice: str) -> None:
    with pytest.raises(ia.IntarsiaError, match=advice):
        call()
    assert not plt.get_fignums()


def test_charts_do_not_import_the_other_modules() -> None:
    code = (
        "import sys, matplotlib; matplotlib.use('Agg')\n"
        "import intarsia as ia; from intarsia.plot import charts as c\n"
        "c.variants_chart(ia.datasets.request_handling())\n"
        "assert not {'intarsia.experiment', 'intarsia.predict'} & set(sys.modules)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# ---------------------------------------------------------------------- a unit per row


def tagged(units: list[str], delta: list[float]) -> ia.Table:
    """A table like that of `process_differences` with the unit of each row in a column."""
    n = len(units)
    first = [10.0] * n
    return ia.Table(
        {
            "source": ["s", "s", "t"][:n],
            "target": ["t", "u", "u"][:n],
            "unit": units,
            "a": first,
            "b": [a + d for a, d in zip(first, delta, strict=True)],
            "delta": delta,
            "significant": [True] * n,
        },
        units={
            "a": unit_from("unit"),
            "b": unit_from("unit"),
            "delta": unit_from("unit", difference=True),
        },
        meta={"arms": ["old", "new"]},
    )


def cell_texts(ax: Any) -> list[str]:
    return sorted(t.get_text() for t in ax.texts if t.get_gid() == "cell")


def test_one_unit_said_by_the_rows_or_by_the_column() -> None:
    table = tagged(["seconds"] * 3, [0.765, -90.0, 3600.0])
    assert table.unit("delta") is None
    plain = table.with_units(delta="seconds")
    assert cell_texts(c.matrix_chart(table)) == sorted(["+765ms", "−1m 30s", "+1h"])
    assert cell_texts(c.matrix_chart(plain)) == cell_texts(c.matrix_chart(table))
    assert texts(c.forest_chart(plain)) == texts(c.forest_chart(table))
    assert "+765ms" in texts(c.forest_chart(table))
    shares = tagged(["share"] * 3, [0.029, -0.5, 0.0])
    assert cell_texts(c.matrix_chart(shares)) == sorted(["+2.9 pp", "−50 pp"])


def test_matrix_of_real_differences_tagged_per_row() -> None:
    found = process_differences(compare_process(SHOP), metric="mean_duration")
    per_row = found.with_units(delta=unit_from("unit", difference=True))
    per_column = found.with_units(delta="seconds")
    for chart in (c.matrix_chart, c.forest_chart):
        assert texts(chart(per_row)) == texts(chart(per_column))
    assert "−10m" in cell_texts(c.matrix_chart(per_row))


def test_different_units_are_written_cell_by_cell() -> None:
    table = tagged(["seconds", "share", "EUR"], [90.0, 0.029, -4.0])
    ax = c.matrix_chart(table)
    assert cell_texts(ax) == sorted(["+1m 30s", "+2.9 pp", "−4 EUR"])
    # The largest number of each unit gets the full color, whatever the others are.
    np.testing.assert_allclose(sorted(ax.collections[0].get_array().compressed()), [-1, 1, 1])
    assert "colors compare cells of the same unit" in texts(ax).replace("\n", " ")
    ax = c.forest_chart(table)
    assert [t for t in ("+1m 30s", "+2.9 pp", "−4 EUR") if t in texts(ax)] == [
        "+1m 30s",
        "+2.9 pp",
        "−4 EUR",
    ]
    places = [line.get_xdata()[0] for line in lines(ax, "estimate")]
    np.testing.assert_allclose(places, [9.0, 0.0029, -0.4])
    assert "placed by the relative change" in texts(ax)
    with pytest.raises(ia.OptionError, match="different units"):
        c.forest_chart(table, unit="duration")


def test_wide_matrix_with_a_unit_per_row() -> None:
    table = ia.Table(
        {
            "metric": ["wait", "rework"],
            "unit": ["seconds", "share"],
            "x": [60.0, 0.5],
            "y": [90, 1],
        },
        units={"x": unit_from("unit"), "y": unit_from("unit")},
    )
    ax = c.matrix_chart(table)
    assert cell_texts(ax) == sorted(["1m", "1m 30s", "50%", "100%"])
    assert [t.get_text() for t in ax.get_xticklabels()] == ["x", "y"]
    assert cell_texts(c.matrix_chart(table.head(1))) == ["1m", "1m 30s"]


def test_other_charts_with_a_unit_per_row() -> None:
    table = ia.Table(
        {
            "label": ["wait", "rework"],
            "unit": ["seconds", "share"],
            "k": [1, 2],
            "estimate": [90.0, -0.04],
            "low": [30.0, -0.08],
            "high": [150.0, 0.02],
        },
        units={"estimate": unit_from("unit", difference=True)},
    )
    ax = c.forest_chart(table)
    assert "+1m 30s  [+30s, +2m 30s]" in texts(ax)
    assert "−4.0%  [−8.0%, +2.0%]" in texts(ax)
    drawn = [tuple(line.get_xdata()) for line in lines(ax, "interval")]
    np.testing.assert_allclose(drawn, [(0.2, 1.0), (-1.0, 0.25)])
    assert "+1m 30s" in texts(c.forest_chart(table.head(1)))
    # One axis cannot hold two units, one row or a filtered table has only one.
    for call in (
        lambda t: c.metric_chart(t, metric="estimate", x="k"),
        lambda t: c.duration_chart(t, value="estimate"),
    ):
        with pytest.raises(ia.IntarsiaError, match="different units"):
            call(table)
        assert call(table.head(1))
    labels = c.metric_chart(table.head(1), metric="estimate", x="k").get_yticklabels()
    assert "1m 30s" in [t.get_text() for t in labels]
