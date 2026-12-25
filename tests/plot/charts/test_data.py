"""The numbers that are drawn are the numbers of `intarsia.stats`."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

pytest.importorskip("matplotlib")

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import intarsia as ia
from intarsia.plot import charts as c
from intarsia.viz import get_theme

TOY = ia.datasets.request_handling()
stats = ia.stats


@pytest.fixture(autouse=True)
def _clean() -> Iterator[None]:
    c.reset_colors()
    yield
    plt.close("all")


def patches(ax: Any, gid: str) -> list[Any]:
    return [p for p in ax.patches if p.get_gid() == gid]


def lines(ax: Any, gid: str) -> list[Any]:
    return [line for line in ax.lines if line.get_gid() == gid]


def texts(ax: Any) -> list[str]:
    return [t.get_text() for t in ax.texts]


def many(n: int = 12, cases: int = 40) -> ia.EventLog:
    """A log with ``n`` activities, the first ones the most frequent."""
    names = [f"act {i:02d}" for i in range(n)]
    return ia.EventLog.from_traces(
        [names[: n - i % n] for i in range(cases)], start="2024-01-01", step="1h", case_step="5h"
    )


# ---------------------------------------------------------------------- numbers


def test_dotted_chart_positions() -> None:
    ax = c.dotted_chart(TOY, x="elapsed", y="duration")
    x = np.sort(np.concatenate([line.get_xdata() for line in lines(ax, "events")]))
    begin = TOY.timestamps[TOY.offsets[:-1]][TOY.case_index]
    expected = np.sort((TOY.timestamps - begin) / np.timedelta64(1, "s"))
    np.testing.assert_allclose(x, expected)
    shown = [label.get_text() for label in ax.get_yticklabels()]
    order = np.argsort(TOY.case_durations(), kind="stable")
    assert shown == [str(i) for i in TOY.case_ids[order]]


def test_dotted_chart_sample() -> None:
    log = many()
    ax = c.dotted_chart(log, sample=5)
    assert "Random sample of 5 of 40 cases" in " ".join(texts(ax))
    rows = {y for line in lines(ax, "events") for y in line.get_ydata()}
    assert len(rows) == 5


def test_dotted_chart_lanes() -> None:
    ax = c.dotted_chart(TOY, y="resource")
    names = [label.get_text() for label in ax.get_yticklabels()]
    rows = np.concatenate([np.round(line.get_ydata()) for line in lines(ax, "events")])
    for i, name in enumerate(names):
        assert np.count_nonzero(rows == i) == np.count_nonzero(TOY.resources == name)


@pytest.mark.parametrize("as_table", [False, True])
def test_variants_chart(as_table: bool) -> None:
    log = ia.datasets.simple("L2")
    table = stats.variants(log)
    ax = c.variants_chart(table if as_table else log, k=4)
    top = table.head(4)
    (chevrons,) = ax.collections
    assert len(chevrons.get_paths()) == int(top["length"].sum())
    drawn = [p.get_width() for p in patches(ax, "share")]
    np.testing.assert_allclose(np.array(drawn) / drawn[0], top["cases"] / top["cases"][0])
    ends = [p.get_x() + p.get_width() for p in patches(ax, "share")]
    left = patches(ax, "share")[0].get_x()
    np.testing.assert_allclose((np.array(ends) - left) / drawn[0] * top["share"][0], top["cumulative_share"])  # fmt: skip
    assert {f"{n}" for n in top["cases"]} <= set(texts(ax))
    assert "+ 2 more variants (15% of cases)" in texts(ax)


def test_variants_chart_cuts_long_variants() -> None:
    log = ia.EventLog.from_traces([["a", "b"] * 300, ["a"]])
    ax = c.variants_chart(log)
    (hidden,) = (int(t[1:]) for t in texts(ax) if t.startswith("+"))
    (chevrons,) = ax.collections
    assert len(chevrons.get_paths()) == 600 - hidden + 1


def test_activity_chart() -> None:
    table = stats.activity_frequency(TOY)
    for metric in ("events", "event_share", "cases", "case_share"):
        ax = c.activity_chart(TOY, metric=metric)  # type: ignore[arg-type]
        found = [p.get_width() for p in patches(ax, "bars")]
        np.testing.assert_allclose(found, np.sort(table[metric])[::-1])
    names = [label.get_text() for label in c.activity_chart(table).get_yticklabels()]
    assert names == table["activity"].tolist()


def test_bottleneck_chart() -> None:
    table = stats.bottlenecks(TOY, rank="mean", k=4)
    ax = c.bottleneck_chart(TOY, rank="mean", k=4)
    np.testing.assert_allclose([p.get_width() for p in patches(ax, "bars")], table["mean_duration"])
    first = f"{table['source'][0]} → {table['target'][0]}"
    assert ax.get_yticklabels()[0].get_text() == first
    sojourn = stats.sojourn_times(TOY)
    ax = c.bottleneck_chart(sojourn)
    np.testing.assert_allclose(
        [p.get_width() for p in patches(ax, "bars")], sojourn["total_duration"]
    )


def test_histogram_counts_every_case() -> None:
    log = many(cases=300)
    for options in ({}, {"value": "length"}, {"bins": 7}, {"log_scale": True}):
        ax = c.duration_chart(log, **options)  # type: ignore[arg-type]
        assert sum(p.get_height() for p in patches(ax, "bars")) == (
            300 if not options.get("log_scale") else np.count_nonzero(log.case_durations())
        )
    assert "25 without a positive value not shown" in " ".join(texts(ax))


def test_ecdf_and_box() -> None:
    durations = TOY.case_durations()
    ax = c.duration_chart(TOY, kind="ecdf")
    (curve,) = lines(ax, "ecdf")
    for x in durations:
        y = curve.get_ydata()[np.flatnonzero(curve.get_xdata() <= x)[-1]]
        assert y == pytest.approx(np.mean(durations <= x))
    ax = c.duration_chart(stats.case_table(TOY), by="tier", kind="box")
    medians = [line.get_xdata()[0] for line in lines(ax, "median")]
    tiers = TOY.case_attr("tier")
    assert medians == [np.median(durations[tiers == t]) for t in ("standard", "gold")]


def test_small_groups_are_merged() -> None:
    log = many().with_case_attr("group", [f"g{i % 15}" for i in range(40)])
    ax = c.duration_chart(log, by="group", kind="box", max_groups=4)
    names = [label.get_text() for label in ax.get_yticklabels()]
    assert len(names) == 4
    assert names[-1].startswith("other (12 groups)")


def test_timeseries() -> None:
    ax = c.timeseries_chart(TOY, metric="active")
    expected = stats.active_cases_over_time(TOY)["cases"]
    assert [p.get_height() for p in patches(ax, "bars")] == expected[expected > 0].tolist()
    ax = c.timeseries_chart(TOY, metric=["arrivals", "throughput"])
    assert [line.get_ydata().sum() for line in lines(ax, "series")] == [6, 6]
    assert len({len(line.get_ydata()) for line in lines(ax, "series")}) == 1
    table = stats.events_over_time(TOY, every="1h")
    ax = c.timeseries_chart(table)
    np.testing.assert_array_equal(lines(ax, "series")[0].get_ydata(), table["events"])
    assert ax.get_title(loc="left") == "Events per hour"
    month = c.timeseries_chart(stats.events_over_time(many(cases=900), every="month"))
    assert month.get_title(loc="left") == "Events per month"


def test_heatmaps() -> None:
    ax = c.weekday_hour_heatmap(TOY, utc_offset="9h")
    cells = ax.collections[0].get_array()
    assert cells is not None
    np.testing.assert_array_equal(cells.filled(0), stats.weekday_hour_matrix(TOY, utc_offset="9h"))
    dfg = ia.DFG.from_log(TOY)
    found = c.matrix_chart(dfg).collections[0].get_array()
    assert found is not None
    np.testing.assert_array_equal(found.filled(0), dfg.matrix())
    table = ia.org.resource_activity_matrix(TOY)
    ax = c.matrix_chart(table)
    assert [label.get_text() for label in ax.get_xticklabels()] == list(table.columns[1:])
    long = ia.org.handover_of_work(TOY)
    wide = ia.org.handover_matrix(TOY)
    a, b = (c.matrix_chart(t).collections[0].get_array() for t in (long, wide))
    assert a is not None
    assert b is not None
    np.testing.assert_array_equal(a.filled(0), b.filled(0))


def test_log_matrix_is_in_process_order() -> None:
    ax = c.matrix_chart(ia.EventLog.from_text("zyx*2"))
    assert [label.get_text() for label in ax.get_yticklabels()] == ["z", "y", "x"]


def test_footprint_symbols() -> None:
    footprint = ia.discover.footprints(ia.datasets.simple("L1"))
    ax = c.matrix_chart(footprint)
    found = [t.get_text() for t in ax.texts if t.get_gid() == "cell"]
    assert found == [footprint.relation(a, b) for a in "abcde" for b in "abcde"]


def test_performance_spectrum() -> None:
    times = stats.transition_times(TOY, source="check ticket", target="decide")
    ax = c.performance_spectrum(TOY, steps=["check ticket", "decide", "pay compensation"])
    found = [x for x in ax.collections if x.get_gid() == "transitions"]
    segments = np.concatenate([x.get_segments() for x in found if x.get_segments()])
    upper = segments[segments[:, 0, 1] == 0]
    assert upper.shape[0] == times.n_rows
    seconds = np.sort((upper[:, 1, 0] - upper[:, 0, 0]) * 86400)
    np.testing.assert_allclose(seconds, np.sort(times["duration"]), rtol=1e-6)
    table = c.performance_spectrum(stats.transition_times(TOY))
    assert len(table.get_yticks()) == 2


def test_funnel() -> None:
    steps = ["register request", "examine casually", "pay compensation"]
    table = stats.funnel(TOY, steps=steps)
    for data, options in ((TOY, {"steps": steps}), (table, {})):
        ax = c.funnel_chart(data, **options)  # type: ignore[arg-type]
        assert [p.get_height() for p in patches(ax, "bars")] == table["cases"].tolist()
    ax = c.funnel_chart(TOY, steps=steps, by="tier")
    heights = [p.get_height() for p in patches(ax, "bars")]
    expected: list[float] = []
    for tier in ("gold", "standard"):
        part = TOY.filter_cases(TOY.case_attr("tier") == tier)
        expected += stats.funnel(part, steps=steps)["conversion"].tolist()
    assert heights == pytest.approx(expected)


def test_timeline_intervals() -> None:
    log = ia.EventLog.from_records(
        [
            (1, "a", "2024-01-01 09:00", "2024-01-01 10:00"),
            (1, "b", "2024-01-01 09:30", "2024-01-01 11:00"),
            (1, "c", None, "2024-01-01 12:00"),
            (2, "a", "2024-01-01 09:00", "2024-01-01 09:30"),
        ],
        columns=["case_id", "activity", "start_timestamp", "timestamp"],
    )
    ax = c.timeline_chart(log, x="elapsed")
    bars = patches(ax, "work")
    assert [p.get_width() for p in bars] == [3600, 5400, 1800]
    assert bars[0].get_y() != bars[1].get_y()  # overlapping work is stacked
    assert bars[0].get_height() < bars[2].get_height()
    assert sum(len(line.get_xdata()) for line in lines(ax, "events")) == 1
    markers = lines(c.timeline_chart(TOY, cases=[5, 1]), "events")
    assert sum(len(line.get_xdata()) for line in markers) == 13 + 5


def test_forest_chart() -> None:
    table = ia.Table(
        {"label": ["x", "y"], "estimate": [1.0, -0.5], "low": [0.5, -2.0], "high": [1.5, 1.0]}
    )
    ax = c.forest_chart(table)
    t = get_theme()
    intervals = lines(ax, "interval")
    assert [tuple(line.get_xdata()) for line in intervals] == [(0.5, 1.5), (-2.0, 1.0)]
    assert [line.get_color() for line in intervals] == [t.accent, t.edge]
    assert "+1  [+0.5, +1.5]" in texts(ax)
    ratio = c.forest_chart(table, reference=1.0, sort=True)
    assert {line.get_color() for line in lines(ratio, "interval")} == {t.edge}


def test_compare_distributions() -> None:
    a, b = [10.0, 20, 30, float("nan")], [1.0, 2, 3, 4]
    ax = c.compare_distributions(a, b, kind="histogram", unit="number")
    up = sum(p.get_height() for p in patches(ax, "bars") if p.get_y() >= 0)
    down = sum(p.get_height() for p in patches(ax, "bars") if p.get_y() < 0)
    assert (up, down) == (pytest.approx(1), pytest.approx(1))
    assert "1 unusable value not shown" in " ".join(texts(ax))
    medians = lines(c.compare_distributions(a, b), "median")
    assert [line.get_xdata()[0] for line in medians] == [20, 2.5]


# ---------------------------------------------------------------------- colors


def fills(ax: Any) -> list[str]:
    return [mpl.colors.to_hex(x) for x in ax.collections[0].get_facecolor()]


def test_same_activity_same_color_in_every_chart() -> None:
    log = ia.EventLog.from_text("abcd*3, acbd*2, aed", start="2024-01-01", step="1h")
    colors = c.activity_colors(log)
    assert fills(c.variants_chart(log, k=1)) == [colors[a] for a in "abcd"]
    bars = c.activity_chart(log, color_by="activity")
    names = [label.get_text() for label in bars.get_yticklabels()]
    assert [mpl.colors.to_hex(p.get_facecolor()) for p in patches(bars, "bars")] == [
        colors[a] for a in names
    ]
    dots = {
        line.get_color(): len(line.get_xdata()) for line in lines(c.dotted_chart(log), "events")
    }
    assert dots == {
        colors[a]: n
        for a, n in zip(*stats.activity_frequency(log).select("activity", "events").to_dict().values(), strict=True)
    }  # fmt: skip


def test_colors_survive_filtering_and_never_repeat() -> None:
    log = many()
    colors = c.activity_colors(log)
    assert len(colors) == len(set(colors.values())) == len(get_theme().categorical)
    assert set(colors) == {f"act {i:02d}" for i in range(8)}
    part = log.filter_events(np.isin(log.labels, ["act 03", "act 07", "act 11"]))
    smaller = c.activity_colors(part)
    assert {a: smaller[a] for a in ("act 03", "act 07")} == {
        a: colors[a] for a in ("act 03", "act 07")
    }
    assert c.activity_colors(log) == colors
    assert len(set(smaller.values())) == 3


def test_labels_of_unrelated_logs_never_share_a_color_in_one_chart() -> None:
    first = c.activity_colors([f"x{i}" for i in range(8)])
    second = c.activity_colors([f"y{i}" for i in range(8)])
    assert list(first.values()) == list(second.values())
    both = c.activity_colors([*first, *second])
    assert len(both) == len(set(both.values())) == 8
    assert both == first


def test_other_group() -> None:
    log = ia.EventLog.from_traces([[f"act {i:02d}" for i in range(12)]])
    ax = c.variants_chart(log, labels=False)
    t = get_theme()
    assert fills(ax).count(t.other) == 4
    legend = [text.get_text() for box in ax.artists for text in box.findobj(mpl.text.Text)]
    assert "other (4)" in legend


def test_custom_colors() -> None:
    log = ia.EventLog.from_text("ab")
    ax = c.variants_chart(log, colors={"a": "black"})
    assert fills(ax)[0] == "#000000"


def test_paper_palette_is_separate() -> None:
    log = many()
    light = c.activity_colors(log)
    paper = c.activity_colors(log, theme="paper")
    assert set(paper.values()) == set(get_theme("paper").categorical)
    assert c.activity_colors(log) == light


@pytest.mark.parametrize("rank", ["total", "mean", "median"])
def test_times_per_activity_are_what_the_title_says(rank: Any) -> None:
    log = ia.datasets.loan_application()
    assert log.has_start_timestamps
    tables = {
        "waiting": stats.waiting_times(log),
        "service": stats.service_times(log),
        "sojourn": stats.sojourn_times(log),
    }
    drawn = {}
    for metric, table in tables.items():
        ax = c.bottleneck_chart(log, by="activity", metric=metric, rank=rank, k=None)  # type: ignore[arg-type]
        assert metric in ax.get_title(loc="left")
        names = [label.get_text() for label in ax.get_yticklabels()]
        drawn[metric] = dict(zip(names, [p.get_width() for p in patches(ax, "bars")], strict=True))
        expected = dict(zip(table["activity"], table[f"{rank}_duration"], strict=True))
        assert drawn[metric] == pytest.approx(expected)
    assert drawn["waiting"] != drawn["service"] != drawn["sojourn"] != drawn["waiting"]


def test_plain_numbers_have_a_distribution() -> None:
    seconds = TOY.case_durations()
    spans = (seconds * 1e6).astype("timedelta64[us]")
    for data in (seconds, seconds.tolist(), tuple(seconds), spans, spans.tolist()):
        ax = c.duration_chart(data)
        assert sum(p.get_height() for p in patches(ax, "bars")) == TOY.n_cases
        assert "6 values, median 2d 16h" in texts(ax)
    ax = c.duration_chart([3, 4, 4], value="retries", kind="ecdf")
    assert ax.get_title(loc="left") == "Retries"
    assert "3 values, median 4" in texts(ax)
    from datetime import timedelta

    ax = c.compare_distributions([timedelta(hours=1)], [timedelta(hours=2)])
    assert ax.get_title(loc="left") == "The median goes from 1h to 2h (+100%)"


def test_units_of_a_table_are_used() -> None:
    table = ia.Table(
        {"wait": [60.0, 120.0], "rate": [0.25, 0.5], "cost": [3.5, 4.0]},
        units={"wait": "seconds", "rate": "share", "cost": "EUR"},
    )
    assert "2 cases, median 1m 30s" in texts(c.duration_chart(table, value="wait"))
    assert "2 cases, median 38%" in texts(c.duration_chart(table, value="rate"))
    assert c.duration_chart(table, value="cost").get_title(loc="left") == "Cost in EUR"
    plain = table.without_units()
    assert "2 cases, median 90" in texts(c.duration_chart(plain, value="wait"))


# ---------------------------------------------------------------------- names in the chevrons


def explained(ax: Any) -> list[str]:
    """The entries of the legend."""
    from matplotlib.offsetbox import AnnotationBbox, TextArea

    boxes = [a for a in ax.artists if isinstance(a, AnnotationBbox)]
    return [t.get_text() for b in boxes for t in b.findobj(TextArea)]


def test_every_step_of_a_variant_can_be_told() -> None:
    names = set(TOY.activities)
    ax = c.variants_chart(TOY)
    inside = {t.replace("\n", " ") for t in texts(ax)}
    assert "thorou…" in " ".join(inside)
    assert explained(ax) == ["examine thoroughly", "pay compensation"]
    # In half of a figure: initials, each explained once, no two alike.
    _, (_, right) = plt.subplots(1, 2, figsize=(13, 6.2))
    key = dict(entry.split(" = ") for entry in explained(c.variants_chart(TOY, ax=right)))
    assert set(key.values()) == names
    assert len(set(key)) == len(names)
    events = sum(len(v) for v in stats.variants(TOY)["variant"])
    assert sum(t in key for t in texts(right)) == events


def test_codes_are_unique() -> None:
    from intarsia.plot.charts._variants import codes

    labels = ["pick items", "pack items", "pay in", "decide", "deliver", "a", "A", "주문 접수", "-"]
    labels += [f"step {i}" for i in range(30)] + ["request a b c d", "reject a b c d"]
    made = codes(labels)
    assert list(made) == labels
    assert len(set(made.values())) == len(labels)
    assert made["pick items"] == "PI"
    assert made["pack items"] == "PaI"
    assert max(map(len, made.values())) <= 5


def test_the_table_of_the_log_works_too() -> None:
    old = stats.variants(TOY).rename({"cases": "count"})
    assert c.variants_chart(old).get_title(loc="left") == "5 variants in 6 cases"
