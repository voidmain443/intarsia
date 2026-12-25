"""The journeys of a first user, end to end: each test is one analysis someone would write."""

from __future__ import annotations

import pathlib
import xml.dom.minidom

import numpy as np
import pytest

import intarsia as ia
from intarsia import filters as f
from intarsia import simulate as sim
from intarsia.experiment import Experiment, ab_test, conversion, duration, time_between

plt = pytest.importorskip("matplotlib.pyplot")
pd = pytest.importorskip("pandas")

PNG = b"\x89PNG"


def test_explore_a_log(requests_log: ia.EventLog) -> None:
    log = requests_log
    assert ia.stats.summary(log).row(0)["cases"] == 6
    assert ia.stats.variants(log).n_rows == 5
    slow = ia.stats.bottlenecks(log, k=3)
    assert slow.n_rows == 3
    assert slow["share"][0] >= slow["share"][1]
    funnel = ia.stats.funnel(
        log, steps=["register request", "decide", "pay compensation"], within="5d"
    )
    assert funnel["cases"].tolist()[0] == 6
    assert funnel["cases"][2] <= funnel["cases"][1]
    chained = (
        log
        | f.time_range(start="2024-03-04", end="2024-03-12")
        | f.case_length(min=5)
        | f.contains(activity="decide")
        | f.top_variants(k=2)
        | ia.stats.end_activities()
    )
    assert chained["cases"].sum() <= 6


def test_sessionize_a_clickstream_by_a_gap() -> None:
    rng = np.random.default_rng(1)
    rows = []
    for user in range(40):
        clock = np.datetime64("2024-01-01T09:00", "s") + np.timedelta64(
            int(rng.integers(0, 3600)), "s"
        )
        for _visit in range(3):
            for page in ("home", "search", "item", "cart")[: int(rng.integers(1, 5))]:
                clock = clock + np.timedelta64(int(rng.integers(10, 600)), "s")
                rows.append({"user": f"u{user}", "page": page, "at": clock})
            clock = clock + np.timedelta64(int(rng.integers(3 * 3600, 30 * 3600)), "s")
    clicks = ia.as_log(pd.DataFrame(rows), case="user", activity="page", timestamp="at")
    sessions = clicks | ia.prep.sessionize(gap="30min")
    assert clicks.n_cases == 40
    assert sessions.n_cases == 120
    assert sessions.n_events == clicks.n_events
    assert set(sessions.case_attr("user")) == set(clicks.case_ids)
    gaps = ia.stats.transition_times(sessions)["duration"]
    assert float(gaps.max()) <= 30 * 60
    assert 0.0 <= ia.stats.conversion(sessions, start="home", goal="cart") <= 1.0


def test_discover_and_draw_everything(requests_log: ia.EventLog, tmp_path: pathlib.Path) -> None:
    log = requests_log
    tree = ia.discover.inductive(log, noise=0.2)
    diagrams = {
        "dfg": ia.plot.process_map(ia.discover.dfg(log)),
        "map": ia.plot.process_map(log, activities=0.6, paths=0.2, metric="median_duration"),
        "heuristics": ia.plot.process_map(ia.discover.heuristics(log)),
        "alpha": ia.plot.petri_net(ia.discover.alpha(log)),
        "tree": ia.plot.process_tree(tree),
        "net": ia.plot.petri_net(ia.convert.to_petri(tree)),
        "handover": ia.plot.network(ia.org.handover_of_work(log)),
    }
    for name, diagram in diagrams.items():
        for extension in ("svg", "png", "pdf", "html"):
            diagram.save(tmp_path / f"{name}.{extension}")
        xml.dom.minidom.parse(str(tmp_path / f"{name}.svg"))
        assert (tmp_path / f"{name}.png").read_bytes().startswith(PNG)
        assert (tmp_path / f"{name}.pdf").read_bytes().startswith(b"%PDF")
        assert "<script" in (tmp_path / f"{name}.html").read_text(encoding="utf-8")

    figure, (left, right) = plt.subplots(1, 2, figsize=(17, 9))
    assert ia.plot.process_map(log, ax=left) is left
    assert ia.plot.dotted_chart(log, ax=right) is right
    assert len(figure.axes) == 2
    figure.savefig(tmp_path / "side_by_side.png")

    movie = ia.plot.animate(log, duration=5)
    movie.save(tmp_path / "flow.svg")
    movie.save(tmp_path / "flow.html")
    xml.dom.minidom.parse(str(tmp_path / "flow.svg"))
    with pytest.raises(ia.IntarsiaError, match=r"\.svg"):
        movie.save(tmp_path / "flow.png")


def test_check_a_deviating_log() -> None:
    reference = ia.EventLog.from_text("abcd*5, acbd*3")
    tree = ia.discover.inductive(reference)
    observed = ia.EventLog.from_text("abcd*2, abd, axbcd, a")
    result = ia.conform.alignments(observed, model=tree)
    table = result.table()
    assert table["fitting"].tolist() == [True, True, False, False, False]
    assert table["cost"].tolist() == [0, 0, 1, 1, 3]
    deviations = {
        (row["deviation"], row["activity"]): row["cases"] for row in result.deviations().rows()
    }
    assert deviations[("inserted", "x")] == 1
    assert deviations[("skipped", "c")] == 2
    assert 0.0 < result.fitness < 1.0
    replay = ia.conform.token_replay(observed, model=tree)
    assert 0.0 < replay.fitness < 1.0

    rules = ia.conform.rules
    checked = observed | rules.check(
        rules=[rules.starts_with("a"), rules.ends_with("d"), rules.never_together("x", "d")]
    )
    assert checked.table()["violations"].tolist() == [0, 1, 1]

    sound = ia.conform.soundness(ia.discover.alpha(reference))
    assert sound.sound
    broken = ia.conform.soundness(ia.discover.alpha(ia.datasets.request_handling()))
    assert not broken.sound
    assert not bool(broken)


def test_virtual_ab_test_in_a_dozen_lines(tmp_path: pathlib.Path) -> None:
    shop = sim.Process(
        ia.seq(
            "visit", ia.loop("browse", "add to cart"), ia.xor(ia.seq("checkout", "pay"), ia.tau())
        ),
        probabilities={"add to cart": 0.4, "checkout": 0.30},
        durations={"pay": sim.lognormal("3min", 0.5)},
        waits={"*": sim.exponential("40s")},
        arrivals="500/day",
    )
    treatment = shop.with_probability("checkout", 0.36).with_duration("pay", scale=0.8)
    log = sim.ab_test(shop, treatment, n_cases=8000, seed=7)
    result = ab_test(
        log,
        metrics=[conversion("visit", "pay"), time_between("checkout", "pay"), duration()],
        seed=1,
    )
    arms = log.split_by("arm")
    ia.plot.difference_map(arms["control"], arms["treatment"]).save(tmp_path / "difference.svg")
    ia.plot.forest_chart(result).figure.savefig(tmp_path / "forest.png")

    assert log.case_columns == ("arm",)
    assert "+" in result.summary()
    assert "conversion" in result.summary()
    rows = list(result.table().rows())
    assert rows[0]["significant"]
    assert rows[0]["difference"] > 0
    assert rows[1]["significant"]
    assert rows[1]["difference"] < 0
    assert "pp" in (tmp_path / "difference.svg").read_text(encoding="utf-8")


def test_experiment_grid_with_cache(tmp_path: pathlib.Path) -> None:
    log = ia.datasets.loan_application(n_cases=300)
    experiment = Experiment(
        f.top_variants() | ia.discover.inductive(),
        logs={"loan": log},
        params={"top_variants.k": [1, 3, 10], "inductive.noise": [0.0, 0.3]},
        metrics={
            "fitness": ia.conform.fitness,
            "precision": ia.conform.precision,
            "size": ia.as_piece(lambda tree: tree.size, name="size"),
        },
    )
    assert len(experiment) == 6
    first = experiment.run(cache=tmp_path / "cache")
    again = experiment.run(cache=tmp_path / "cache")
    assert not any(first.table()["error"].tolist())
    assert again.table().drop("runtime").equals(first.table().drop("runtime"))
    best = first.best("fitness")
    assert best["fitness"] == 1.0
    assert (log | experiment.pipeline(best)) == ia.discover.inductive(
        f.top_variants(log, k=best["top_variants.k"]), noise=best["inductive.noise"]
    )
    pivot = first.pivot("top_variants.k", "inductive.noise", "precision")
    assert pivot.n_rows == 3
    assert ia.plot.metric_chart(first, metric="fitness").get_title(loc="left")


CHARTS = {
    "dotted": lambda log: ia.plot.dotted_chart(log),
    "dotted_elapsed": lambda log: ia.plot.dotted_chart(log, x="elapsed", y="duration"),
    "variants": lambda log: ia.plot.variants_chart(log, k=5),
    "duration": lambda log: ia.plot.duration_chart(log),
    "activity": lambda log: ia.plot.activity_chart(log, metric="case_share"),
    "bottleneck": lambda log: ia.plot.bottleneck_chart(log),
    "timeseries": lambda log: ia.plot.timeseries_chart(log, metric=["arrivals", "throughput"]),
    "heatmap": lambda log: ia.plot.weekday_hour_heatmap(log, utc_offset="9h"),
    "matrix": lambda log: ia.plot.matrix_chart(log),
    "summary": lambda log: ia.plot.summary_figure(log),
}


@pytest.mark.parametrize("chart", list(CHARTS))
@pytest.mark.parametrize("theme", ["light", "dark", "paper"])
def test_charts_draw_in_every_theme(chart: str, theme: str, tmp_path: pathlib.Path) -> None:
    log = ia.datasets.order_to_cash(n_cases=150)
    with ia.theme(theme):
        drawn = CHARTS[chart](log)
    figure = drawn if hasattr(drawn, "savefig") else drawn.figure
    figure.savefig(tmp_path / "chart.png", dpi=50)
    assert (tmp_path / "chart.png").read_bytes().startswith(PNG)


def test_charts_by_attribute_and_spectrum(tmp_path: pathlib.Path) -> None:
    log = ia.datasets.order_to_cash(n_cases=200)
    for kind in ("histogram", "ecdf", "box", "violin"):
        assert ia.plot.duration_chart(log, by="region", kind=kind) is not None
    steps = ["create order", "check credit", "pick items", "ship order"]
    assert ia.plot.performance_spectrum(log, steps=steps[:2]) is not None
    assert ia.plot.funnel_chart(log, steps=steps, by="region") is not None
    with pytest.raises(ia.ColumnNotFoundError, match="region"):
        ia.plot.duration_chart(log, by="nope")


def test_object_centric_round(tmp_path: pathlib.Path) -> None:
    table = pd.DataFrame(
        {
            "what": [
                "place",
                "pick",
                "pick",
                "pack",
                "ship",
                "pay",
                "place",
                "pick",
                "pack",
                "ship",
            ],
            "when": pd.date_range("2024-05-01", periods=10, freq="6h"),
            "order": ["o1", "o1", "o1", None, None, "o1", "o2", "o2", None, None],
            "item": [
                ["i1", "i2"],
                "i1",
                "i2",
                ["i1", "i2"],
                None,
                None,
                ["i3"],
                "i3",
                ["i3"],
                None,
            ],
            "package": [None, None, None, "p1", "p1", None, None, None, "p2", "p2"],
        }
    )
    ocel = ia.ocel.OCEL.from_event_table(
        table, objects=["order", "item", "package"], activity="what", timestamp="when"
    )
    assert ocel.object_types == ("item", "order", "package")
    assert ocel.summary().n_rows > 5
    orders = ocel | ia.ocel.flatten(object_type="order")
    items = ocel | ia.ocel.flatten(object_type="item")
    assert orders.to_traces() == [("place", "pick", "pick", "pay"), ("place", "pick")]
    assert items.n_cases == 3
    assert set(items.activities) == {"place", "pick", "pack"}
    assert ia.discover.dfg(orders) != ia.discover.dfg(items)
    xml.dom.minidom.parseString(ia.plot.difference_map(orders, items).to_svg())
    graph = ocel | ia.ocel.discover_ocdfg()
    xml.dom.minidom.parseString(ia.ocel.plot_ocdfg(graph).to_svg())
    ia.ocel.write_json(ocel, tmp_path / "orders.json")
    assert ia.ocel.read_json(tmp_path / "orders.json") == ocel


def test_prediction_benchmark_with_a_temporal_split() -> None:
    log = ia.datasets.loan_application(n_cases=400)
    train, test = ia.predict.temporal_split(log, test=0.25)
    assert train.n_cases + test.n_cases == log.n_cases
    assert train.timestamps.max() <= test.timestamps.min()
    prefixes = ia.predict.prefixes(log, min_length=2, max_length=4)
    assert set(prefixes.case_lengths.tolist()) == {2, 3, 4}
    features = ia.predict.encode(train, method="last_state", k=2)
    assert features.X.shape[0] == train.n_events
    assert ia.predict.encode(test, encoder=features.encoder).X.shape[1] == features.X.shape[1]

    nexts = ia.predict.benchmark(log)
    accuracy = dict(zip(nexts["model"].tolist(), nexts["accuracy"].tolist(), strict=False))
    assert accuracy["Markov()"] > accuracy["BaseRate()"]
    remaining = ia.predict.benchmark(log, task="remaining_time")
    error = dict(zip(remaining["model"].tolist(), remaining["mae"].tolist(), strict=False))
    assert error["TransitionSystem()"] < error["MeanBaseline()"]
    assert ia.plot.metric_chart(ia.predict.benchmark(log, by="prefix_length")) is not None
