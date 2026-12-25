"""Tests of the diagram functions of intarsia.plot."""

from __future__ import annotations

import itertools
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

import intarsia as ia
from intarsia.models import DFG, HeuristicsEdge, HeuristicsNet, PetriNet
from intarsia.viz import Diagram, Group, Rect, RenderError, Text, available_themes, measure_text

SNAPSHOTS = Path(__file__).parent / "snapshots"
LOG = "abcd*3, acbd*2, aed"


def toy() -> ia.EventLog:
    return ia.EventLog.from_text(LOG, start="2024-01-01", step="1h")


class Found:
    """A group of the scene with its data as a dict."""

    def __init__(self, group: Group) -> None:
        self.children = group.children
        self.classes = group.classes
        self.opacity = group.opacity
        self.data = dict(group.data)


def groups(diagram: Diagram, cls: str) -> list[tuple[Found, float, float]]:
    """All groups of a class with their absolute offset."""
    found: list[tuple[Found, float, float]] = []

    def visit(element: object, dx: float, dy: float) -> None:
        if isinstance(element, Group):
            tx, ty = element.translate
            if cls in element.classes:
                found.append((Found(element), dx + tx, dy + ty))
            for child in element.children:
                visit(child, dx + tx, dy + ty)

    for element in diagram.scene.elements:
        visit(element, 0.0, 0.0)
    return found


def boxes(diagram: Diagram) -> dict[str, tuple[float, float, float, float]]:
    out = {}
    for group, x, y in groups(diagram, "activity"):
        rect = next(c for c in group.children if isinstance(c, Rect))
        out[group.data["activity"]] = (
            x + rect.x,
            y + rect.y,
            x + rect.x + rect.width,
            y + rect.y + rect.height,
        )
    return out


def assert_no_overlap(rects: dict[str, tuple[float, float, float, float]]) -> None:
    items = list(rects.items())
    for i, (a, (ax0, ay0, ax1, ay1)) in enumerate(items):
        for b, (bx0, by0, bx1, by1) in items[i + 1 :]:
            assert ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0, (a, b)


def assert_labels_fit(diagram: Diagram) -> None:
    for group, _, _ in groups(diagram, "activity"):
        rect = next(c for c in group.children if isinstance(c, Rect))
        for text in (c for c in group.children if isinstance(c, Text)):
            size = measure_text(text.text, size=text.size, weight=text.weight)
            assert size.width <= rect.width + 1e-6
        total = sum(
            measure_text(c.text, size=c.size, weight=c.weight).height
            for c in group.children
            if isinstance(c, Text)
        )
        assert total <= rect.height + 1e-6


def spaghetti(n: int, cases: int = 150, seed: int = 3) -> ia.EventLog:
    rng = np.random.default_rng(seed)
    names = [f"activity {i:03d}" for i in range(n)]
    traces = []
    for _ in range(cases):
        i, trace = 0, [names[0]]
        while i < n - 1 and len(trace) < 3 * n:
            r = rng.random()
            i = i + 1 if r < 0.7 else min(n - 1, i + 3) if r < 0.85 else max(0, i - 2)
            trace.append(names[i])
        traces.append(trace)
    return ia.EventLog.from_traces(traces)


# ---------------------------------------------------------------------- structure


def test_every_activity_and_edge_appears_once() -> None:
    dfg = DFG.from_log(toy())
    diagram = ia.plot.process_map(dfg)
    assert isinstance(diagram, Diagram)
    drawn = [g.data["activity"] for g, _, _ in groups(diagram, "activity")]
    assert sorted(drawn) == sorted(dfg.activities)
    edges = [
        (g.data["source"], g.data["target"])
        for g, _, _ in groups(diagram, "edge")
        if "terminal" not in g.classes
    ]
    assert sorted(edges) == sorted(dfg.edges)
    terminals = [g for g, _, _ in groups(diagram, "terminal")]
    assert len(terminals) == len(dfg.start_activities) + len(dfg.end_activities)
    assert len(groups(diagram, "start")) == len(groups(diagram, "end")) == 1


@pytest.mark.parametrize("direction", ["TB", "LR", "BT", "RL"])
def test_labels_fit_and_nodes_do_not_overlap(direction: str) -> None:
    diagram = ia.plot.process_map(ia.datasets.request_handling(), direction=direction)
    assert_labels_fit(diagram)
    rects = boxes(diagram)
    assert len(rects) == 8
    assert_no_overlap(rects)
    for x0, y0, x1, y1 in rects.values():
        assert x0 >= 0
        assert y0 >= 0
        assert x1 <= diagram.width
        assert y1 <= diagram.height


def test_direction_changes_the_shape() -> None:
    log = ia.EventLog.from_text("abcdef*5")
    down = ia.plot.process_map(log, legend=False)
    right = ia.plot.process_map(log, direction="LR", legend=False)
    assert down.height > down.width
    assert right.width > right.height


def test_svg_is_deterministic_valid_xml() -> None:
    first = ia.plot.process_map(toy()).to_svg()
    second = ia.plot.process_map(toy()).to_svg()
    assert first.encode() == second.encode()
    root = ET.fromstring(first)
    assert root.tag.endswith("svg")


def test_compact_default_for_twenty_nodes() -> None:
    raw = (
        "Register request>Check ticket:520, Register request>Examine casually:300, "
        "Register request>Examine thoroughly:180, Check ticket>Examine casually:260, "
        "Check ticket>Examine thoroughly:120, Examine casually>Check ticket:210, "
        "Examine thoroughly>Check ticket:60, Check ticket>Decide:420, Examine casually>Decide:350, "
        "Examine thoroughly>Decide:230, Decide>Reinitiate request:240, "
        "Reinitiate request>Examine casually:120, Reinitiate request>Check ticket:80, "
        "Reinitiate request>Examine thoroughly:40, Decide>Pay compensation:310, "
        "Decide>Reject request:450, Decide>Check credit:140, Check credit>Call customer:90, "
        "Call customer>Call customer:35, Call customer>Approve:70, Check credit>Approve:50, "
        "Approve>Pay compensation:110, Pay compensation>Send invoice:300, Send invoice>Archive:280, "
        "Reject request>Notify customer:430, Notify customer>Archive:400, Decide>Escalate:60, "
        "Escalate>Decide:45, Escalate>Audit:15, Audit>Reject request:15, Archive>Close case:690, "
        "Pay compensation>Refund:25, Refund>Close case:25, Send invoice>Send invoice:20, "
        "Notify customer>Close case:30, Reject request>Close case:20, Send invoice>Close case:20"
    )
    edges = {}
    for item in raw.split(", "):
        pair, count = item.rsplit(":", 1)
        source, target = pair.split(">")
        edges[source, target] = int(count)
    dfg = DFG(
        edges, start_activities={"Register request": 1000}, end_activities={"Close case": 1000}
    )
    assert len(dfg.activities) == 18  # 20 nodes with the start and end markers
    diagram = ia.plot.process_map(dfg)
    assert diagram.width <= 950
    assert diagram.height <= 1250
    assert_labels_fit(diagram)
    assert_no_overlap(boxes(diagram))


# ---------------------------------------------------------------------- options


@pytest.mark.parametrize(
    "metric",
    [
        "frequency",
        "case_frequency",
        "mean_duration",
        "median_duration",
        "min_duration",
        "max_duration",
    ],
)
def test_metrics_of_a_log(metric: str) -> None:
    pytest.importorskip("intarsia.discover")
    svg = ia.plot.process_map(toy(), metric=metric).to_svg()
    ET.fromstring(svg)
    if "duration" in metric:
        assert ">1h<" in svg
        assert "time between activities (arrows)" in svg


def test_node_and_edge_metric_separately() -> None:
    svg = ia.plot.process_map(toy(), edge_metric="mean_duration").to_svg()
    assert "Frequency (activities)" in svg
    assert "Mean time between activities (arrows)" in svg


def test_custom_layer_signed_uses_diverging_scale_and_missing_values() -> None:
    dfg = DFG.from_log(toy()).with_edge_metric("delta", {("a", "b"): -0.5, ("a", "c"): 0.25})
    dfg = dfg.with_node_metric("delta", {"a": 0.5, "b": -0.25})
    diagram = ia.plot.process_map(dfg, metric="delta")
    svg = diagram.to_svg()
    assert "-0.5" in svg
    assert "+0.25" in svg
    assert len(groups(diagram, "activity")) == 5  # activities without a value are still drawn


def test_unknown_metric_names_the_available_ones() -> None:
    with pytest.raises(ia.OptionError, match="mean_duration"):
        ia.plot.process_map(toy(), metric="nope")
    with pytest.raises(ia.OptionError, match=r"`metric`.*Did you mean 'mean_duration'\?"):
        ia.plot.process_map(toy(), metric="mean_durations")
    with pytest.raises(ia.OptionError, match="`edge_metric`"):
        ia.plot.process_map(toy(), edge_metric="nope")
    with pytest.raises(ia.OptionError, match="`node_metric`"):
        ia.plot.process_map(toy(), node_metric="nope")


def test_option_values_that_are_not_allowed_are_option_errors() -> None:
    tree = ia.discover.inductive(toy())
    wrong = [
        lambda: ia.plot.process_map(toy(), direction="left"),
        lambda: ia.plot.difference_map(toy(), toy(), direction="left"),
        lambda: ia.plot.process_tree(tree, direction="left"),
        lambda: ia.plot.petri_net(ia.convert.to_petri(tree), direction="left"),
        lambda: ia.plot.bpmn(ia.convert.to_bpmn(tree), direction="left"),
        lambda: ia.plot.animate(toy(), direction="left"),
        lambda: ia.plot.network({("a", "b"): 1.0}, layout="circle"),
        lambda: ia.plot.process_map(toy(), theme="drak"),
        lambda: ia.plot.process_tree(tree, theme="drak"),
        lambda: ia.plot.difference_map(toy(), toy(), metric="frequenci"),
    ]
    for call in wrong:
        with pytest.raises(ia.OptionError) as caught:
            call()
        assert isinstance(caught.value, ValueError)
        assert "must be one of" in str(caught.value)
    with pytest.raises(ia.OptionError, match="Did you mean 'circular'"):
        ia.plot.network({("a", "b"): 1.0}, layout="circle")
    with pytest.raises(ia.OptionError, match="Did you mean 'dark'"):
        ia.plot.process_map(toy(), theme="drak")


def test_heuristics_net_and_dependency() -> None:
    net = HeuristicsNet(
        {("a", "b"): HeuristicsEdge(8, 0.89), ("b", "c"): HeuristicsEdge(7, 0.88)},
        activity_counts={"a": 8, "b": 8, "c": 7},
        start_activities={"a": 8},
        end_activities={"c": 7},
    )
    svg = ia.plot.process_map(net, metric="dependency").to_svg()
    assert "0.89" in svg
    assert "Dependency (arrows)" in svg


def test_simplification_of_a_log() -> None:
    pytest.importorskip("intarsia.discover")
    log = ia.EventLog.from_text("abcd*60, acbd*30, abxcd*8, ad*2")
    diagram = ia.plot.process_map(log, activities=0.8, paths=0.5)
    assert sorted(boxes(diagram)) == ["a", "b", "c", "d"]
    with pytest.raises(RenderError, match="simplify an event log"):
        ia.plot.process_map(DFG.from_log(log), paths=0.5)


@pytest.mark.parametrize(
    "highlight", [["a", "e", "d"], {"a", "b"}, [("a", "b"), ("b", "c")], frozenset({("a", "e")})]
)
def test_highlight_dims_the_rest(highlight: object) -> None:
    diagram = ia.plot.process_map(toy(), highlight=highlight)
    opacities = {g.data["activity"]: g.opacity for g, _, _ in groups(diagram, "activity")}
    assert opacities["a"] == 1.0
    assert min(opacities.values()) < 0.5


def test_highlight_rejects_unknown_activity() -> None:
    with pytest.raises(RenderError, match="not an activity"):
        ia.plot.process_map(toy(), highlight=["a", "zzz"])


def test_legend_title_and_edge_labels_switch() -> None:
    full = ia.plot.process_map(toy(), title="My map")
    bare = ia.plot.process_map(toy(), legend=False, edge_labels=False)
    assert "My map" in full.to_svg()
    assert "Frequency (arrows)" in full.to_svg()
    assert "Frequency (arrows)" not in bare.to_svg()
    assert bare.height < full.height
    assert not groups(bare, "edge-label")
    assert len(groups(full, "edge-label")) == 8 + 2


def test_format_is_used_for_labels() -> None:
    svg = ia.plot.process_map(toy(), format=lambda v: f"<{v:.0f}>").to_svg()
    assert "&lt;6&gt;" in svg


@pytest.mark.parametrize("theme", available_themes())
def test_themes(theme: str) -> None:
    svg = ia.plot.process_map(toy(), theme=theme).to_svg()
    assert ia.viz.get_theme(theme).background in svg
    for draw in (
        lambda: ia.plot.petri_net(small_net(), theme=theme),
        lambda: ia.plot.process_tree(ia.seq("a", ia.xor("b", ia.tau())), theme=theme),
        lambda: ia.plot.network({("x", "y"): 2.0}, theme=theme),
        lambda: ia.plot.difference_map(toy(), ia.EventLog.from_text("abcd*2, afd"), theme=theme),
    ):
        ET.fromstring(draw().to_svg())


def test_ax_returns_the_axes_without_extra_figure() -> None:
    plt = pytest.importorskip("matplotlib.pyplot")
    figure, ax = plt.subplots()
    try:
        before = plt.get_fignums()
        for draw in (
            lambda: ia.plot.process_map(toy(), ax=ax),
            lambda: ia.plot.difference_map(toy(), toy(), ax=ax),
            lambda: ia.plot.petri_net(small_net(), ax=ax),
            lambda: ia.plot.process_tree(ia.seq("a", "b"), ax=ax),
            lambda: ia.plot.network({("x", "y"): 2.0}, ax=ax),
        ):
            assert draw() is ax
        assert plt.get_fignums() == before
    finally:
        plt.close(figure)


@pytest.mark.parametrize("suffix", ["svg", "png", "pdf"])
def test_save(tmp_path: Path, suffix: str) -> None:
    if suffix != "svg":
        pytest.importorskip("matplotlib")
    path = tmp_path / f"map.{suffix}"
    ia.plot.process_map(toy()).save(path)
    assert path.stat().st_size > 500


def test_piece_form() -> None:
    step = ia.plot.process_map(direction="LR")
    assert isinstance(toy() | step, Diagram)


# ---------------------------------------------------------------------- robustness


def test_empty_dfg() -> None:
    assert "No activities" in ia.plot.process_map(DFG()).to_svg()


def test_single_activity_and_only_self_loops() -> None:
    single = ia.plot.process_map(ia.EventLog.from_text("a*4"))
    assert list(boxes(single)) == ["a"]
    loops = ia.plot.process_map(DFG({("a", "a"): 5, ("b", "b"): 2}))
    assert sorted(boxes(loops)) == ["a", "b"]
    assert_no_overlap(boxes(loops))
    assert len(groups(loops, "edge")) == 2


def test_max_nodes_message_and_large_map_performance() -> None:
    log = spaghetti(110)
    with pytest.raises(RenderError, match=r"110 activities.*max_nodes=60.*activities=0\.3"):
        ia.plot.process_map(log)
    started = time.perf_counter()
    diagram = ia.plot.process_map(log, max_nodes=None)
    svg = diagram.to_svg()
    assert time.perf_counter() - started < 20
    assert len(boxes(diagram)) == 110
    assert_no_overlap(boxes(diagram))
    ET.fromstring(svg)


def test_very_long_and_hangul_labels_fit() -> None:
    long_name = "Check whether the customer really exists " * 6
    dfg = DFG(
        {
            (long_name, "주문 접수 후 재고 확인 및 결제 승인 요청 그리고 배송 준비"): 3,
            ("x_" * 60, long_name): 2,
        },
        start_activities={"x_" * 60: 2},
    )
    diagram = ia.plot.process_map(dfg)
    assert_labels_fit(diagram)
    assert_no_overlap(boxes(diagram))
    assert max(x1 - x0 for x0, _, x1, _ in boxes(diagram).values()) <= 180
    svg = diagram.to_svg()
    assert "…" in svg
    assert "주문 접수" in svg


def test_zero_duration_edges() -> None:
    log = ia.EventLog.from_text("abc*3", start="2024-01-01", step="0s")
    svg = ia.plot.process_map(log, metric="mean_duration").to_svg()
    assert ">0s<" in svg


def test_wrong_input_type() -> None:
    with pytest.raises(RenderError, match="EventLog, a DFG or a HeuristicsNet"):
        ia.plot.process_map(42)  # type: ignore[arg-type]
    with pytest.raises(ia.OptionError, match="direction"):
        ia.plot.process_map(toy(), direction="XX")  # type: ignore[arg-type]


# ---------------------------------------------------------------------- difference map


def test_difference_map_marks_one_sided_elements() -> None:
    before = ia.EventLog.from_text("abcd*6, acd*4")
    after = ia.EventLog.from_text("abcd*3, acd*5, aed*2")
    diagram = ia.plot.difference_map(before, after, labels=("before", "after"))
    svg = diagram.to_svg()
    assert sorted(boxes(diagram)) == ["a", "b", "c", "d", "e"]
    assert "only after" in svg
    assert "pp" in svg
    dashed = [g.data["activity"] for g, _, _ in groups(diagram, "activity") if g.children[0].dash]
    assert dashed == ["e"]
    assert_labels_fit(diagram)


@pytest.mark.parametrize(
    "metric", ["case_share", "probability", "frequency", "relative", "mean_duration"]
)
def test_difference_metrics(metric: str) -> None:
    a = ia.EventLog.from_text("abc*5, ac*5", start="2024-01-01", step="1h")
    b = ia.EventLog.from_text("abc*2, ac*8", start="2024-01-01", step="2h")
    svg = ia.plot.difference_map(a, b, metric=metric, significant=False).to_svg()
    expected = {
        "case_share": ">\u221230 pp<",
        "probability": ">+30 pp<",
        "frequency": ">+3<",
        "relative": ">\u221260%<",
        "mean_duration": ">+1h<",
    }
    assert expected[metric] in svg


def test_difference_of_identical_logs_is_all_zero() -> None:
    svg = ia.plot.difference_map(toy(), toy()).to_svg()
    assert ">0 pp<" in svg
    assert "only" not in svg.replace("only in", "")


def test_single_dfg_with_delta_and_significance_layer() -> None:
    dfg = (
        DFG({("a", "b"): 5, ("b", "c"): 5})
        .with_edge_metric("delta", {("a", "b"): 0.2, ("b", "c"): -0.1})
        .with_edge_metric("significant", {("a", "b"): 1.0})
    )
    diagram = ia.plot.difference_map(dfg, metric="delta", significant="significant")
    opacity = {
        (g.data["source"], g.data["target"]): g.opacity
        for g, _, _ in groups(diagram, "edge")
        if "terminal" not in g.classes
    }
    assert opacity["a", "b"] == 1.0
    assert opacity["b", "c"] < 0.5
    with pytest.raises(RenderError, match="metric layer"):
        ia.plot.difference_map(dfg)
    with pytest.raises(RenderError, match="no metric layer named"):
        ia.plot.difference_map(dfg, metric="delta", significant="nope")


# ---------------------------------------------------------------------- petri net


def small_net() -> PetriNet:
    net = PetriNet()
    for place in ("p0", "p1", "p2"):
        net.add_place(place)
    net.add_transition("t1", label="register")
    net.add_transition("t2", label=None)
    net.add_arc("p0", "t1")
    net.add_arc("t1", "p1", 2)
    net.add_arc("p1", "t2")
    net.add_arc("t2", "p2")
    net.initial_marking = {"p0": 1}
    net.final_marking = {"p2": 1}
    return net


def test_petri_net_structure() -> None:
    diagram = ia.plot.petri_net(small_net())
    assert len(groups(diagram, "place")) == 3
    assert len(groups(diagram, "transition")) == 2
    assert len(groups(diagram, "silent")) == 1
    assert len(groups(diagram, "arc")) == 4
    svg = diagram.to_svg()
    assert "register" in svg
    assert ">2<" in svg  # the arc weight
    assert diagram.width > diagram.height
    assert ia.plot.petri_net(small_net(), direction="TB").height > diagram.height


def test_petri_net_marking_and_overlays() -> None:
    net = small_net()
    many = ia.plot.petri_net(net, marking={"p1": 7}).to_svg()
    assert ">7<" in many
    diagram = ia.plot.petri_net(
        net,
        node_values={"register": 12, "p1": 3},
        node_labels={"register": "12 fired", "p1": "3 left"},
        highlight=["register"],
        place_labels=True,
        value_title="Fired",
    )
    svg = diagram.to_svg()
    for text in ("12 fired", "3 left", "Fired", "p0"):
        assert text in svg
    dim = {g.data["name"]: g.opacity for g, _, _ in groups(diagram, "transition")}
    assert dim["t1"] == 1.0
    assert dim["t2"] < 0.5
    with pytest.raises(RenderError, match="neither a node nor a transition label"):
        ia.plot.petri_net(net, node_values={"zzz": 1})


def test_petri_net_edge_cases() -> None:
    assert "Empty Petri net" in ia.plot.petri_net(PetriNet()).to_svg()
    with pytest.raises(RenderError, match="max_nodes=2"):
        ia.plot.petri_net(small_net(), max_nodes=2)
    with pytest.raises(RenderError, match="PetriNet"):
        ia.plot.petri_net(ia.seq("a", "b"))  # type: ignore[arg-type]


def test_discovered_petri_nets() -> None:
    pytest.importorskip("intarsia.discover")
    convert = pytest.importorskip("intarsia.convert")
    log = ia.datasets.request_handling()
    for net in (ia.discover.alpha(log), convert.to_petri(ia.discover.inductive(log))):
        diagram = ia.plot.petri_net(net)
        assert len(groups(diagram, "place")) == len(net.places)
        assert len(groups(diagram, "transition")) == len(net.transitions)


# ---------------------------------------------------------------------- process tree


def test_process_tree_structure() -> None:
    tree = ia.seq("a", ia.xor("b", "c"), ia.par("d", ia.loop("e", ia.tau())))
    diagram = ia.plot.process_tree(tree)
    assert len(groups(diagram, "operator")) == 4
    assert len(groups(diagram, "leaf")) == 5
    assert len(groups(diagram, "tau")) == 1
    svg = diagram.to_svg()
    for name in ("sequence", "exclusive choice", "parallel", "loop"):
        assert name in svg
    assert "sequence" not in ia.plot.process_tree(tree, legend=False).to_svg()
    wide = ia.plot.process_tree(tree, direction="LR", legend=False)
    tall = ia.plot.process_tree(tree, legend=False)
    assert wide.width / wide.height != pytest.approx(tall.width / tall.height)


def test_process_tree_overlays_and_edge_cases() -> None:
    tree = ia.seq("a", ia.xor("b", "c"))
    diagram = ia.plot.process_tree(tree, node_values={"a": 4, "b": 1}, highlight=["b"])
    dim = {g.data["activity"]: g.opacity for g, _, _ in groups(diagram, "leaf")}
    assert dim == {"a": pytest.approx(0.25), "b": 1.0, "c": pytest.approx(0.25)}
    assert "Value" in diagram.to_svg()
    assert len(groups(ia.plot.process_tree(ia.ProcessTree.leaf("only")), "leaf")) == 1
    with pytest.raises(RenderError, match="not an activity"):
        ia.plot.process_tree(tree, highlight=["zzz"])
    deep = ia.ProcessTree.leaf("x")
    for i in range(12):
        deep = ia.seq(f"s{i}", ia.xor(deep, ia.tau()))
    assert len(groups(ia.plot.process_tree(deep), "leaf")) == 13
    with pytest.raises(RenderError, match="max_nodes=5"):
        ia.plot.process_tree(deep, max_nodes=5)


# ---------------------------------------------------------------------- network


def test_network_inputs_agree() -> None:
    mapping = {("Ana", "Bo"): 12.0, ("Bo", "Ana"): 3.0, ("Bo", "Cy"): 7.0}
    table = ia.Table(
        {"source": ["Ana", "Bo", "Bo"], "target": ["Bo", "Ana", "Cy"], "count": [12, 3, 7]}
    )
    matrix = np.array([[0, 12, 0], [3, 0, 7], [0, 0, 0]])
    square = ia.Table(
        {"source": ["Ana", "Bo", "Cy"], "Ana": [0, 3, 0], "Bo": [12, 0, 0], "Cy": [0, 7, 0]}
    )
    reference = ia.plot.network(mapping).to_svg()
    assert ia.plot.network(table).to_svg() == reference
    assert ia.plot.network(matrix, labels=["Ana", "Bo", "Cy"]).to_svg() == reference
    assert len(groups(ia.plot.network(square), "edge")) == 3
    assert len(groups(ia.plot.network(mapping), "node")) == 3


@pytest.mark.parametrize("layout", ["force", "circular", "layered"])
def test_network_layouts_and_options(layout: str) -> None:
    mapping = {("Ana", "Bo"): 12.0, ("Bo", "Ana"): 3.0, ("Bo", "Cy"): 7.0, ("Cy", "Cy"): 1.0}
    diagram = ia.plot.network(mapping, layout=layout, edge_labels=True)
    assert len(groups(diagram, "edge")) == 4
    undirected = ia.plot.network(mapping, layout=layout, directed=False, min_weight=2)
    assert len(groups(undirected, "edge")) == 2
    assert (
        ia.plot.network(mapping, layout=layout).to_svg()
        == ia.plot.network(mapping, layout=layout).to_svg()
    )


def test_network_errors_and_empty() -> None:
    assert "No nodes" in ia.plot.network({}).to_svg()
    with pytest.raises(RenderError, match="square matrix"):
        ia.plot.network(np.zeros((2, 3)))
    with pytest.raises(RenderError, match="labels="):
        ia.plot.network(np.zeros((2, 2)), labels=["a"])
    with pytest.raises(RenderError, match="'source' and 'target'"):
        ia.plot.network(ia.Table({"x": [1, 2]}))
    with pytest.raises(RenderError, match="max_nodes=1"):
        ia.plot.network({("a", "b"): 1}, max_nodes=1)


def test_handover_network() -> None:
    org = pytest.importorskip("intarsia.org")
    log = ia.datasets.request_handling()
    diagram = ia.plot.network(org.handover_of_work(log))
    assert len(groups(diagram, "node")) == 7


# ---------------------------------------------------------------------- models and package


def test_model_plot_and_repr_svg_delegate() -> None:
    dfg = DFG.from_log(toy())
    heuristics = HeuristicsNet(
        {("a", "b"): HeuristicsEdge(8, 0.89)},
        activity_counts={"a": 8, "b": 8},
        start_activities={"a": 8},
        end_activities={"b": 8},
    )
    for model in (dfg, heuristics, small_net(), ia.seq("a", ia.xor("b", "c"))):
        figure = model.plot()
        assert isinstance(figure, Diagram)
        svg = model._repr_svg_()
        assert svg is not None
        assert svg.startswith("<svg")
        assert svg == figure._repr_svg_()
    assert isinstance(dfg.plot(direction="LR", metric="mean_duration"), Diagram)


def test_package_exports_and_chart_fallback() -> None:
    names = dir(ia.plot)
    for name in ("process_map", "difference_map", "petri_net", "process_tree", "network"):
        assert name in names
        assert callable(getattr(ia.plot, name))
    with pytest.raises(AttributeError, match="no attribute 'does_not_exist'"):
        ia.plot.does_not_exist
    try:
        import intarsia.plot.charts as charts
    except ModuleNotFoundError:
        return
    for name in getattr(charts, "__all__", ()):
        assert getattr(ia.plot, name) is getattr(charts, name)
        assert name in names


# ---------------------------------------------------------------------- process order


def centers(diagram: Diagram) -> dict[str, tuple[float, float]]:
    return {k: ((x0 + x1) / 2, (y0 + y1) / 2) for k, (x0, y0, x1, y1) in boxes(diagram).items()}


def rework(diagram: Diagram) -> set[tuple[str, str]]:
    """The edges drawn against the flow (dashed)."""
    return {
        (g.data["source"], g.data["target"])
        for g, _, _ in groups(diagram, "edge")
        if "terminal" not in g.classes and g.children[0].dash
    }


@pytest.mark.parametrize("metric", ["frequency", "mean_duration"])
def test_request_handling_reads_in_process_order(metric: str) -> None:
    diagram = ia.plot.process_map(ia.datasets.request_handling(), metric=metric)
    y = {name: c[1] for name, c in centers(diagram).items()}
    for name in ("examine casually", "check ticket", "examine thoroughly"):
        assert y["register request"] < y[name] < y["decide"]
    back = rework(diagram)
    dfg = DFG.from_log(ia.datasets.request_handling())
    leaving = {e for e in back if e[0] == "reinitiate request"}
    assert leaving == {e for e in dfg.edges if e[0] == "reinitiate request"}
    assert len(leaving) >= 2
    others = back - leaving
    for a, b in others:  # only one direction of an a <-> b pair
        assert (b, a) in dfg.edges
        assert (b, a) not in back
    end_y = next(y0 for _, _, y0 in groups(diagram, "end"))
    assert end_y > max(y.values())


def test_request_handling_left_to_right() -> None:
    diagram = ia.plot.process_map(ia.datasets.request_handling(), direction="LR")
    x = {name: c[0] for name, c in centers(diagram).items()}
    assert x["register request"] < x["check ticket"] < x["decide"] < x["pay compensation"]
    assert x["decide"] < x["reinitiate request"]


def sequence_with_rework(names: list[str]) -> ia.EventLog:
    main = list(names)
    traces = [main] * 20
    for back_from, back_to in ((5, 2), (7, 3), (9, 0), (4, 1)):
        traces += [main[: back_from + 1] + main[back_to:]] * 3
    return ia.EventLog.from_traces(traces)


@pytest.mark.parametrize("as_dfg", [False, True])
def test_sequence_with_rework_is_one_straight_line(as_dfg: bool) -> None:
    names = [f"step {i:02d}" for i in range(10)]
    log = sequence_with_rework(names)
    diagram = ia.plot.process_map(DFG.from_log(log) if as_dfg else log)
    at = centers(diagram)
    assert len({round(at[name][0], 6) for name in names}) == 1
    ys = [at[name][1] for name in names]
    assert ys == sorted(ys)
    assert rework(diagram) == {
        (names[5], names[2]),
        (names[7], names[3]),
        (names[9], names[0]),
        (names[4], names[1]),
    }


def test_process_order_is_independent_of_activity_names() -> None:
    names = [f"step {i:02d}" for i in range(10)]
    shuffled = ["q", "c", "x", "a", "m", "z", "b", "k", "e", "d"]
    first = ia.plot.process_map(sequence_with_rework(names))
    second = ia.plot.process_map(sequence_with_rework(shuffled))
    a, b = centers(first), centers(second)

    def ranks(ys: list[float]) -> list[int]:
        levels = sorted({round(y, 3) for y in ys})
        return [levels.index(round(y, 3)) for y in ys]

    assert ranks([a[n][1] for n in names]) == ranks([b[n][1] for n in shuffled]) == list(range(10))
    assert len({round(b[n][0], 6) for n in shuffled}) == 1
    mapping = dict(zip(names, shuffled, strict=True))
    assert {(mapping[s], mapping[t]) for s, t in rework(first)} == rework(second)
    assert first.to_svg() == ia.plot.process_map(sequence_with_rework(names)).to_svg()


def test_acyclic_map_has_no_rework_edges() -> None:
    log = ia.EventLog.from_text("abd*5, acd*3, ad*2, abcd")
    assert rework(ia.plot.process_map(log)) == set()
    assert rework(ia.plot.process_map(DFG.from_log(log))) == set()


def test_order_measures() -> None:
    from intarsia.plot._order import merge_orders, order_from_graph, order_from_log

    log = ia.datasets.request_handling()
    order = order_from_log(log)
    assert order["register request"] == 0.0
    assert order["decide"] < order["reinitiate request"] < order["pay compensation"]
    assert set(order_from_log(log, ["decide", "check ticket"])) == {"decide", "check ticket"}
    assert order_from_log(ia.EventLog.from_traces([])) == {}
    dfg = DFG.from_log(log)
    flow = order_from_graph(dfg.activities, dfg.edges, dfg.start_activities, dfg.end_activities)
    assert flow is not None
    assert flow["register request"] == 0.0
    assert flow["decide"] < flow["reinitiate request"] < flow["pay compensation"]
    assert order_from_graph("ab", {("a", "b"): 1.0}, {}, {}) is None  # no start: no order
    lost = order_from_graph("abc", {("a", "b"): 1.0}, {"a": 1.0}, {"b": 1.0})
    assert lost is not None
    assert lost["c"] == 1.0  # never reached: after everything else
    assert merge_orders([({"a": 0.0, "b": 1.0}, {"a": 1, "b": 1}), ({"b": 3.0}, {"b": 3})]) == {
        "a": 0.0,
        "b": 2.5,
    }
    assert merge_orders([(None, {})]) is None


def test_difference_map_follows_process_order() -> None:
    names = [f"step {i:02d}" for i in range(10)]
    before = sequence_with_rework(names)
    after = ia.EventLog.from_traces([names] * 10 + [names[:6] + names[2:]] * 8)
    diagram = ia.plot.difference_map(before, after)
    ys = [centers(diagram)[name][1] for name in names]
    assert ys == sorted(ys)


def test_width_legend_shows_distinct_values_from_the_data() -> None:
    import re

    for subject in (ia.datasets.request_handling(), ia.EventLog.from_text("ab*500, ac*20, abc*3")):
        svg = ia.plot.process_map(subject).to_svg()
        tail = svg[svg.index("Frequency (arrows)") :]
        widths = [
            float(w)
            for w in re.findall(
                r'<path d="M[^"]*" fill="none" stroke="[^"]*" stroke-width="([0-9.]+)"', tail
            )
        ]
        assert 2 <= len(widths) <= 3
        assert all(b - a >= 0.9 for a, b in itertools.pairwise(widths))
        assert ">0<" not in tail
    single = ia.plot.process_map(ia.EventLog.from_text("ab*4")).to_svg()
    assert "Frequency (arrows)" in single


# ---------------------------------------------------------------------- snapshots


def canonical() -> dict[str, Diagram]:
    net = small_net()
    return {
        "process_map": ia.plot.process_map(DFG.from_log(ia.EventLog.from_text(LOG)), title="Toy"),
        "petri_net": ia.plot.petri_net(net),
        "process_tree": ia.plot.process_tree(ia.seq("a", ia.xor("b", "c"), ia.loop("d", ia.tau()))),
    }


@pytest.mark.parametrize("name", ["process_map", "petri_net", "process_tree"])
def test_golden_svg(name: str) -> None:
    svg = canonical()[name].to_svg()
    path = SNAPSHOTS / f"{name}.svg"
    if os.environ.get("INTARSIA_UPDATE_SNAPSHOTS"):
        path.write_text(svg, encoding="utf-8")
    assert svg == path.read_text(encoding="utf-8"), (
        f"{path.name} changed; look at the new drawing and, if it is intended, rerun with "
        "INTARSIA_UPDATE_SNAPSHOTS=1"
    )


# ---------------------------------------------------------------------- difference map of an experiment


def experiment(n: int = 600) -> ia.EventLog:
    return ia.datasets.ab_test_example(n_cases=n)


def texts(diagram: Diagram) -> list[str]:
    root = ET.fromstring(diagram.to_svg())
    return ["".join(node.itertext()) for node in root.iter("{http://www.w3.org/2000/svg}text")]


def test_difference_map_of_one_log_by_attribute() -> None:
    log = experiment()
    diagram = ia.plot.difference_map(log, by="arm")
    found = texts(diagram)
    # the legend says which way the difference goes, with the names of the arms
    assert "Share of cases (treatment \u2212 control)" in found
    # an activity that every case passes in both arms shows no change
    box = {g.data["activity"]: g for g, _, _ in groups(diagram, "activity")}
    labels = [c.text for c in box["visit"].children if isinstance(c, Text)]
    assert labels == ["visit", "0 pp"]
    # shares are differences in percentage points, with a real minus sign
    assert any(t.endswith(" pp") and t.startswith("+") for t in found)
    assert not any(t.startswith("-") for t in found)
    # the numbers are those of the experiment package
    graph = ia.experiment.compare_process(log, by="arm")
    delta = graph.node_metrics["case_share_delta"]["purchase"]
    shown = next(c.text for c in box["purchase"].children if isinstance(c, Text) and "pp" in c.text)
    assert float(shown.replace("\u2212", "-").replace(" pp", "")) == pytest.approx(
        delta * 100, abs=0.05
    )


def test_difference_map_default_attribute_and_control() -> None:
    log = experiment()
    assert ia.plot.difference_map(log).to_svg() == ia.plot.difference_map(log, by="arm").to_svg()
    swapped = ia.plot.difference_map(log, by="arm", control="treatment")
    assert "Share of cases (control \u2212 treatment)" in texts(swapped)
    with pytest.raises(RenderError, match="by="):
        ia.plot.difference_map(toy())
    with pytest.raises(RenderError, match="no case attribute 'nope'"):
        ia.plot.difference_map(log, by="nope")
    with pytest.raises(RenderError, match="first one is the control"):
        ia.plot.difference_map(log, log, by="arm")


def test_difference_map_of_a_comparison_graph() -> None:
    log = experiment()
    graph = ia.experiment.compare_process(log, by="arm")
    direct = ia.plot.difference_map(log, by="arm")
    named = ia.plot.difference_map(graph, labels=("control", "treatment"))
    assert named.to_svg() == direct.to_svg()
    # names and units come from the graph when it carries them
    told = graph.with_meta(arms=["old", "new"], by="arm", units={"probability": "share"})
    found = texts(ia.plot.difference_map(told, metric="probability"))
    assert "Probability of the step (new \u2212 old)" in found
    # a layer may be named with or without its suffix
    assert (
        ia.plot.difference_map(graph, metric="probability_delta").to_svg()
        == ia.plot.difference_map(graph, metric="probability").to_svg()
    )
    with pytest.raises(ia.OptionError, match="must be one of 'case_share'"):
        ia.plot.difference_map(graph, metric="nope")
    with pytest.raises(ia.OptionError, match="Did you mean 'probability'"):
        ia.plot.difference_map(graph, metric="probabilty")
    with pytest.raises(ia.OptionError, match='"case_share" says how many cases pass'):
        ia.plot.difference_map(log, by="arm", metric="share")


def test_units_decide_the_format() -> None:
    log = experiment()
    seconds = texts(ia.plot.difference_map(log, by="arm", metric="mean_duration"))
    assert "Mean time between activities (treatment \u2212 control)" in seconds
    assert any(t.startswith("\u2212") and t.endswith("s") for t in seconds)
    counts = texts(ia.plot.difference_map(log, by="arm", metric="frequency"))
    assert any(t.lstrip("+\u2212").replace(",", "").isdigit() and t[0] in "+\u2212" for t in counts)
    custom = texts(ia.plot.difference_map(log, by="arm", format=lambda v: f"<{v:.3f}>"))
    assert any(t.startswith("<") and t.endswith(">") for t in custom)
    # a unit given by the graph wins over the name of the layer
    graph = DFG({("a", "b"): 5}).with_edge_metric("wait_delta", {("a", "b"): -56.0})
    assert "\u221256" in texts(ia.plot.difference_map(graph, metric="wait"))
    timed = graph.with_meta(units={"wait": "seconds"})
    assert "\u221256s" in texts(ia.plot.difference_map(timed, metric="wait"))


def test_what_is_not_significant_is_faded_by_default() -> None:
    log = experiment(2000)
    graph = ia.experiment.compare_process(log, by="arm")
    flags = graph.node_metrics["significant"]
    assert any(flags.values())
    assert not all(flags.values())
    diagram = ia.plot.difference_map(log, by="arm")
    opacity = {g.data["activity"]: g.opacity for g, _, _ in groups(diagram, "activity")}
    for activity, flag in flags.items():
        assert (opacity[activity] == 1.0) == bool(flag), activity
    assert "faded: not significant" in texts(diagram)
    plain = ia.plot.difference_map(log, by="arm", significant=False)
    assert {g.opacity for g, _, _ in groups(plain, "activity")} == {1.0}
    assert "faded: not significant" not in texts(plain)


def test_the_diverging_legend_labels_both_ends() -> None:
    for metric in ("case_share", "probability", "mean_duration", "frequency"):
        found = texts(
            ia.plot.difference_map(experiment(), by="arm", metric=metric, edge_labels=False)
        )
        boxes = {t for t in found if t[:1] in "+\u2212"}
        assert any(t.startswith("+") for t in boxes), metric
        assert any(t.startswith("\u2212") for t in boxes), metric


def test_two_bare_graphs_compare_their_event_shares() -> None:
    a = DFG({("a", "b"): 8, ("b", "c"): 8})
    b = DFG({("a", "b"): 4, ("b", "c"): 4, ("a", "c"): 4})
    found = texts(ia.plot.difference_map(a, b, labels=("before", "after")))
    assert "Share of events (after \u2212 before)" in found
    assert any("only after" in t for t in found)
    assert "dashed: only in before or after" in found


def test_more_than_two_arms_need_a_treatment() -> None:
    log = ia.datasets.request_handling()  # channel: web, email, phone
    with pytest.raises(ia.OptionError) as caught:
        ia.plot.difference_map(log, by="channel", control="web")
    message = str(caught.value)
    assert "compare_process" not in message
    assert "'email', 'phone', 'web'" in message
    assert "difference_map(log, by='channel', control='web', treatment='email')" in message
    with pytest.raises(ia.OptionError, match="control='email', treatment='phone'"):
        ia.plot.difference_map(log, by="channel")
    with pytest.raises(ia.OptionError, match="Did you mean 'email'"):
        ia.plot.difference_map(log, by="channel", control="web", treatment="emial")
    with pytest.raises(ia.OptionError, match="same arm"):
        ia.plot.difference_map(log, by="channel", control="web", treatment="web")

    diagram = ia.plot.difference_map(
        log, by="channel", control="web", treatment="phone", significant=False
    )
    assert "Share of cases (phone \u2212 web)" in texts(diagram)
    parts = log.split_by("channel")
    direct = ia.plot.difference_map(
        parts["web"], parts["phone"], labels=("web", "phone"), significant=False
    )
    assert diagram.to_svg() == direct.to_svg()


def test_treatment_with_two_arms_can_swap_the_sides() -> None:
    log = experiment()
    swapped = ia.plot.difference_map(log, by="arm", treatment="control")
    assert "Share of cases (control \u2212 treatment)" in texts(swapped)
    assert swapped.to_svg() == ia.plot.difference_map(log, by="arm", control="treatment").to_svg()
    with pytest.raises(RenderError, match="treatment="):
        ia.plot.difference_map(log, log, treatment="treatment")


def test_difference_map_in_a_pipeline() -> None:
    log = experiment()
    arms = log.split_by("arm")
    piped = arms["control"] | ia.plot.difference_map(
        other=arms["treatment"], labels=("control", "treatment")
    )
    assert piped.to_svg() == ia.plot.difference_map(log, by="arm").to_svg()
    assert (log | ia.plot.difference_map(by="arm")).to_svg() == piped.to_svg()


# ---------------------------------------------------------------------- time on the map


def timed_log() -> ia.EventLog:
    return ia.datasets.support_tickets()


def test_durations_color_arrows_by_waiting_and_boxes_by_service() -> None:
    log = timed_log()
    assert log.roles.start_timestamp is not None
    found = texts(ia.plot.process_map(log, metric="mean_duration"))
    assert "Mean service time (activities)" in found
    assert "Mean time between activities (arrows)" in found
    median = texts(ia.plot.process_map(log, metric="median_duration"))
    assert "Median service time (activities)" in median
    # the simplified map keeps the service times of the activities it keeps
    simple = texts(ia.plot.process_map(log, metric="mean_duration", activities=0.8, paths=0.5))
    assert "Mean service time (activities)" in simple
    # an explicit choice for the boxes is respected
    chosen = texts(ia.plot.process_map(log, metric="mean_duration", node_metric="frequency"))
    assert "Frequency (activities)" in chosen


def test_without_start_timestamps_the_boxes_stay_plain() -> None:
    found = texts(ia.plot.process_map(toy(), metric="mean_duration"))
    assert "Mean time between activities (arrows)" in found
    assert not any("service time" in t for t in found)


# ---------------------------------------------------------------------- order of a net


def test_a_net_is_laid_out_in_process_order() -> None:
    log = ia.datasets.request_handling()
    diagram = ia.plot.petri_net(ia.discover.alpha(log), direction="LR")
    x = {g.data["name"]: cx for g, cx, _ in groups(diagram, "transition")}
    assert x["register request"] < x["examine thoroughly"] < x["decide"]
    assert x["register request"] < x["examine casually"] < x["decide"]
    assert x["register request"] < x["check ticket"] < x["decide"]
    assert x["decide"] < x["pay compensation"]
    assert x["decide"] < x["reinitiate request"]
    # the two examinations are alternatives: they sit in the same column
    assert abs(x["examine thoroughly"] - x["examine casually"]) < 40
