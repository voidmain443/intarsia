"""intarsia.plot.bpmn: the layout routes flows around nodes, the drawing follows BPMN notation."""

from __future__ import annotations

import itertools
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from hypothesis import given, settings

import intarsia as ia
from intarsia.convert import to_bpmn
from intarsia.models import loop, par, seq, tau, xor
from intarsia.models.bpmn import BPMN, BPMNNode
from intarsia.plot._bpmn import BPMNLayout, bpmn, bpmn_layout
from intarsia.testing import strategies as ist
from intarsia.viz import Diagram, RenderError, available_themes

L2 = "abcd*3, acbd*4, abcefbcd*2, abcefcbd, acbefbcd*2, acbefbcefcbd"
NESTED = seq(
    "register",
    xor(seq("check", par("approve", "notify")), "reject", tau()),
    loop(seq("pack", xor("ship", "pick up")), "repack"),
    "close",
)


def sizes(model: BPMN) -> dict[str, tuple[float, float]]:
    return {
        node.id: (90.0, 44.0) if node.is_task else (38.0, 38.0) if node.is_gateway else (30.0, 30.0)
        for node in model.nodes
    }


def faults(model: BPMN, layout: BPMNLayout) -> list[str]:
    """Everything that makes a layout unreadable: empty if it is clean."""
    found: list[str] = []
    boxes = layout.nodes
    for a, b in itertools.combinations(model.nodes, 2):
        one, two = boxes[a.id], boxes[b.id]
        if (
            one.left < two.right - 0.5
            and two.left < one.right - 0.5
            and one.top < two.bottom - 0.5
            and two.top < one.bottom - 0.5
        ):
            found.append(f"{a.id} and {b.id} overlap")
    for flow in model.flows:
        points = layout.flows[flow.id]
        if len(points) < 2:
            found.append(f"{flow.id} has no line")
            continue
        for (x1, y1), (x2, y2) in itertools.pairwise(points):
            if abs(x1 - x2) > 0.01 and abs(y1 - y2) > 0.01:
                found.append(f"{flow.id} has a slanted segment")
            for node in model.nodes:
                box = boxes[node.id]
                inside = 2.0  # touching the border is how a flow starts and ends
                if (
                    min(x1, x2) < box.right - inside
                    and max(x1, x2) > box.left + inside
                    and min(y1, y2) < box.bottom - inside
                    and max(y1, y2) > box.top + inside
                ):
                    found.append(f"{flow.id} ({flow.source} -> {flow.target}) crosses {node.id}")
        for (x, y), key in ((points[0], flow.source), (points[-1], flow.target)):
            box = boxes[key]
            on_border = (
                box.left - 0.5 <= x <= box.right + 0.5
                and box.top - 0.5 <= y <= box.bottom + 0.5
                and (
                    min(abs(x - box.left), abs(x - box.right)) < 0.5
                    or min(abs(y - box.top), abs(y - box.bottom)) < 0.5
                )
            )
            if not on_border:
                found.append(f"{flow.id} does not touch the border of {key}")
        for x, y in points:
            if not (-0.5 <= x <= layout.width + 0.5 and -0.5 <= y <= layout.height + 0.5):
                found.append(f"{flow.id} leaves the drawing")
    return found


EXAMPLES = {
    "sequence": to_bpmn(seq("a", "b", "c")),
    "nested": to_bpmn(NESTED),
    "request": to_bpmn(ia.discover.inductive(ia.datasets.request_handling())),
    "dfg": to_bpmn(ia.discover.dfg(ia.EventLog.from_text(L2))),
    "optional": to_bpmn(seq("a", par(xor("b", tau()), "c"), "d")),
    "redo": to_bpmn(loop("a", tau())),
    "self loop": to_bpmn(ia.discover.dfg(ia.EventLog.from_text("aab, ab, abb"))),
    "empty": to_bpmn(tau()),
}


@pytest.mark.parametrize("name", EXAMPLES)
@pytest.mark.parametrize("direction", ["LR", "TB", "RL", "BT"])
def test_flows_run_at_right_angles_around_the_nodes(name: str, direction: str) -> None:
    model = EXAMPLES[name]
    shapes = sizes(model)
    if direction in ("TB", "BT"):
        shapes = {key: (w, h) for key, (w, h) in shapes.items()}
    layout = bpmn_layout(model, shapes=shapes, direction=direction)  # type: ignore[arg-type]
    assert faults(model, layout) == []
    assert set(layout.nodes) == {node.id for node in model.nodes}
    assert set(layout.flows) == {flow.id for flow in model.flows}


@settings(deadline=None, max_examples=60)
@given(ist.process_trees(max_leaves=7))
def test_no_tree_gives_a_flow_through_a_node(tree: ia.ProcessTree) -> None:
    model = to_bpmn(tree)
    assert faults(model, bpmn_layout(model, shapes=sizes(model))) == []


@settings(deadline=None, max_examples=40)
@given(ist.event_logs(max_cases=6, max_length=6))
def test_no_dfg_gives_a_flow_through_a_node(log: ia.EventLog) -> None:
    if log.n_events == 0:
        return
    model = to_bpmn(ia.discover.dfg(log))
    assert faults(model, bpmn_layout(model, shapes=sizes(model))) == []


def test_the_flow_runs_from_left_to_right_by_default() -> None:
    model = EXAMPLES["nested"]
    layout = bpmn_layout(model, shapes=sizes(model))
    first, last = layout.nodes["start"], layout.nodes["end"]
    assert all(first.x <= box.x <= last.x for box in layout.nodes.values())
    down = bpmn_layout(model, shapes=sizes(model), direction="TB")
    assert all(down.nodes["start"].y <= box.y <= down.nodes["end"].y for box in down.nodes.values())


def test_a_split_leaves_a_gateway_at_its_corners() -> None:
    model = to_bpmn(seq("a", xor("b", "c"), "d"))
    layout = bpmn_layout(model, shapes=sizes(model))
    split = next(node for node in model.gateways if len(model.outgoing(node)) == 2)
    box = layout.nodes[split.id]
    starts = {layout.flows[flow.id][0] for flow in model.outgoing(split)}
    assert starts == {(box.x, box.top), (box.x, box.bottom)}
    join = next(node for node in model.gateways if len(model.incoming(node)) == 2)
    box = layout.nodes[join.id]
    assert {layout.flows[f.id][-1] for f in model.incoming(join)} == {
        (box.x, box.top),
        (box.x, box.bottom),
    }


def test_flows_within_one_rank_and_to_the_same_node_stay_at_right_angles() -> None:
    model = BPMN(
        [("s", "start"), ("a", "task", "a"), ("b", "task", "b"), ("c", "task", "c"), ("e", "end")],
        [("s", "a"), ("s", "b"), ("s", "c"), ("a", "c"), ("a", "b"), ("b", "b"), ("c", "e")],
    )
    layout = bpmn_layout(model, shapes=sizes(model))
    assert faults(model, layout) == []
    assert len(layout.flows["flow6"]) == 4


def test_the_layout_is_deterministic() -> None:
    model = EXAMPLES["request"]
    assert bpmn_layout(model, shapes=sizes(model)) == bpmn_layout(model, shapes=sizes(model))
    assert bpmn(model).to_svg() == bpmn(model).to_svg()


# ---------------------------------------------------------------- the drawing


def svg(diagram: Diagram) -> ET.Element:
    return ET.fromstring(diagram.to_svg())


def test_drawing_follows_the_notation() -> None:
    model = to_bpmn(seq("register", xor(par("pay", "pack"), "reject")))
    diagram = ia.plot.bpmn(model, title="Order")
    assert isinstance(diagram, Diagram)
    text = diagram.to_svg()
    for word in ("Order", "register", "pay", "pack", "reject"):
        assert word in text
    root = svg(diagram)
    tag = "{http://www.w3.org/2000/svg}"
    circles = root.findall(f".//{tag}circle")
    assert len(circles) >= 2  # the start and the end event
    widths = sorted(float(c.get("stroke-width", "0")) for c in circles)
    assert widths[-1] > 2 * widths[0]  # the end event has the thick ring
    assert len(root.findall(f".//{tag}rect")) >= 4  # the tasks (and the background)
    assert "Parallel gateway" in text
    assert "Exclusive gateway" in text


def test_other_models_are_converted_first() -> None:
    log = ia.EventLog.from_text("abcd*3, acbd*2, aed")
    tree = ia.discover.inductive(log)
    assert bpmn(tree).to_svg() == bpmn(to_bpmn(tree)).to_svg()
    assert isinstance(bpmn(ia.discover.dfg(log)), Diagram)
    with pytest.raises(RenderError, match="cannot draw"):
        bpmn(ia.discover.alpha(log))
    with pytest.raises((TypeError, RenderError)):
        bpmn("a model")  # type: ignore[arg-type]


def test_overlays_color_and_annotate_tasks() -> None:
    log = ia.datasets.request_handling()
    model = to_bpmn(ia.discover.inductive(log))
    counts = {name: float(len(name)) for name in model.activities}
    plain = bpmn(model).to_svg()
    drawn = bpmn(
        model,
        node_values=counts,
        node_labels={name: f"{len(name)} letters" for name in counts},
        value_title="Letters",
    ).to_svg()
    assert "Letters" in drawn
    assert "14 letters" in drawn
    assert drawn != plain
    without = bpmn(model, node_values=counts, value_title="Letters", legend=False)
    assert without.height < bpmn(model, node_values=counts, value_title="Letters").height
    by_id = bpmn(model, node_values={model.tasks[0].id: 3.0}).to_svg()
    assert by_id != plain
    with pytest.raises(RenderError, match="node_values"):
        bpmn(model, node_values={"no such task": 1.0})


def test_highlight_emphasizes_nodes_and_the_flows_between_them() -> None:
    model = to_bpmn(seq("a", xor("b", "c")))
    plain = bpmn(model).to_svg()
    marked = bpmn(model, highlight=["a", "b"]).to_svg()
    assert marked != plain
    with pytest.raises(RenderError, match="highlight"):
        bpmn(model, highlight=["zzz"])


@pytest.mark.parametrize("theme", available_themes())
def test_every_theme_draws(theme: str) -> None:
    model = EXAMPLES["nested"]
    text = bpmn(model, theme=theme).to_svg()
    assert "register" in text
    assert text != bpmn(model, theme="dark" if theme != "dark" else "light").to_svg()


def test_names_of_events_gateways_and_flows_are_drawn() -> None:
    model = BPMN(
        [
            BPMNNode("s", "start", "order received", "message"),
            BPMNNode("g", "inclusive", "what to do?"),
            BPMNNode("a", "task", "ship", "userTask"),
            BPMNNode("b", "task", "invoice"),
            BPMNNode("j", "inclusive"),
            BPMNNode("w", "intermediate", "wait", "catch:timer"),
            BPMNNode("e", "end", "done"),
        ],
        [
            ("s", "g"),
            ("g", "a", "in stock"),
            ("g", "b"),
            ("a", "j"),
            ("b", "j"),
            ("j", "w"),
            ("w", "e"),
        ],
    )
    text = bpmn(model).to_svg()
    for word in ("order received", "what to do?", "in stock", "wait", "done", "userTask"):
        assert word in text
    assert "in stock" not in bpmn(model, flow_labels=False).to_svg()


def test_hangul_and_long_names_fit_their_boxes() -> None:
    model = to_bpmn(
        seq(
            "주문 접수",
            xor("결제", "아주 긴 이름을 가진 활동은 여러 줄로 나뉘어 상자 안에 들어간다"),
        )
    )
    diagram = bpmn(model, title="주문 처리")
    text = diagram.to_svg()
    assert "주문 접수" in text
    assert "주문 처리" in text
    assert diagram.width < 900


def test_options_are_checked(tmp_path: Path) -> None:
    model = EXAMPLES["sequence"]
    with pytest.raises(ia.OptionError, match="direction"):
        bpmn(model, direction="XX")  # type: ignore[arg-type]
    with pytest.raises(RenderError, match="max_nodes"):
        bpmn(EXAMPLES["request"], max_nodes=5)
    assert isinstance(bpmn(EXAMPLES["request"], max_nodes=None), Diagram)
    bpmn(model).save(tmp_path / "model.svg")
    assert (tmp_path / "model.svg").read_text(encoding="utf-8").startswith("<svg")


def test_drawing_on_matplotlib_axes() -> None:
    plt = pytest.importorskip("matplotlib.pyplot")
    figure, ax = plt.subplots(figsize=(20, 5))
    try:
        assert bpmn(EXAMPLES["nested"], ax=ax) is ax
    finally:
        plt.close(figure)
