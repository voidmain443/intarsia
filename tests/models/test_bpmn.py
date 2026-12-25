"""The BPMN model: construction, validation, queries, equality, serialization."""

from __future__ import annotations

import copy
import json
import pickle

import pytest

import intarsia as ia
from intarsia.models.bpmn import BPMN, BPMNFlow, BPMNNode


def order() -> BPMN:
    return BPMN(
        [
            ("start", "start"),
            ("register", "task", "register"),
            ("split", "exclusive"),
            ("pay", "task", "pay"),
            ("reject", "task", "reject"),
            ("join", "exclusive"),
            ("end", "end"),
        ],
        [
            ("start", "register"),
            ("register", "split"),
            ("split", "pay", "accepted"),
            ("split", "reject"),
            ("pay", "join"),
            ("reject", "join"),
            ("join", "end"),
        ],
        name="Order",
    )


def test_construction_from_tuples_and_from_objects_agree() -> None:
    model = order()
    same = BPMN(model.nodes, model.flows, name="Order")
    assert model == same
    assert hash(model) == hash(same)
    assert [flow.id for flow in model.flows] == [f"flow{i}" for i in range(1, 8)]
    assert model.flow("flow3") == BPMNFlow("flow3", "split", "pay", "accepted")
    assert model.node("pay") == BPMNNode("pay", "task", "pay")
    assert repr(model) == "BPMN('Order': 3 tasks · 2 gateways · 7 flows)"
    assert repr(BPMN()) == "BPMN(0 tasks · 0 gateways · 0 flows)"


def test_queries() -> None:
    model = order()
    assert (model.n_nodes, model.n_flows, len(model)) == (7, 7, 7)
    assert model.activities == ("pay", "register", "reject")
    assert [node.id for node in model.tasks] == ["register", "pay", "reject"]
    assert [node.id for node in model.gateways] == ["split", "join"]
    assert [node.id for node in model.start_events] == ["start"]
    assert [node.id for node in model.end_events] == ["end"]
    assert [flow.target for flow in model.outgoing("split")] == ["pay", "reject"]
    assert [flow.source for flow in model.incoming(model.node("join"))] == ["pay", "reject"]
    assert [node.id for node in model.successors("split")] == ["pay", "reject"]
    assert [node.id for node in model.predecessors("join")] == ["pay", "reject"]
    assert "pay" in model
    assert "flow1" in model
    assert "nothing" not in model
    assert [node.id for node in model][:2] == ["start", "register"]
    assert model.problems() == ()
    node = model.node("split")
    assert (node.is_gateway, node.is_event, node.is_task, node.label) == (True, False, False, None)
    assert model.node("pay").label == "pay"


def test_equality_ignores_order_and_the_process_name() -> None:
    model = order()
    shuffled = BPMN(reversed(model.nodes), reversed(model.flows), name="another name")
    assert model == shuffled
    assert hash(model) == hash(shuffled)
    assert model != model.map_labels({"pay": "pay now"})
    assert model != "Order"
    assert len({model, shuffled, model.with_name("x")}) == 1


def test_the_model_is_immutable() -> None:
    model = order()
    with pytest.raises(AttributeError):
        model.name = "x"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        model.node("pay").name = "x"  # type: ignore[misc]
    assert model.copy() is model
    assert copy.deepcopy(model) == model


def test_dict_json_and_pickle_round_trips() -> None:
    model = BPMN(
        [
            BPMNNode("s", "start", "주문 접수", "message", "영업"),
            BPMNNode("t", "task", "재고 확인", "serviceTask", "창고"),
            BPMNNode("e", "end"),
        ],
        [BPMNFlow("f1", "s", "t", "항상"), BPMNFlow("f2", "t", "e")],
        name="주문",
    )
    data = json.loads(json.dumps(model.to_dict(), ensure_ascii=False))
    back = BPMN.from_dict(data)
    assert back == model
    assert back.name == "주문"
    assert back.nodes == model.nodes
    assert back.flows == model.flows
    assert model.lanes == ("영업", "창고")
    again = pickle.loads(pickle.dumps(model))
    assert again == model
    assert again.name == model.name


@pytest.mark.parametrize(
    ("nodes", "flows", "message"),
    [
        ([("a", "task", "a"), ("a", "task", "b")], [], "already has a node"),
        ([("a", "task", "a")], [("a", "b")], "names the"),
        ([("a", "start"), ("b", "task", "b")], [("b", "a")], "leads into the start event"),
        ([("a", "end"), ("b", "task", "b")], [("a", "b")], "leaves the end event"),
        ([("a", "circle")], [], "kind must be one of"),
        ([("", "task")], [], "non-empty str"),
        (["a"], [], "a node is a BPMNNode"),
        ([("a", "task", "a")], ["a"], "a flow is a BPMNFlow"),
        (
            [("a", "task", "a"), ("b", "task", "b")],
            [BPMNFlow("f", "a", "b"), BPMNFlow("f", "b", "a")],
            "already has an element",
        ),
    ],
)
def test_invalid_models_are_refused(nodes: list, flows: list, message: str) -> None:
    with pytest.raises(ia.ModelError, match=message):
        BPMN(nodes, flows)


def test_unknown_elements_are_reported() -> None:
    model = order()
    with pytest.raises(ia.ModelError, match="no node 'x'"):
        model.outgoing("x")
    with pytest.raises(ia.ModelError, match="no flow 'x'"):
        model.flow("x")
    with pytest.raises(ia.ModelError, match="must be a str"):
        BPMN(name=3)  # type: ignore[arg-type]


def test_problems_names_what_is_wrong() -> None:
    model = BPMN(
        [
            ("s", "start"),
            ("a", "task", "a"),
            ("lost", "task", "lost"),
            ("g", "exclusive"),
            ("or", "inclusive"),
            ("e", "end"),
        ],
        [("s", "a"), ("a", "g"), ("g", "or"), ("or", "e"), ("or", "e")],
    )
    found = "\n".join(model.problems())
    assert "'lost'" in found
    assert "has no incoming flow" in found
    assert "has no outgoing flow" in found
    assert "neither splits nor joins" in found
    assert "cannot be executed" in found
    assert BPMN([("a", "task", "a")]).problems()[:2] == (
        "the model has no start event",
        "the model has no end event",
    )


def test_map_labels_and_tables() -> None:
    model = order()
    upper = model.map_labels(str.upper)
    assert upper.activities == ("PAY", "REGISTER", "REJECT")
    assert model.map_labels({"pay": "settle"}).node("pay").name == "settle"
    with pytest.raises(ia.ModelError, match="not a str"):
        model.map_labels(lambda name: 1)  # type: ignore[arg-type,return-value]
    flows = model.to_table()
    assert flows.columns == ("id", "source", "target", "name")
    assert flows.n_rows == 7
    nodes = model.node_table()
    assert nodes.n_rows == 7
    assert "kind" in nodes.columns


def test_plot_and_svg_delegate_to_intarsia_plot() -> None:
    model = order()
    diagram = model.plot(title="Order")
    assert isinstance(diagram, ia.viz.Diagram)
    svg = model._repr_svg_()
    assert svg.startswith("<svg")
    assert "register" in svg
