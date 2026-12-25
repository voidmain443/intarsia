"""HeuristicsNet: dependency graph container."""

from __future__ import annotations

import json
import pickle

import pytest

import intarsia as ia
from intarsia.models import HeuristicsEdge, HeuristicsNet


@pytest.fixture
def net() -> HeuristicsNet:
    return HeuristicsNet(
        {
            ("a", "b"): (9, 0.9),
            ("a", "c"): (8, 0.88),
            ("b", "d"): (9, 0.9),
            ("c", "d"): HeuristicsEdge(8, 0.88),
        },
        activity_counts={"a": 10, "b": 9, "c": 8, "d": 10},
        start_activities={"a": 10},
        end_activities={"d": 10},
        output_bindings={"a": {frozenset({"b", "c"}): 7, frozenset({"b"}): 2, frozenset({"c"}): 1}},
        input_bindings={"d": {frozenset({"b", "c"}): 7, frozenset({"b"}): 3}},
    )


def test_data(net: HeuristicsNet) -> None:
    assert net.activities == ("a", "b", "c", "d")
    assert net.edges["a", "b"] == HeuristicsEdge(frequency=9, dependency=0.9)
    assert net.edges["c", "d"].dependency == 0.88
    assert list(net.edges) == [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")]
    assert dict(net.activity_counts) == {"a": 10, "b": 9, "c": 8, "d": 10}
    assert dict(net.start_activities) == {"a": 10}
    assert dict(net.end_activities) == {"d": 10}
    assert net.n_cases == 10
    assert net.successors("a") == ("b", "c")
    assert net.predecessors("d") == ("b", "c")
    assert net.has_bindings
    assert net.output_bindings["a"][frozenset({"b", "c"})] == 7
    assert net.input_bindings["d"][frozenset({"b"})] == 3
    assert repr(net) == "HeuristicsNet(4 activities · 4 dependencies · 10 cases)"
    with pytest.raises(KeyError):
        net.successors("zz")
    for view in (
        net.edges,
        net.activity_counts,
        net.start_activities,
        net.output_bindings,
        net.output_bindings["a"],
    ):
        with pytest.raises(TypeError):
            view["x"] = 1  # type: ignore[index]


def test_defaults_and_validation() -> None:
    bare = HeuristicsNet({("a", "b"): (1, 1.0)}, activities=["z"], n_cases=4)
    assert bare.activities == ("a", "b", "z")
    assert dict(bare.activity_counts) == {"a": 0, "b": 0, "z": 0}
    assert not bare.has_bindings
    assert bare.input_bindings == {}
    assert bare.n_cases == 4
    assert HeuristicsNet().activities == ()
    assert (
        repr(HeuristicsNet({("a", "a"): (1, 0.5)}, n_cases=1))
        == "HeuristicsNet(1 activity · 1 dependency · 1 case)"
    )
    for bad in (
        {("a", "b"): 3},
        {("a", "b"): (1, 1.5)},
        {("a", "b"): (-1, 0.5)},
        {("a",): (1, 0.5)},
        {("a", "b"): (1.5, 0.5)},
    ):
        with pytest.raises(ia.ModelError):
            HeuristicsNet(bad)  # type: ignore[arg-type]
    with pytest.raises(ia.ModelError, match="unknown activity 'q'"):
        HeuristicsNet({("a", "b"): (1, 1.0)}, output_bindings={"q": {frozenset({"a"}): 1}})
    with pytest.raises(ia.ModelError, match=r"unknown activities \['q'\]"):
        HeuristicsNet({("a", "b"): (1, 1.0)}, output_bindings={"a": {frozenset({"q"}): 1}})


def test_table_and_serialization(net: HeuristicsNet) -> None:
    table = net.to_table()
    assert table.columns == ("source", "target", "frequency", "dependency")
    assert table["frequency"].tolist() == [9, 8, 9, 8]
    assert table["dependency"].tolist() == [0.9, 0.88, 0.9, 0.88]
    data = net.to_dict()
    assert data["output_bindings"]["a"][0] == [["b"], 2]
    restored = HeuristicsNet.from_dict(json.loads(json.dumps(data)))
    assert restored == net
    assert restored.to_dict() == data
    assert pickle.loads(pickle.dumps(net)) == net
    assert net != HeuristicsNet({("a", "b"): (9, 0.9)})
    assert (net == 3) is False
    with pytest.raises(TypeError):
        hash(net)
    assert ia.HeuristicsNet is HeuristicsNet
