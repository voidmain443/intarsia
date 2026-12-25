"""BPMN across modules: conversion keeps the behaviour, files and drawings are valid."""

from __future__ import annotations

import pathlib
import pickle
import xml.dom.minidom

import pytest
from hypothesis import given, settings

import intarsia as ia
from intarsia.testing import strategies as ist


def test_bpmn_of_a_discovered_tree_behaves_like_the_tree(
    dataset: ia.EventLog, tmp_path: pathlib.Path
) -> None:
    tree = ia.discover.inductive(dataset, noise=0.2)
    model = ia.convert.to_bpmn(tree)
    assert set(model.activities) == set(tree.activities)
    assert not model.problems()

    net = ia.convert.to_petri(model)
    assert ia.conform.soundness(net).sound
    assert ia.conform.fitness(dataset, model=net) == pytest.approx(
        ia.conform.fitness(dataset, model=tree)
    )

    ia.io.write(model, tmp_path / "model.bpmn")
    xml.dom.minidom.parse(str(tmp_path / "model.bpmn"))
    assert ia.io.read(tmp_path / "model.bpmn") == model
    assert ia.BPMN.from_dict(model.to_dict()) == model
    assert pickle.loads(pickle.dumps(model)) == model

    xml.dom.minidom.parseString(ia.plot.bpmn(model).to_svg())
    assert model._repr_svg_().lstrip().startswith("<svg")


def test_bpmn_of_a_dfg_replays_the_log(dataset: ia.EventLog) -> None:
    model = ia.convert.to_bpmn(ia.discover.dfg(dataset))
    assert ia.conform.fitness(dataset, model=ia.convert.to_petri(model)) == 1.0


@settings(max_examples=30)
@given(tree=ist.process_trees(max_leaves=5))
def test_any_tree_goes_to_bpmn_and_back_with_the_same_alignments(tree: ia.ProcessTree) -> None:
    log = ia.EventLog.from_text("abc, acb, ab, ba, e, abcde")
    model = ia.convert.to_bpmn(tree)
    through_bpmn = ia.conform.alignments(log, model=ia.convert.to_petri(model))
    direct = ia.conform.alignments(log, model=tree)
    assert through_bpmn.cost == direct.cost
    back = ia.convert.to_tree(model)
    assert ia.conform.alignments(log, model=back).cost == direct.cost


def test_a_net_that_bpmn_cannot_express_is_refused_with_a_reason() -> None:
    net = ia.discover.alpha(ia.datasets.request_handling())
    with pytest.raises(ia.ModelError, match="free-choice"):
        ia.convert.to_bpmn(net)


def test_a_pipeline_ends_in_a_bpmn_model(requests_log: ia.EventLog, tmp_path: pathlib.Path) -> None:
    model = requests_log | ia.discover.inductive() | ia.convert.to_bpmn()
    diagram = model.plot(title="Request handling")
    for extension in ("svg", "png", "pdf", "html"):
        diagram.save(tmp_path / f"model.{extension}")
    assert "Request handling" in (tmp_path / "model.svg").read_text(encoding="utf-8")


def test_a_pipeline_ends_in_a_bpmn_picture(requests_log: ia.EventLog) -> None:
    drawn = requests_log | ia.discover.inductive() | ia.convert.to_bpmn() | ia.plot.bpmn()  # F-005
    assert "<svg" in drawn.to_svg()
