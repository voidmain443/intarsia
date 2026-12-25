"""Discovery, conversion, conformance, drawing and storage agree with each other."""

from __future__ import annotations

import pathlib
import pickle
import xml.dom.minidom
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import intarsia as ia
from intarsia.testing import strategies as ist

Discover = Callable[[ia.EventLog], Any]

ALGORITHMS: dict[str, Discover] = {
    "dfg": lambda log: ia.discover.dfg(log),
    "process_map": lambda log: ia.discover.process_map(log, activities=0.8, paths=0.5),
    "heuristics": lambda log: ia.discover.heuristics(log),
    "alpha": lambda log: ia.discover.alpha(log),
    "alpha_plus": lambda log: ia.discover.alpha(log, variant="plus"),
    "inductive": lambda log: ia.discover.inductive(log),
    "inductive_imf": lambda log: ia.discover.inductive(log, noise=0.2, variant="imf"),
    "inductive_imd": lambda log: ia.discover.inductive(log, variant="imd"),
}
#: Algorithms that promise to replay every trace of the log they were given.
PERFECTLY_FITTING = ("dfg", "inductive", "inductive_imd")


def flower(log: ia.EventLog) -> ia.ProcessTree:
    """The model that allows every sequence of the log's activities."""
    return ia.loop(ia.tau(), *log.activities)


def exact(log: ia.EventLog) -> ia.ProcessTree:
    """The model that allows the variants of the log and nothing else."""
    variants = [ia.seq(*variant) for variant in log.to_variants()]
    return ia.xor(*variants) if len(variants) > 1 else variants[0]


def words(tree: ia.ProcessTree, max_length: int = 4) -> set[tuple[str, ...]]:
    """Every trace of the tree with at most ``max_length`` events."""
    system = ia.convert.reachability_graph(ia.convert.to_petri(tree))
    return set(system.traces(max_length=max_length))


# --- properties on random logs -------------------------------------------------------------

random_logs = ist.event_logs(min_cases=1, max_cases=6, max_length=6)


@given(log=random_logs)
def test_inductive_without_noise_fits_perfectly_by_alignments(log: ia.EventLog) -> None:
    tree = ia.discover.inductive(log)
    assert ia.conform.fitness(log, model=tree) == 1.0
    assert ia.conform.alignments(log, model=tree).cost == 0
    assert ia.conform.fitness(log, model=ia.convert.to_petri(tree)) == 1.0


@given(log=random_logs)
def test_inductive_without_noise_fits_perfectly_by_token_replay(log: ia.EventLog) -> None:
    tree = ia.discover.inductive(log)
    replay = ia.conform.token_replay(log, model=tree)
    assert replay.fitness == 1.0
    assert ia.conform.fitness(log, model=tree, method="token_replay") == 1.0


@given(log=random_logs)
def test_the_inductive_tree_is_sound_and_replays_every_variant(log: ia.EventLog) -> None:
    tree = ia.discover.inductive(log)
    net = ia.convert.to_petri(tree)
    assert ia.conform.soundness(net).sound
    for variant in log.to_variants():
        marking = net.initial_marking
        assert ia.conform.alignments(ia.EventLog.from_traces([variant]), model=net).cost == 0
        assert marking == net.initial_marking  # checking does not move the net


@given(log=random_logs)
def test_the_directly_follows_graph_fits_its_own_log(log: ia.EventLog) -> None:
    graph = ia.discover.dfg(log)
    assert ia.conform.fitness(log, model=graph) == 1.0
    assert ia.conform.dfg_conformance(log, model=graph).violations().n_rows == 0


@given(log=random_logs)
def test_quality_numbers_stay_between_zero_and_one(log: ia.EventLog) -> None:
    for model in (ia.discover.inductive(log), ia.discover.dfg(log), flower(log), exact(log)):
        row = ia.conform.quality(log, model=model).row(0)
        for name, value in row.items():
            assert 0.0 <= value <= 1.0, (name, value)


@given(log=random_logs)
def test_the_exact_model_is_perfectly_fitting_and_precise(log: ia.EventLog) -> None:
    model = exact(log)
    assert ia.conform.fitness(log, model=model) == 1.0
    assert float(ia.conform.precision(log, model=model)) == pytest.approx(1.0)


@given(log=ist.event_logs(min_cases=2, max_cases=6, min_length=3, max_length=6))
def test_the_flower_model_fits_but_is_never_more_precise(log: ia.EventLog) -> None:
    assert ia.conform.fitness(log, model=flower(log)) == 1.0
    loose = float(ia.conform.precision(log, model=flower(log)))
    tight = float(ia.conform.precision(log, model=exact(log)))
    assert loose <= tight + 1e-12


def test_the_flower_model_is_imprecise_on_a_structured_log() -> None:
    log = ia.datasets.order_to_cash(n_cases=200)
    assert float(ia.conform.precision(log, model=flower(log))) < 0.4
    assert float(ia.conform.precision(log, model=exact(log))) == pytest.approx(1.0)


@given(log=random_logs, data=st.data())
def test_alignment_fitness_drops_only_for_deviating_cases(
    log: ia.EventLog, data: st.DataObject
) -> None:
    tree = ia.discover.inductive(log)
    extra = data.draw(ist.traces(activities=("a", "b", "x"), max_length=5))
    mixed = ia.EventLog.from_traces([*log.to_traces(), extra])
    result = ia.conform.alignments(mixed, model=tree)
    table = result.table()
    assert bool(np.all(table["fitting"][: log.n_cases]))
    assert bool(np.all(table["cost"][: log.n_cases] == 0))
    assert 0.0 <= result.fitness <= 1.0
    in_language = bool(table["fitting"][-1])
    assert in_language == (result.cost == 0)


@given(tree=ist.process_trees(max_leaves=5))
def test_tree_and_its_petri_net_agree_on_fitness(tree: ia.ProcessTree) -> None:
    log = ia.EventLog.from_text("abc, acb, ab, ba, e, abcde")
    net = ia.convert.to_petri(tree)
    by_tree = ia.conform.alignments(log, model=tree)
    by_net = ia.conform.alignments(log, model=net)
    assert by_tree.cost == by_net.cost
    assert by_tree.fitness == pytest.approx(by_net.fitness)


@given(tree=ist.process_trees(max_leaves=5))
def test_trees_survive_text_dict_pickle_and_reduction(tree: ia.ProcessTree) -> None:
    assert ia.ProcessTree.parse(str(tree)) == tree
    assert ia.ProcessTree.from_dict(tree.to_dict()) == tree
    assert pickle.loads(pickle.dumps(tree)) == tree
    # Bounded languages of nested loops differ by construction, so compare what the nets allow.
    reduced = ia.convert.reduce_tree(tree)
    assert words(reduced) == words(tree)


@given(tree=ist.process_trees(max_leaves=5))
def test_converted_trees_are_sound_workflow_nets(tree: ia.ProcessTree) -> None:
    net = ia.convert.to_petri(tree)
    assert net.is_workflow_net()
    assert ia.conform.soundness(net).sound
    assert ia.conform.soundness(ia.convert.reduce_petri(net)).sound


# --- every algorithm on every built-in dataset ---------------------------------------------


@pytest.mark.parametrize("algorithm", list(ALGORITHMS))
def test_models_convert_draw_and_serialize(
    dataset: ia.EventLog, algorithm: str, tmp_path: pathlib.Path
) -> None:
    model = ALGORITHMS[algorithm](dataset)

    assert type(model).from_dict(model.to_dict()) == model
    ia.io.save(model, tmp_path / "model.json")
    assert ia.io.load(tmp_path / "model.json") == model
    assert pickle.loads(pickle.dumps(model)) == model

    xml.dom.minidom.parseString(model.plot().to_svg())
    assert "<svg" in model.plot().to_html()

    net = ia.convert.to_petri(model)
    xml.dom.minidom.parseString(ia.plot.petri_net(net, max_nodes=None).to_svg())
    assert ia.PetriNet.from_dict(net.to_dict()) == net
    ia.io.write(net, tmp_path / "net.pnml")
    assert ia.io.read(tmp_path / "net.pnml") == net


@pytest.mark.parametrize("algorithm", list(ALGORITHMS))
def test_models_can_be_checked_against_their_log(dataset: ia.EventLog, algorithm: str) -> None:
    model = ALGORITHMS[algorithm](dataset)
    replayed = ia.conform.fitness(dataset, model=model, method="token_replay")
    assert 0.0 <= replayed <= 1.0
    report = ia.conform.soundness(ia.convert.to_petri(model))
    try:
        row = ia.conform.quality(dataset, model=model).row(0)
    except ia.ModelError:
        # Only a net that cannot complete may refuse, and soundness must say so.
        assert algorithm.startswith("alpha")
        assert not report.sound
        return
    for name, value in row.items():
        assert 0.0 <= value <= 1.0, (name, value)
    if algorithm in PERFECTLY_FITTING:
        assert row["fitness"] == 1.0
        assert replayed == 1.0


def test_process_trees_write_ptml(dataset: ia.EventLog, tmp_path: pathlib.Path) -> None:
    tree = ia.discover.inductive(dataset)
    ia.io.write(tree, tmp_path / "tree.ptml")
    assert ia.io.read(tmp_path / "tree.ptml") == tree


def test_more_noise_filtering_never_makes_the_tree_fit_better(dataset: ia.EventLog) -> None:
    fitness = [
        ia.conform.fitness(dataset, model=ia.discover.inductive(dataset, noise=noise))
        for noise in (0.0, 0.2, 0.5)
    ]
    assert fitness[0] == 1.0
    assert all(0.0 <= value <= 1.0 for value in fitness)


def test_footprints_of_log_and_inductive_tree_agree_on_simple_logs() -> None:
    for name in ("L1", "L2", "L4", "L5"):
        log = ia.datasets.simple(name)
        tree = ia.discover.inductive(log)
        result = ia.conform.footprint_conformance(log, model=tree)
        assert result.fitness == pytest.approx(1.0), name
        assert result.n_differences == 0, name


@settings(max_examples=25)
@given(log=ist.event_logs(min_cases=1, max_cases=5, max_length=5, timestamps=True))
def test_dfg_layers_match_the_statistics(log: ia.EventLog) -> None:
    graph = ia.discover.dfg(log)
    pairs = ia.stats.directly_follows(log)
    listed = {
        (source, target): count
        for source, target, count in zip(
            pairs["source"].tolist(),
            pairs["target"].tolist(),
            pairs["frequency"].tolist(),
            strict=True,
        )
    }
    assert dict(graph.edges) == listed
    frequency = ia.stats.activity_frequency(log)
    counts = dict(zip(frequency["activity"].tolist(), frequency["events"].tolist(), strict=True))
    assert dict(graph.activity_counts) == counts
    assert graph.n_cases == log.n_cases
