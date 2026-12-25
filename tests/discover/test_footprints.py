"""footprints: the relation matrix of logs and models."""

from __future__ import annotations

import pickle

import pytest
from hypothesis import given

import intarsia as ia
from intarsia.discover import CAUSES, CHOICE, FOLLOWS, PARALLEL, Footprints, footprints
from intarsia.models import DFG, ProcessTree, loop, par, seq, xor
from intarsia.testing import strategies as ist

L1_MATRIX = """\
   a  b  c  d  e
a  #  →  →  #  →
b  ←  #  ∥  →  #
c  ←  ∥  #  →  #
d  #  ←  ←  #  ←
e  ←  #  #  →  #
start: a · end: d"""


def test_footprints_of_l1() -> None:
    fp = footprints(ia.datasets.simple("L1"))
    assert repr(fp) == L1_MATRIX
    assert fp.activities == ("a", "b", "c", "d", "e")
    assert (fp.start_activities, fp.end_activities) == (("a",), ("d",))
    assert fp.causality == {("a", "b"), ("a", "c"), ("a", "e"), ("b", "d"), ("c", "d"), ("e", "d")}
    assert fp.parallel == {("b", "c"), ("c", "b")}
    assert ("b", "e") in fp.choice
    assert ("a", "a") in fp.choice
    assert ("a", "d") in fp.choice
    assert len(fp.causality) * 2 + len(fp.parallel) + len(fp.choice) == 25
    assert fp.directly_follows == set(DFG.from_log(ia.datasets.simple("L1")).edges)
    assert [fp.relation("a", x) for x in "abcde"] == [CHOICE, CAUSES, CAUSES, CHOICE, CAUSES]
    assert [fp.relation("d", x) for x in "abcde"] == [CHOICE, FOLLOWS, FOLLOWS, CHOICE, FOLLOWS]
    assert fp.relation("b", "c") == fp.relation("c", "b") == PARALLEL
    with pytest.raises(KeyError, match="no activity 'z'"):
        fp.relation("a", "z")


def test_matrix_and_table_views() -> None:
    fp = footprints(ia.datasets.simple("L1"))
    matrix = fp.matrix()
    assert matrix.shape == (5, 5)
    assert "".join(matrix[1].tolist()) == "←#∥→#"
    assert not matrix.flags.writeable
    table = fp.to_table()
    assert isinstance(table, ia.Table)
    assert table.columns == ("activity", "a", "b", "c", "d", "e")
    assert table.row(1) == {"activity": "b", "a": "←", "b": "#", "c": "∥", "d": "→", "e": "#"}
    clash = footprints(ia.EventLog.from_traces([["activity", "x"]]))
    assert clash.to_table().columns == ("_activity", "activity", "x")


def test_self_loops_are_parallel_to_themselves() -> None:
    fp = footprints(ia.EventLog.from_text("aab"))
    assert (fp.relation("a", "a"), fp.relation("b", "b")) == (PARALLEL, CHOICE)
    assert ("a", "a") in fp.parallel


def test_footprints_of_models() -> None:
    log = footprints(ia.datasets.simple("L1"))
    tree = seq("a", xor(par("b", "c"), "e"), "d")
    assert footprints(tree) == log
    assert footprints(ia.convert.to_petri(tree)) == log
    assert footprints(DFG.from_log(ia.datasets.simple("L1"))) == log
    assert footprints(ia.discover.alpha(ia.datasets.simple("L1"))) == log
    # a heuristics net keeps causal dependencies only: b and c no longer follow each other
    dependencies = footprints(ia.discover.heuristics(ia.datasets.simple("L1")))
    assert dependencies.causality == log.causality
    assert dependencies.relation("b", "c") == CHOICE
    assert footprints(seq("a", "b", "c", "d")) != log
    assert (tree | footprints()) == log
    with pytest.raises(ia.PieceError, match="footprints"):
        footprints("abc")  # type: ignore[call-overload]


def test_text_is_aligned_for_wide_labels() -> None:
    fp = footprints(ia.EventLog.from_traces([["주문 접수", "결제", "배송"], ["주문 접수", "배송"]]))
    lines = repr(fp).splitlines()
    assert lines == [
        "           결제  배송  주문 접수",
        "결제       #     →     ←",
        "배송       ←     #     ←",
        "주문 접수  →     →     #",
        "start: 주문 접수 · end: 배송",
    ]


def test_value_semantics() -> None:
    fp = footprints(ia.datasets.simple("L2"))
    assert pickle.loads(pickle.dumps(fp)) == fp
    assert Footprints.from_dict(fp.to_dict()) == fp
    assert fp != footprints(ia.datasets.simple("L1"))
    assert fp != "not footprints"
    same_pairs_other_ends = Footprints(
        fp.activities, fp.directly_follows, start_activities=["b"], end_activities=["d"]
    )
    assert same_pairs_other_ends != fp
    built = Footprints(["z"], [("a", "b")], start_activities=["a"], end_activities=["b"])
    assert built.activities == ("a", "b", "z")
    assert built.relation("z", "a") == CHOICE
    with pytest.raises(ia.ModelError, match="pair"):
        Footprints(["a"], ["ab"])  # type: ignore[list-item]


def test_empty_log_and_single_activity() -> None:
    empty = footprints(ia.EventLog.from_traces([]))
    assert (empty.activities, repr(empty)) == ((), "Footprints(0 activities)")
    assert empty.to_table().n_rows == 0
    one = footprints(ia.EventLog.from_text("a"))
    assert repr(one) == "   a\na  #\nstart: a · end: a"


@given(ist.event_logs())
def test_relations_partition_all_pairs(log: ia.EventLog) -> None:
    fp = footprints(log)
    pairs = {(t[i], t[i + 1]) for t in log.to_traces() for i in range(len(t) - 1)}
    assert fp.directly_follows == pairs
    for a in fp.activities:
        for b in fp.activities:
            relation = fp.relation(a, b)
            assert (
                relation
                == {
                    (True, False): CAUSES,
                    (False, True): FOLLOWS,
                    (True, True): PARALLEL,
                    (False, False): CHOICE,
                }[(a, b) in pairs, (b, a) in pairs]
            )
            mirror = {CAUSES: FOLLOWS, FOLLOWS: CAUSES, PARALLEL: PARALLEL, CHOICE: CHOICE}
            assert fp.relation(b, a) == mirror[relation]
    assert set(fp.start_activities) == {t[0] for t in log.to_traces()}
    assert set(fp.end_activities) == {t[-1] for t in log.to_traces()}


@given(ist.process_trees(max_leaves=5, allow_tau=False))
def test_a_complete_log_has_the_footprints_of_its_tree(tree: ProcessTree) -> None:
    try:
        language = tree.language(max_loops=2, limit=20_000)
    except ia.ModelError:
        return
    assert footprints(ia.EventLog.from_traces(sorted(language))) == footprints(tree)


def test_footprints_tell_models_apart() -> None:
    choice, both = footprints(xor("a", "b")), footprints(par("a", "b"))
    assert (choice.relation("a", "b"), both.relation("a", "b")) == (CHOICE, PARALLEL)
    assert footprints(loop("a", "b")).relation("a", "b") == PARALLEL
