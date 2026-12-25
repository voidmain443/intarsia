"""reduce_tree: the normal form keeps the language and is canonical."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

import intarsia as ia
from intarsia.convert import reduce_tree
from intarsia.models import Operator, ProcessTree, loop, par, seq, tau, xor
from intarsia.testing import strategies as ist

trees = ist.process_trees(max_leaves=5)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("->('a', ->('b', 'c'))", "->('a', 'b', 'c')"),
        ("X('a', X('b', X('c', 'd')))", "X('a', 'b', 'c', 'd')"),
        ("+('a', +('b', 'c'))", "+('a', 'b', 'c')"),
        ("->('a', tau, 'b')", "->('a', 'b')"),
        ("+(tau, 'a')", "'a'"),
        ("->(tau, tau)", "tau"),
        ("X('a', 'a')", "'a'"),
        ("X(tau, tau)", "tau"),
        ("X(tau, 'a')", "X(tau, 'a')"),
        ("X(tau, 'a', *(tau, 'b'))", "X('a', *(tau, 'b'))"),  # the loop can already be skipped
        ("X(tau, X(tau, 'a'))", "X(tau, 'a')"),
        ("->(X('a'))", "'a'"),
        ("*(*('a', 'b'), 'c')", "*('a', 'b', 'c')"),
        ("*('a', X('b', 'c'))", "*('a', 'b', 'c')"),
        ("*('a', 'b', 'b')", "*('a', 'b')"),
        ("*(tau, tau)", "tau"),
        ("*(tau, 'a')", "*(tau, 'a')"),
        ("*(tau, 'a', tau)", "*(tau, 'a')"),
        ("*(*(tau, 'a', 'b'), tau)", "*(tau, 'a', 'b')"),
        ("*('a', tau, *(tau, 'b'))", "*('a', *(tau, 'b'))"),
        ("->('a', X(->('b', ->('c', tau)), tau))", "->('a', X(->('b', 'c'), tau))"),
        ("'a'", "'a'"),
        ("tau", "tau"),
    ],
)
def test_rules(before: str, after: str) -> None:
    assert str(reduce_tree(ProcessTree.parse(before))) == after


def test_sort_orders_commutative_children_only() -> None:
    tree = seq("z", xor("c", "a", tau()), par("y", seq("x", "b")), loop("m", "q", "p"))
    assert str(reduce_tree(tree)) == str(tree)
    assert (
        str(reduce_tree(tree, sort=True))
        == "->('z', X(tau, 'a', 'c'), +(->('x', 'b'), 'y'), *('m', 'p', 'q'))"
    )


def test_sort_with_duplicate_labels_is_deterministic() -> None:
    one = reduce_tree(xor(seq("a", "b"), seq("a", "c")), sort=True)
    two = reduce_tree(xor(seq("a", "c"), seq("a", "b")), sort=True)
    assert one == two


def test_is_a_piece_and_rejects_other_objects() -> None:
    assert (seq("a", seq("b")) | reduce_tree()) == seq("a", "b")
    assert reduce_tree(sort=True).params == {"sort": True}
    with pytest.raises(ia.PieceError, match="ProcessTree"):
        reduce_tree("->('a')")  # type: ignore[call-overload]


def test_deep_tree_needs_no_recursion() -> None:
    tree = ProcessTree.leaf("x")
    for i in range(5000):
        tree = ProcessTree(Operator.SEQUENCE, None, (ProcessTree.leaf(f"a{i}"), xor(tree, tau())))
    reduced = reduce_tree(tree, sort=True)
    assert sum(1 for _ in reduced.walk()) == sum(1 for _ in tree.walk())
    flat = ProcessTree.leaf("x")
    for i in range(5000):
        flat = ProcessTree(Operator.SEQUENCE, None, (flat, ProcessTree.leaf(f"a{i}")))
    assert len(reduce_tree(flat).children) == 5001


@given(trees)
def test_language_is_preserved(oracle, tree: ProcessTree) -> None:
    for sort in (False, True):
        reduced = reduce_tree(tree, sort=sort)
        assert oracle.bounded_language(reduced, 6) == oracle.bounded_language(tree, 6)
        assert reduced.size <= tree.size


@given(trees)
def test_reduction_is_idempotent_and_in_normal_form(tree: ProcessTree) -> None:
    for sort in (False, True):
        reduced = reduce_tree(tree, sort=sort)
        assert reduce_tree(reduced, sort=sort) == reduced
        for node in reduced.walk():
            if node.operator in (Operator.SEQUENCE, Operator.PARALLEL):
                assert len(node.children) >= 2
                assert all(not c.is_tau and c.operator is not node.operator for c in node.children)
            elif node.operator is Operator.XOR:
                assert len(node.children) >= 2
                assert len(set(node.children)) == len(node.children)
                assert all(c.operator is not Operator.XOR for c in node.children)
            elif node.operator is Operator.LOOP:
                assert node.children[0].operator is not Operator.LOOP
                assert all(c.operator is not Operator.XOR for c in node.children[1:])


@given(trees, st.randoms(use_true_random=False))
def test_sorted_form_ignores_the_order_of_commutative_children(tree, rnd) -> None:
    def shuffled(node: ProcessTree) -> ProcessTree:
        if node.operator is None:
            return node
        children = [shuffled(c) for c in node.children]
        if node.operator in (Operator.XOR, Operator.PARALLEL):
            rnd.shuffle(children)
        elif node.operator is Operator.LOOP:
            redo = children[1:]
            rnd.shuffle(redo)
            children = [children[0], *redo]
        return ProcessTree(node.operator, None, tuple(children))

    assert reduce_tree(shuffled(tree), sort=True) == reduce_tree(tree, sort=True)
