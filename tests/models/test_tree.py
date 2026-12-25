"""ProcessTree: construction, text form, traversal and language."""

from __future__ import annotations

import itertools
import json
import pickle

import pytest
from hypothesis import given
from hypothesis import strategies as st

import intarsia as ia
from intarsia.models import Operator, ProcessTree, loop, par, seq, tau, xor
from intarsia.testing import strategies as ist

trees = ist.process_trees()


def test_helpers_build_the_expected_nodes() -> None:
    tree = seq("a", xor("b", tau()), par("c", "d"), loop("e", "f"))
    assert tree.operator is Operator.SEQUENCE
    assert [c.operator for c in tree.children] == [
        None,
        Operator.XOR,
        Operator.PARALLEL,
        Operator.LOOP,
    ]
    assert tree.children[0] == ProcessTree.leaf("a") == ProcessTree(label="a")
    assert tree.children[0].is_leaf
    assert not tree.children[0].is_tau
    assert tau() == ProcessTree.tau() == ProcessTree()
    assert tau().is_tau
    assert tau().is_leaf
    assert not tree.is_leaf
    assert loop("a") == loop("a", tau())  # a bare loop repeats silently
    assert seq("a") == ProcessTree(Operator.SEQUENCE, None, (ProcessTree(label="a"),))
    assert ProcessTree(Operator.XOR, None, [ProcessTree(label="a")]).children == (
        ProcessTree(label="a"),
    )  # type: ignore[arg-type]
    assert (ia.seq, ia.xor, ia.par, ia.loop, ia.tau) == (seq, xor, par, loop, tau)


def test_trees_are_immutable_values() -> None:
    a, b = seq("a", xor("b", "c")), seq("a", xor("b", "c"))
    assert a == b
    assert hash(a) == hash(b)
    assert len({a, b}) == 1
    assert a != seq("a", xor("c", "b"))  # child order matters
    assert a != par("a", xor("b", "c"))
    assert seq("a") != ProcessTree.leaf("a")
    with pytest.raises(AttributeError):
        a.label = "x"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        a.children = ()  # type: ignore[misc]
    assert pickle.loads(pickle.dumps(a)) == a


def test_validation() -> None:
    with pytest.raises(ia.ModelError, match="at least one child"):
        seq()
    with pytest.raises(ia.ModelError, match="a loop needs a body and at least one redo"):
        ProcessTree(Operator.LOOP, None, (ProcessTree(label="a"),))
    with pytest.raises(ia.ModelError, match="a leaf cannot have children"):
        ProcessTree(None, "a", (tau(),))
    with pytest.raises(ia.ModelError, match="cannot have a label"):
        ProcessTree(Operator.XOR, "a", (tau(),))
    with pytest.raises(ia.ModelError, match="must be str"):
        ProcessTree(label=3)  # type: ignore[arg-type]
    with pytest.raises(ia.ModelError, match="must be an Operator"):
        ProcessTree("->", None, (tau(),))  # type: ignore[arg-type]
    with pytest.raises(ia.ModelError, match="expected a ProcessTree or an activity label"):
        seq("a", 3)  # type: ignore[arg-type]
    with pytest.raises(ia.ModelError, match="children must be ProcessTree"):
        ProcessTree(Operator.XOR, None, ("a",))  # type: ignore[arg-type]


def test_traversal_and_measures() -> None:
    tree = seq("a", xor("b", tau()), loop(par("c", "a"), "d"))
    assert [str(n) if n.is_leaf else n.operator.value for n in tree.walk()] == [  # type: ignore[union-attr]
        "->", "'a'", "X", "'b'", "tau", "*", "+", "'c'", "'a'", "'d'",
    ]  # fmt: skip
    assert [str(n) for n in tree.leaves()] == ["'a'", "'b'", "tau", "'c'", "'a'", "'d'"]
    assert (tree.size, tree.depth, tree.activities) == (10, 3, ("a", "b", "c", "d"))
    assert (tau().size, tau().depth, tau().activities) == (1, 0, ())
    assert (ProcessTree.leaf("a").size, ProcessTree.leaf("a").depth) == (1, 0)
    assert seq("a").depth == 1
    renamed = tree.map_labels({"a": "A"})
    assert renamed.activities == ("A", "b", "c", "d")
    assert renamed.size == tree.size
    assert tree.map_labels(str.upper).activities == ("A", "B", "C", "D")
    assert tree.activities == ("a", "b", "c", "d")


@pytest.mark.parametrize(
    ("tree", "text"),
    [
        (tau(), "tau"),
        (ProcessTree.leaf("a"), "'a'"),
        (seq("a", xor("b", "c")), "->('a', X('b', 'c'))"),
        (par("a", loop("b", tau())), "+('a', *('b', tau))"),
        (seq("check ticket", "결제 완료"), "->('check ticket', '결제 완료')"),
        (xor("it's", "back\\slash", 'say "hi"'), "X('it\\'s', 'back\\\\slash', 'say \"hi\"')"),
        (seq("tau", "X", "->", "a,b", "(", ""), "->('tau', 'X', '->', 'a,b', '(', '')"),
    ],
)
def test_text_form(tree: ProcessTree, text: str) -> None:
    assert str(tree) == text
    assert repr(tree) == f"ProcessTree({text})"
    assert ProcessTree.parse(text) == tree


@pytest.mark.parametrize(
    "text",
    [
        "->('a',X('b','c'))",
        "  ->  ( 'a' ,\n X( 'b' , 'c' ) )  ",
        '->("a", X("b", "c"))',
        "→('a', ×('b', 'c'))",
        "seq('a', xor('b', 'c'))",
        "SEQ('a', XOR('b', 'c'))",
        "->('a', x('b', 'c'))",
    ],
)
def test_parser_accepts_variations(text: str) -> None:
    assert ProcessTree.parse(text) == seq("a", xor("b", "c"))


def test_parser_aliases() -> None:
    assert (
        ProcessTree.parse("and('a', par('b', ∧('c', +('d', 'e'))))").operator is Operator.PARALLEL
    )
    assert ProcessTree.parse("loop('a', τ)") == ProcessTree.parse("↺('a', tau)") == loop("a")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "unexpected end"),
        ("a", "unknown operator or unquoted label 'a'"),
        ("->(a, b)", "unquoted label 'a'"),
        ("->('a'", "expected ',' or '\\)'"),
        ("->('a',)", "unknown operator"),
        ("->'a'", "expected '\\(' after operator"),
        ("->()", "unknown operator"),
        ("'a' 'b'", "unexpected text after the tree"),
        ("->('a') extra", "unexpected text"),
        ("'unterminated", "unterminated quoted label"),
        ("?('a')", "unknown operator"),
        ("*('a')", "a loop needs a body"),
        ("->('a' 'b')", "expected ',' or"),
    ],
)
def test_parser_errors(text: str, message: str) -> None:
    with pytest.raises(ia.ParseError, match=message):
        ProcessTree.parse(text)


def test_parse_error_points_at_the_position() -> None:
    with pytest.raises(ia.ParseError, match=r"position 8.*⟪here⟫b"):
        ProcessTree.parse("->('a', b)")
    with pytest.raises(TypeError):
        ProcessTree.parse(3)  # type: ignore[arg-type]


@given(trees)
def test_text_roundtrip(tree: ProcessTree) -> None:
    assert ProcessTree.parse(str(tree)) == tree
    assert ProcessTree.from_dict(json.loads(json.dumps(tree.to_dict()))) == tree
    assert hash(ProcessTree.parse(str(tree))) == hash(tree)
    assert tree.size == sum(1 for _ in tree.walk())
    assert tree.activities == tuple(sorted({leaf.label for leaf in tree.leaves() if leaf.label}))


@given(st.text(max_size=8), st.text(max_size=8))
def test_any_label_survives_the_text_form(first: str, second: str) -> None:
    tree = seq(first, xor(second, tau()))
    assert ProcessTree.parse(str(tree)) == tree


def test_to_dict() -> None:
    assert seq("a", xor("b", tau())).to_dict() == {
        "operator": "->",
        "children": [
            {"activity": "a"},
            {"operator": "X", "children": [{"activity": "b"}, {"tau": True}]},
        ],
    }
    with pytest.raises(ia.ModelError, match="unknown process tree operator"):
        ProcessTree.from_dict({"operator": "?", "children": []})
    with pytest.raises(ia.ModelError, match="not a process tree node"):
        ProcessTree.from_dict({"what": 1})


# ---------------------------------------------------------------------- language


@pytest.mark.parametrize(
    ("tree", "language"),
    [
        (tau(), {()}),
        (ProcessTree.leaf("a"), {("a",)}),
        (seq("a", "b", "c"), {("a", "b", "c")}),
        (xor("a", "b", tau()), {("a",), ("b",), ()}),
        (par("a", "b"), {("a", "b"), ("b", "a")}),
        (seq("a", xor("b", "c")), {("a", "b"), ("a", "c")}),
        (seq("a", tau(), "b"), {("a", "b")}),
        (par("a", seq("b", "c")), {("a", "b", "c"), ("b", "a", "c"), ("b", "c", "a")}),
        (par("a", tau()), {("a",)}),
        (par("a", "a"), {("a", "a")}),
        (xor("a", "a"), {("a",)}),
        (par(xor("a", "b"), "c"), {("a", "c"), ("c", "a"), ("b", "c"), ("c", "b")}),
        (seq(par("a", "b"), "c"), {("a", "b", "c"), ("b", "a", "c")}),
    ],
)
def test_language_of_small_trees(tree: ProcessTree, language: set[tuple[str, ...]]) -> None:
    assert tree.language() == language
    assert isinstance(tree.language(), frozenset)


def test_language_of_loops() -> None:
    assert loop("a", "b").language(max_loops=0) == {("a",)}
    assert loop("a", "b").language() == {("a",), ("a", "b", "a")}
    assert loop("a", "b").language(max_loops=2) == {
        ("a",),
        ("a", "b", "a"),
        ("a", "b", "a", "b", "a"),
    }
    assert loop("a").language(max_loops=3) == {("a",) * k for k in range(1, 5)}
    assert loop("a", "b", "c").language() == {
        ("a",),
        ("a", "b", "a"),
        ("a", "c", "a"),
    }  # redo parts are a choice
    assert len(loop("a", "b", "c").language(max_loops=2)) == 1 + 2 + 4
    assert loop(tau(), "a").language(max_loops=2) == {(), ("a",), ("a", "a")}
    assert loop(xor("a", "b"), tau()).language() == {
        ("a",),
        ("b",),
        ("a", "a"),
        ("a", "b"),
        ("b", "a"),
        ("b", "b"),
    }
    nested = loop(seq("a", loop("b", "c")), "d").language()
    assert ("a", "b", "c", "b", "d", "a", "b") in nested
    assert ("a", "b") in nested
    assert all(t[0] == "a" for t in nested)
    with pytest.raises(ValueError, match="max_loops"):
        loop("a").language(max_loops=-1)


def test_parallel_language_is_all_interleavings() -> None:
    assert par("a", "b", "c").language() == set(itertools.permutations("abc"))
    assert len(par(*"abcde").language()) == 120
    block = par(seq("a", "b"), seq("c", "d")).language()
    assert len(block) == 6
    assert all(t.index("a") < t.index("b") and t.index("c") < t.index("d") for t in block)


def test_language_of_the_textbook_models() -> None:
    l1 = seq("a", xor(par("b", "c"), "e"), "d")
    assert l1.language() == set(ia.datasets.simple("L1").to_variants())
    l2 = seq("a", loop(par("b", "c"), seq("e", "f")), "d")
    assert set(ia.datasets.simple("L2").to_variants()) <= l2.language(max_loops=2)
    assert seq(xor("a", "b"), "c", xor("d", "e")).language() == set(
        ia.datasets.simple("L4").to_variants()
    )


def test_language_limit() -> None:
    wide = par(*"abcdefgh")
    with pytest.raises(ia.ModelError, match=r"more than 1,000 traces.*max_loops=1"):
        wide.language(limit=1000)
    assert len(wide.language(limit=None)) == 40320
    assert len(wide.language()) == 40320
    with pytest.raises(ia.ModelError, match="more than 10 traces"):
        seq(*[xor("a", "b")] * 6).language(limit=10)
    with pytest.raises(ia.ModelError):
        loop(xor("a", "b"), "c").language(max_loops=20, limit=1000)


@given(ist.process_trees(max_leaves=5))
def test_language_properties(tree: ProcessTree) -> None:
    language = tree.language(max_loops=1)
    assert language  # every tree can produce at least one trace
    assert all(set(trace) <= set(tree.activities) for trace in language)
    assert tree.language(max_loops=0) <= language <= tree.language(max_loops=2)
    assert (
        seq(tree, tau()).language()
        == language
        == seq(tau(), tree).language()
        == xor(tree).language()
    )
    assert xor(tree, tree).language() == language
    renamed = tree.map_labels(str.upper)
    assert renamed.language() == {tuple(a.upper() for a in t) for t in language}


@given(
    ist.process_trees(max_leaves=3, allow_loops=False),
    ist.process_trees(max_leaves=3, allow_loops=False),
)
def test_operator_laws(a: ProcessTree, b: ProcessTree) -> None:
    la, lb = a.language(), b.language()
    assert xor(a, b).language() == la | lb
    assert seq(a, b).language() == {x + y for x in la for y in lb}
    assert par(a, b).language() == par(b, a).language()  # parallel is commutative
    assert seq(a, b).language() <= par(a, b).language()  # sequence is one interleaving
    lengths = {len(x) + len(y) for x in la for y in lb}
    assert {len(t) for t in par(a, b).language()} == lengths
    assert not any(tree.operator is Operator.LOOP for tree in a.walk())


def test_no_loops_strategy_option_and_tau_option() -> None:
    @given(ist.process_trees(allow_tau=False, allow_loops=False, activities=["x", "y"]))
    def check(tree: ProcessTree) -> None:
        assert not any(node.is_tau for node in tree.walk())
        assert set(tree.activities) <= {"x", "y"}
        assert sum(1 for _ in tree.leaves()) <= 6

    check()


def test_plot_is_declared_but_not_available_yet() -> None:
    import importlib.util

    if importlib.util.find_spec("intarsia.plot") is not None:
        pytest.skip("intarsia.plot exists")
    with pytest.raises(
        ia.FeatureNotAvailableError,
        match=r"ProcessTree.plot\(\) needs intarsia.plot.process_tree\(\)",
    ):
        seq("a", "b").plot()
    assert seq("a", "b")._repr_svg_() is None


# ---------------------------------------------------------------------- deep trees

DEEP = 5_000  # five times Python's default recursion limit


def nested(levels: int, leaf: str = "a") -> ProcessTree:
    tree = ProcessTree.leaf(leaf)
    for level in range(levels):
        tree = seq("x", tree) if level % 2 else xor(tree, "y")
    return tree


def test_deep_trees_construct_compare_and_hash() -> None:
    a, b = nested(DEEP), nested(DEEP)
    assert a is not b
    assert a == b
    assert hash(a) == hash(b)
    assert len({a, b}) == 1
    assert a != nested(DEEP, leaf="b")  # the difference sits at the very bottom
    assert a != nested(DEEP - 1)
    assert (a == "tree") is False
    assert a != seq("x", a)
    assert {a: 1}[b] == 1


def test_deep_trees_text_form_roundtrips() -> None:
    tree = nested(DEEP)
    text = str(tree)
    assert text.startswith("->('x', X(->('x', X(")
    assert text.endswith(", 'y'))")
    assert text.count("(") == text.count(")") == DEEP
    assert repr(tree) == f"ProcessTree({text})"
    assert ProcessTree.parse(text) == tree
    assert ProcessTree.parse(text.replace("->", " seq ").replace("X", "xor")) == tree
    with pytest.raises(ia.ParseError, match=r"expected ',' or '\)'"):
        ProcessTree.parse(text[:-1])
    with pytest.raises(ia.ParseError, match="unexpected text after the tree"):
        ProcessTree.parse(text + ")")


def test_deep_trees_traversal_and_measures() -> None:
    tree = nested(DEEP)
    assert tree.depth == DEEP
    assert tree.size == 2 * DEEP + 1
    assert sum(1 for _ in tree.walk()) == tree.size
    assert sum(1 for _ in tree.leaves()) == DEEP + 1
    assert tree.activities == ("a", "x", "y")
    upper = tree.map_labels(str.upper)
    assert upper.activities == ("A", "X", "Y")
    assert upper.depth == DEEP
    assert tree.map_labels({}) == tree
    assert tree.map_labels({"a": "b"}) == nested(DEEP, leaf="b")


def test_deep_trees_serialize() -> None:
    import copy

    tree = nested(DEEP)
    data = tree.to_dict()
    assert data["operator"] == "->"
    assert ProcessTree.from_dict(data) == tree
    clone = pickle.loads(pickle.dumps(tree))
    assert clone == tree
    assert hash(clone) == hash(tree)
    assert clone is not tree
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        assert pickle.loads(pickle.dumps(seq("a", loop("b", tau())), protocol)) == seq(
            "a", loop("b")
        )
    assert copy.deepcopy(tree) is tree  # immutable: nothing to copy
    assert copy.copy(tree) is tree


def test_pickles_written_before_the_flat_format_still_load() -> None:
    leaf = object.__new__(ProcessTree)
    leaf.__setstate__([None, "a", ()])
    node = object.__new__(ProcessTree)
    node.__setstate__([Operator.XOR, None, (leaf, tau())])
    assert leaf == ProcessTree.leaf("a")
    assert node == xor("a", tau())
    assert hash(node) == hash(xor("a", tau()))


def test_deep_trees_have_a_language() -> None:
    chain = ProcessTree.leaf("a")
    for _ in range(DEEP):
        chain = seq("a", chain)
    assert chain.language() == {("a",) * (DEEP + 1)}
    choice = ProcessTree.leaf("a")
    for _ in range(DEEP):
        choice = xor(choice, tau())
    assert choice.language() == {("a",), ()}
    loops = ProcessTree.leaf("a")
    for _ in range(DEEP):
        loops = loop(loops, tau())
    assert loops.language(max_loops=0) == {("a",)}
    with pytest.raises(ia.ModelError, match="more than 1,000 traces"):
        loops.language(max_loops=1, limit=1000)
    # nested() puts each choice under one more "x" than the choice above it. A smaller
    # tree here: the language itself is cubic in the depth, whatever the implementation.
    half = 600
    assert nested(2 * half).language() == {("x",) * half + ("a",)} | {
        ("x",) * k + ("y",) for k in range(1, half + 1)
    }


def test_long_parallel_branches_interleave_without_recursion() -> None:
    long = seq(*["a"] * 1500)  # 1,500 events: recursion would need one frame per event
    with pytest.raises(ia.ModelError, match=r"too large to enumerate its language.*limit=None"):
        par(long, "b").language()
    medium = seq(*["a"] * 150)
    language = par(medium, "b").language()
    assert len(language) == 151
    assert all(len(t) == 151 and t.count("b") == 1 for t in language)
    assert par(medium, "b").language(limit=None) == language
    with pytest.raises(ia.ModelError, match="more than 100 traces"):
        par(medium, "b").language(limit=100)


def test_equality_and_hash_are_structural_for_all_shapes() -> None:
    samples = [
        tau(), ProcessTree.leaf("a"), ProcessTree.leaf("b"), ProcessTree.leaf(""), seq("a"), xor("a"),
        seq("a", "b"), seq("b", "a"), xor("a", "b"), par("a", "b"), loop("a", "b"), loop("a"),
        seq("a", xor("b", "c")), seq(xor("a", "b"), "c"), seq("a", seq("b", "c")), seq(seq("a", "b"), "c"),
    ]  # fmt: skip
    for i, a in enumerate(samples):
        for j, b in enumerate(samples):
            assert (a == b) == (i == j), (a, b)
            assert (a != b) == (i != j)
        assert a == ProcessTree.parse(str(a))
        assert hash(a) == hash(ProcessTree.parse(str(a))) == hash(pickle.loads(pickle.dumps(a)))
    assert len(set(samples)) == len(samples)


@given(trees, trees)
def test_equality_matches_the_text_form(a: ProcessTree, b: ProcessTree) -> None:
    assert (a == b) == (str(a) == str(b))
    if a == b:
        assert hash(a) == hash(b)
    assert pickle.loads(pickle.dumps(a)) == a
    assert a.depth == max(
        (str(a)[:i].count("(") - str(a)[:i].count(")") for i in _leaf_starts(a)), default=0
    )


def _leaf_starts(tree: ProcessTree) -> list[int]:
    """Positions in ``str(tree)`` where a leaf starts (labels of the strategy are plain)."""
    text = str(tree)
    return [i for i, ch in enumerate(text) if ch == "'" and text[:i].count("'") % 2 == 0] + [
        i for i in range(len(text)) if text.startswith("tau", i)
    ]


# ---------------------------------------------------------------------- the budget error


def test_language_limit_is_a_search_budget_error() -> None:
    from intarsia.models import LanguageBudgetError

    wide = par(*"abcdefgh")
    with pytest.raises(ia.SearchBudgetError, match="more than 1,000 traces") as caught:
        wide.language(limit=1000)
    assert type(caught.value) is LanguageBudgetError
    assert isinstance(caught.value, ia.ModelError)  # what it was before: old handlers work
    assert isinstance(caught.value, ia.IntarsiaError)
    assert isinstance(caught.value, RuntimeError)
    assert isinstance(caught.value, ValueError)
    with pytest.raises(ia.SearchBudgetError, match="too large to enumerate"):
        par(seq(*["a"] * 1500), "b").language()
    assert issubclass(ia.SearchBudgetError, ia.IntarsiaError)
    assert issubclass(ia.SearchBudgetError, RuntimeError)
    assert not issubclass(ia.SearchBudgetError, ValueError)
    assert "budget" in (ia.SearchBudgetError.__doc__ or "")
    assert pickle.loads(pickle.dumps(LanguageBudgetError("x"))).args == ("x",)
