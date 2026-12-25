"""The inductive miner: textbook results, every construct, and its formal guarantees."""

from __future__ import annotations

import sys
import time

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

import intarsia as ia
from intarsia.convert import reduce_tree, to_dfg
from intarsia.discover import inductive
from intarsia.models import DFG, Operator, ProcessTree, loop, par, seq, xor
from intarsia.testing import strategies as ist

VARIANTS = ("im", "imf", "imd")


def mine(text: str, **options: object) -> str:
    return str(inductive(ia.EventLog.from_text(text), **options))  # type: ignore[call-overload]


def canonical(tree: ProcessTree) -> ProcessTree:
    return reduce_tree(tree, sort=True)


def n_nodes(tree: ProcessTree) -> int:
    return sum(1 for _ in tree.walk())


# ---------------------------------------------------------------------- textbook results


@pytest.mark.parametrize("variant", VARIANTS)
def test_l1(variant: str) -> None:
    tree = inductive(ia.datasets.simple("L1"), variant=variant)  # type: ignore[call-overload]
    assert str(tree) == "->('a', X(+('b', 'c'), 'e'), 'd')"
    assert tree.language() == {("a", "b", "c", "d"), ("a", "c", "b", "d"), ("a", "e", "d")}


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("L2", "->('a', *(+('b', 'c'), ->('e', 'f')), 'd')"),
        ("L3", "->('a', *(->('b', +('c', 'd'), 'e'), 'f'), 'g')"),
        ("L4", "->(X('a', 'b'), 'c', X('d', 'e'))"),
        ("L5", "->('a', +(*('b', ->('c', 'd')), 'e'), 'f')"),
    ],
)
@pytest.mark.parametrize("variant", VARIANTS)
def test_l2_to_l5(oracle, name: str, expected: str, variant: str) -> None:
    log = ia.datasets.simple(name)
    tree = inductive(log, variant=variant)  # type: ignore[call-overload]
    assert canonical(tree) == canonical(ProcessTree.parse(expected))
    assert all(oracle.accepts(tree, trace) for trace in log.to_variants())
    assert tree.activities == log.activities


def test_l4_language_is_exactly_the_log() -> None:
    log = ia.datasets.simple("L4")
    assert inductive(log).language() == set(log.to_variants())


def test_request_handling(oracle) -> None:
    log = ia.datasets.request_handling()
    tree = inductive(log)
    assert tree.operator is Operator.SEQUENCE
    assert tree.children[0] == ProcessTree.leaf("register request")
    assert canonical(tree.children[-1]) == xor("pay compensation", "reject request")
    assert all(oracle.accepts(tree, trace) for trace in log.to_variants())
    assert sorted(leaf.label for leaf in tree.leaves() if leaf.label) == list(log.activities)
    by_graph = inductive(log, variant="imd")
    assert by_graph.children[0] == tree.children[0]
    assert by_graph.children[-1] == tree.children[-1]


# ---------------------------------------------------------------------- one construct each


@pytest.mark.parametrize(
    ("log", "expected"),
    [
        ("a", "'a'"),  # base case: single activity
        ("a*5", "'a'"),
        ("ab", "->('a', 'b')"),  # single trace
        ("abcde", "->('a', 'b', 'c', 'd', 'e')"),
        ("a, b, c", "X('a', 'b', 'c')"),  # exclusive choice
        ("ab, cd", "X(->('a', 'b'), ->('c', 'd'))"),
        ("ab, ba", "+('a', 'b')"),  # parallel
        ("abc, acb, bac, bca, cab, cba", "+('a', 'b', 'c')"),
        ("a, aba, ababa", "*('a', 'b')"),  # loop
        ("ab, abcab, abdab", "*(->('a', 'b'), 'c', 'd')"),  # two redo parts
        ("ab, abcdab", "*(->('a', 'b'), ->('c', 'd'))"),
        ("ab, a", "->('a', X(tau, 'b'))"),  # empty traces after a split
        ("ab, b", "->(X(tau, 'a'), 'b')"),
        ("a, ab, b", "->(X(tau, 'a'), X(tau, 'b'))"),
        ("abcd, ad", "->('a', X(tau, ->('b', 'c')), 'd')"),  # b and c are skipped together
        ("abcd, ad, abd, acd", "->('a', X(tau, 'b'), X(tau, 'c'), 'd')"),  # ... or apart
        ("abcd, acd, ad", "->('a', X(tau, ->(X(tau, 'b'), 'c')), 'd')"),  # nested option
        ("abc, bca, cab", "+('a', 'b', 'c')"),  # fall through: activity once per trace
        ("ba, bab", "+('a', *('b', tau))"),
        (
            "abc, bca, cab, ab, bc, ca",  # fall through: activity concurrent
            "+(X(tau, 'a'), X(tau, 'b'), X(tau, 'c'))",
        ),
        ("a, aa, aaa", "*('a', tau)"),  # fall through: strict tau loop
        ("ab, abab", "*(->('a', 'b'), tau)"),
        (
            "accbb, acbca",  # fall through: tau loop (restart at every start activity)
            "*(->('a', X(tau, *(->('c', X(tau, *('b', tau))), tau))), tau)",
        ),
        ("ap, aq, bq, br, cr, cp", "*(tau, 'a', 'b', 'c', 'p', 'q', 'r')"),  # flower model
    ],
)
def test_constructs(oracle, log: str, expected: str) -> None:
    assert mine(log) == expected
    tree = ProcessTree.parse(expected)
    assert all(oracle.accepts(tree, t) for t in ia.EventLog.from_text(log).to_variants())


@pytest.mark.parametrize(
    ("log", "expected"),
    [
        ("a", "'a'"),
        ("a, aa", "*('a', tau)"),
        ("a, b, c", "X('a', 'b', 'c')"),
        ("ab, ba", "+('a', 'b')"),
        ("a, aba, ababa", "*('a', 'b')"),
        ("ab, a", "->('a', X(tau, 'b'))"),
        ("abcd, ad", "->('a', X(tau, ->('b', 'c')), 'd')"),
        ("ab, abab", "*(->('a', 'b'), tau)"),  # restart loop
        ("ap, aq, bq, br, cr, cp", "*(tau, 'a', 'b', 'c', 'p', 'q', 'r')"),
    ],
)
def test_constructs_of_the_directly_follows_variant(log: str, expected: str) -> None:
    assert mine(log, variant="imd") == expected
    graph = DFG.from_log(ia.EventLog.from_text(log))
    assert str(inductive(graph)) == expected  # a DFG is mined directly


def test_im_and_imf_are_the_same_algorithm() -> None:
    for name in ("L1", "L2", "L3", "L4", "L5"):
        log = ia.datasets.simple(name)
        assert inductive(log, variant="im") == inductive(log, variant="imf")
        assert inductive(log, variant="im", noise=0.3) == inductive(log, variant="imf", noise=0.3)


# ---------------------------------------------------------------------- noise


def test_noise_removes_infrequent_behaviour() -> None:
    log = "abc*98, acb*2"
    assert mine(log) == "->('a', +('b', 'c'))"
    assert mine(log, noise=0.2) == "->('a', 'b', 'c')"
    assert mine(log, noise=0.2, variant="imd") == "->('a', 'b', 'c')"
    assert mine(log, noise=0.01) == "->('a', +('b', 'c'))"  # 2 of 98 is above 1 %


def test_noise_on_choice_loop_and_optional_parts() -> None:
    # one stray case mixes the two branches: unfiltered, the choice is lost
    mixed = "ab*50, cd*50, adb"
    assert mine(mixed) == "->(X('a', 'c'), X(tau, 'd'), X(tau, 'b'))"
    assert mine(mixed, noise=0.1) == "X(->('a', 'b'), ->('c', 'd'))"
    assert mine(mixed, noise=0.1, variant="imd") == "X(->('a', 'b'), ->('c', 'd'))"
    # one case in a hundred skips b: at noise 0.1 the skip is ignored
    assert mine("abc*99, ac") == "->('a', X(tau, 'b'), 'c')"
    assert mine("abc*99, ac", noise=0.1) == "->('a', 'b', 'c')"
    assert mine("abc*99, ac", noise=0.1, variant="imd") == "->('a', 'b', 'c')"
    # a rare repetition
    assert mine("a*99, aa") == "*('a', tau)"
    assert mine("a*99, aa", noise=0.1) == "'a'"
    assert mine("a*99, aa", noise=0.1, variant="imd") == "'a'"
    # a rare jump back to the start
    jump = "abc*60, abcbc*30, abcabc"
    assert mine(jump) == "*(->('a', *(->('b', 'c'), tau)), tau)"
    assert mine(jump, noise=0.1) == "->('a', *(->('b', 'c'), tau))"
    assert mine(jump, noise=0.1, variant="imd") == "->('a', *(->('b', 'c'), tau))"


def test_noise_may_drop_a_rare_activity_but_never_duplicates_one() -> None:
    log = ia.EventLog.from_text("abcd*90, abxcd*2, acbd*5, ad*3")
    for variant in VARIANTS:
        exact = inductive(log, variant=variant)  # type: ignore[call-overload]
        assert sorted(leaf.label for leaf in exact.leaves() if leaf.label) == list("abcdx")
        rough = inductive(log, noise=0.2, variant=variant)  # type: ignore[call-overload]
        assert str(rough) == "->('a', 'b', 'c', 'd')"


@given(
    ist.event_logs(min_cases=1),
    st.sampled_from([0.1, 0.3, 0.6, 0.95]),
    st.sampled_from(VARIANTS),
)
def test_noise_always_gives_a_reduced_tree_without_duplicates(log, noise, variant) -> None:
    tree = inductive(log, noise=noise, variant=variant)
    labels = [leaf.label for leaf in tree.leaves() if leaf.label]
    assert len(set(labels)) == len(labels)
    assert set(labels) <= set(log.activities)
    assert reduce_tree(tree) == tree


# ---------------------------------------------------------------------- guarantees


@given(ist.event_logs(min_cases=1))
def test_fitness_every_trace_is_in_the_language(oracle, log: ia.EventLog) -> None:
    tree = inductive(log)
    for trace in log.to_variants():
        assert oracle.accepts(tree, trace), (trace, str(tree))


@given(ist.event_logs(min_cases=1, max_cases=12, max_length=10, activities="abcdefg"))
def test_fitness_on_larger_alphabets(oracle, log: ia.EventLog) -> None:
    tree = inductive(log)
    for trace in log.to_variants():
        assert oracle.accepts(tree, trace), (trace, str(tree))


@given(ist.event_logs(min_cases=1), st.sampled_from(VARIANTS))
def test_result_is_a_valid_reduced_tree(log: ia.EventLog, variant: str) -> None:
    tree = inductive(log, variant=variant)  # type: ignore[call-overload]
    assert isinstance(tree, ProcessTree)
    # every activity exactly once: the parts of a cut never overlap
    assert sorted(leaf.label for leaf in tree.leaves() if leaf.label) == list(log.activities)
    assert reduce_tree(tree) == tree
    assert ProcessTree.parse(str(tree)) == tree
    for node in tree.walk():
        if node.operator in (Operator.SEQUENCE, Operator.PARALLEL):
            assert not any(child.is_tau for child in node.children)
        if node.operator is not None:
            assert all(child.operator is not node.operator or node.operator is Operator.LOOP
                       for child in node.children)  # fmt: skip


@given(
    ist.event_logs(min_cases=1, timestamps=False),
    st.sampled_from(VARIANTS),
    st.randoms(use_true_random=False),
)
def test_deterministic_and_invariant_to_trace_order(log, variant, rnd) -> None:
    tree = inductive(log, variant=variant)
    assert inductive(log, variant=variant) == tree
    traces = log.to_traces()
    rnd.shuffle(traces)
    shuffled = ia.EventLog.from_traces(traces, case_ids=[f"case-{i}" for i in range(len(traces))])
    assert inductive(shuffled, variant=variant) == tree
    assert inductive(ia.EventLog.from_variants(log.to_variants()), variant=variant) == tree


@given(ist.event_logs(min_cases=1))
def test_only_the_multiset_of_traces_matters(log: ia.EventLog) -> None:
    # timestamps, extra columns and case ids are irrelevant
    plain = ia.EventLog.from_traces(log.to_traces())
    assert inductive(log) == inductive(plain)
    assert inductive(log, variant="imd") == inductive(DFG.from_log(log))


@given(ist.event_logs(min_cases=1))
def test_directly_follows_variant_covers_the_graph_of_the_log(log: ia.EventLog) -> None:
    """IMd has no trace-level guarantee, but every observed step is possible in its tree."""
    observed = DFG.from_log(log)
    allowed = to_dfg(inductive(log, variant="imd"))
    assert set(observed.edges) <= set(allowed.edges)
    assert set(observed.start_activities) <= set(allowed.start_activities)
    assert set(observed.end_activities) <= set(allowed.end_activities)


# ---------------------------------------------------------------------- rediscoverability


def relabel(tree: ProcessTree) -> ProcessTree:
    """Give every leaf its own label: a, b, c, ... from left to right."""
    labels = iter("abcdefghijklmnopqrstuvwxyz")

    def go(node: ProcessTree) -> ProcessTree:
        if node.operator is None:
            return ProcessTree.leaf(next(labels))
        return ProcessTree(node.operator, None, tuple(go(child) for child in node.children))

    return go(tree)


def rediscoverable(tree: ProcessTree) -> bool:
    """No loop whose body can both start and end with the same activity."""
    for node in tree.walk():
        if node.operator is Operator.LOOP:
            body = to_dfg(node.children[0])
            if set(body.start_activities) & set(body.end_activities):
                return False
    return True


unique_trees = ist.process_trees(activities=("x",), max_leaves=6, allow_tau=False).map(relabel)


@given(unique_trees, st.sampled_from(VARIANTS))
def test_rediscoverability(oracle, tree: ProcessTree, variant: str) -> None:
    assume(rediscoverable(tree))
    try:
        language = tree.language(max_loops=1, limit=20_000)
    except ia.ModelError:
        assume(False)
    log = ia.EventLog.from_traces(sorted(language))
    found = inductive(log, variant=variant)  # type: ignore[call-overload]
    assert canonical(found) == canonical(tree), (str(tree), str(found))
    bound = min(2 * len(tree.activities), 7)
    assert oracle.bounded_language(found, bound) == oracle.bounded_language(tree, bound)


def test_rediscoverability_examples() -> None:
    for text in (
        "->('a', X(+('b', 'c'), 'e'), 'd')",
        "*(->('a', 'b'), +('c', 'd'), 'e')",
        "+(->('a', 'b'), *(->('c', 'd'), 'e'))",
        "X(*(->('a', X('b', 'c')), ->('d', 'e')), +('f', 'g'))",
        "->(*(->('a', 'b'), 'c'), *(->('d', 'e'), 'f'))",
    ):
        tree = ProcessTree.parse(text)
        log = ia.EventLog.from_traces(sorted(tree.language()))
        for variant in VARIANTS:
            found = inductive(log, variant=variant)  # type: ignore[call-overload]
            assert canonical(found) == canonical(tree), variant


def test_outside_the_class_the_language_still_fits(oracle) -> None:
    # the loop body +('a', 'b') can start and end with a: not rediscoverable
    tree = loop(par("a", "b"), "c")
    log = ia.EventLog.from_traces(sorted(tree.language()))
    found = inductive(log)
    assert canonical(found) != canonical(tree)
    assert all(oracle.accepts(found, trace) for trace in log.to_variants())


# ---------------------------------------------------------------------- edge cases


def test_empty_log_raises() -> None:
    empty = ia.EventLog.from_traces([])
    for variant in VARIANTS:
        with pytest.raises(ia.EmptyLogError, match="empty log"):
            inductive(empty, variant=variant)  # type: ignore[call-overload]
    with pytest.raises(ia.EmptyLogError, match="without activities"):
        inductive(DFG())
    with pytest.raises(ia.EmptyLogError):
        ia.datasets.simple("L1").filter_cases(np.zeros(6, dtype=bool)) | inductive()


def test_argument_validation() -> None:
    log = ia.datasets.simple("L1")
    with pytest.raises(ValueError, match="noise must lie"):
        inductive(log, noise=1.0)
    with pytest.raises(ValueError, match="noise must lie"):
        inductive(log, noise=-0.1)
    with pytest.raises(ValueError, match="variant must be one of"):
        inductive(log, variant="alpha")  # type: ignore[call-overload]
    with pytest.raises(ia.PieceError, match="inductive"):
        inductive(seq("a", "b"))  # type: ignore[call-overload]
    with pytest.raises(ia.PieceError, match="no parameter 'nois'"):
        inductive(nois=0.2)  # type: ignore[call-arg]


def test_hangul_labels() -> None:
    log = ia.EventLog.from_traces(
        [
            ["주문 접수", "결제", "포장", "배송"],
            ["주문 접수", "포장", "결제", "배송"],
            ["주문 접수", "취소"],
        ]
    )
    for variant in VARIANTS:
        tree = inductive(log, variant=variant)  # type: ignore[call-overload]
        assert str(tree) == "->('주문 접수', X(->(+('결제', '포장'), '배송'), '취소'))"
        assert tree.language() == set(log.to_variants())


def test_labels_that_look_like_syntax() -> None:
    log = ia.EventLog.from_traces([["tau", "->", "it's"], ["tau", "X('a')", "it's"]])
    tree = inductive(log)
    assert tree.language() == set(log.to_variants())
    assert ProcessTree.parse(str(tree)) == tree


def test_piece_usage() -> None:
    log = ia.datasets.simple("L1")
    step = inductive(noise=0.2)
    assert (step.name, dict(step.params)) == ("inductive", {"noise": 0.2})
    assert step.get_params(defaults=True) == {"inductive.noise": 0.2, "inductive.variant": "im"}
    assert (log | step) == inductive(log, noise=0.2)
    flow = ia.discover.dfg() | inductive()
    assert (log | flow) == inductive(log, variant="imd")
    assert repr(flow) == "dfg() | inductive()"


def test_a_dfg_with_metrics_or_without_starts_is_fine() -> None:
    timed = ia.EventLog.from_text("abc*3, acb", start="2024-01-01", step="1h")
    assert str(inductive(DFG.from_log(timed))) == "->('a', +('b', 'c'))"
    # without start and end activities, sources and sinks of the graph are used
    assert str(inductive(DFG({("a", "b"): 3, ("b", "c"): 3, ("b", "b"): 1}))) == (
        "->('a', *('b', tau), 'c')"
    )


# ---------------------------------------------------------------------- depth and scale


def nested_log(depth: int) -> ia.EventLog:
    """Log of ->(a1, X(b1, ->(a2, X(b2, ...)))): a tree as deep as ``2 * depth``."""
    traces = [[f"a{i:04d}" for i in range(k + 1)] + [f"b{k:04d}"] for k in range(depth)]
    return ia.EventLog.from_traces(traces)


@pytest.mark.parametrize("variant", ["im", "imd"])
def test_deep_trees_do_not_recurse(variant: str) -> None:
    log = nested_log(40)
    limit = sys.getrecursionlimit()
    frame = sys._getframe()
    used = 0
    while frame is not None:
        used += 1
        frame = frame.f_back  # type: ignore[assignment]
    sys.setrecursionlimit(used + 45)  # far less than the 80 levels of the result
    try:
        tree = inductive(log, variant=variant)  # type: ignore[call-overload]
    finally:
        sys.setrecursionlimit(limit)
    assert n_nodes(tree) == 4 * 40 - 1
    assert tree.depth == 2 * 40 - 1


@pytest.mark.parametrize(("variant", "depth"), [("im", 300), ("imd", 700)])
def test_very_deep_tree(variant: str, depth: int) -> None:
    tree = inductive(nested_log(depth), variant=variant)  # type: ignore[call-overload]
    assert n_nodes(tree) == 4 * depth - 1  # deeper than the recursion limit allows to walk
    leaves = [leaf.label for leaf in tree.leaves()]
    assert leaves[0] == "a0000"
    assert sorted(leaves) == sorted(f"{kind}{i:04d}" for kind in "ab" for i in range(depth))
    deepest = tree
    levels = 0
    while deepest.children:
        deepest = max(deepest.children, key=lambda child: len(child.children))
        levels += 1
    assert levels == 2 * depth - 1


def random_tree(rng: np.random.Generator, labels: list[str]) -> ProcessTree:
    """A random rediscoverable tree over the given labels."""
    if len(labels) == 1:
        return ProcessTree.leaf(labels[0])
    if len(labels) >= 3 and rng.random() < 0.25:
        head, tail = labels[:2], labels[2:]
        cut = int(rng.integers(0, len(tail)))
        body = seq(random_tree(rng, [head[0], *tail[:cut]]), ProcessTree.leaf(head[1]))
        return loop(body, random_tree(rng, tail[cut:])) if tail[cut:] else body
    k = int(rng.integers(2, min(4, len(labels)) + 1))
    cuts = sorted(rng.choice(np.arange(1, len(labels)), size=k - 1, replace=False).tolist())
    parts = [labels[i:j] for i, j in zip([0, *cuts], [*cuts, len(labels)], strict=True)]
    children = [random_tree(rng, part) for part in parts]
    operator = [seq, seq, xor, par][int(rng.integers(0, 4))]
    return operator(*children)


def play(tree: ProcessTree, rng: np.random.Generator) -> list[str]:
    """One random run of a tree."""
    if tree.operator is None:
        return [] if tree.label is None else [tree.label]
    if tree.operator is Operator.XOR:
        return play(tree.children[int(rng.integers(0, len(tree.children)))], rng)
    if tree.operator is Operator.SEQUENCE:
        return [a for child in tree.children for a in play(child, rng)]
    if tree.operator is Operator.LOOP:
        out = play(tree.children[0], rng)
        while rng.random() < 0.3:
            out += play(tree.children[int(rng.integers(1, len(tree.children)))], rng)
            out += play(tree.children[0], rng)
        return out
    runs = [play(child, rng) for child in tree.children]
    out = []
    while any(runs):
        pick = int(rng.choice([i for i, run in enumerate(runs) if run]))
        out.append(runs[pick].pop(0))
    return out


def simulated(n_activities: int, n_events: int, seed: int) -> tuple[ProcessTree, ia.EventLog]:
    rng = np.random.default_rng(seed)
    labels = [f"act {i:02d}" for i in range(n_activities)]
    tree = random_tree(rng, labels)
    traces: list[list[str]] = []
    total = 0
    while total < n_events:
        traces.append(play(tree, rng))
        total += len(traces[-1])
    return tree, ia.EventLog.from_traces(traces)


def test_scale_im_on_100k_events(oracle) -> None:
    tree, log = simulated(25, 100_000, seed=7)
    assert log.n_events >= 100_000
    assert log.n_activities == 25
    started = time.perf_counter()
    found = inductive(log)
    seconds = time.perf_counter() - started
    print(
        f"\nIM: {log.n_events:,} events, {log.n_cases:,} cases, {len(log.to_variants()):,} variants: {seconds:.2f} s"
    )
    assert seconds < 60
    assert sorted(leaf.label for leaf in found.leaves() if leaf.label) == list(log.activities)
    for trace in list(log.to_variants())[:300]:
        assert oracle.accepts(found, trace)
    assert canonical(found) == canonical(tree)  # the simulation is complete enough


def test_scale_im_on_a_tangled_log(oracle) -> None:
    """30 activities, incomplete behaviour: the miner needs its fall-throughs."""
    tree, log = simulated(30, 100_000, seed=11)
    assert (log.n_events >= 100_000, log.n_activities) == (True, 30)
    started = time.perf_counter()
    found = inductive(log)
    seconds = time.perf_counter() - started
    print(
        f"\nIM (tangled): {log.n_events:,} events, {len(log.to_variants()):,} variants: {seconds:.2f} s"
    )
    assert seconds < 60
    assert canonical(found) != canonical(tree)  # too much concurrency to be complete
    assert sorted(leaf.label for leaf in found.leaves() if leaf.label) == list(log.activities)
    shortest = sorted(log.to_variants(), key=len)[:200]
    assert all(oracle.accepts(found, trace) for trace in shortest)
    started = time.perf_counter()
    inductive(log, noise=0.2)
    print(f"IMf (tangled, noise=0.2): {time.perf_counter() - started:.2f} s")


def test_scale_dfg_and_imd_on_a_million_events() -> None:
    tree, small = simulated(25, 100_000, seed=7)
    variants = list(small.to_variants())
    rng = np.random.default_rng(0)
    lengths = np.array([len(v) for v in variants])
    picks = rng.integers(0, len(variants), size=int(1_050_000 / lengths.mean()))
    activity = np.array([a for i in picks.tolist() for a in variants[i]])
    log = ia.EventLog.from_columns(
        {"case_id": np.repeat(np.arange(len(picks)), lengths[picks]), "activity": activity},
        case="case_id",
        activity="activity",
        timestamp=None,
        start_timestamp=None,
        resource=None,
    )
    assert log.n_events >= 1_000_000
    started = time.perf_counter()
    graph = ia.discover.dfg(log)
    dfg_seconds = time.perf_counter() - started
    started = time.perf_counter()
    found = inductive(log, variant="imd")
    imd_seconds = time.perf_counter() - started
    print(f"\ndfg: {log.n_events:,} events: {dfg_seconds:.3f} s; IMd: {imd_seconds:.3f} s")
    assert dfg_seconds < 10
    assert imd_seconds < 10
    assert sum(graph.edges.values()) == log.n_events - log.n_cases
    assert found == inductive(graph)
    assert canonical(found) == canonical(tree)


def test_skipped_parts_are_merged_one_pair_at_a_time() -> None:
    # d, b and c are each optional, but b only ever follows d: `b` belongs to d's block.
    # Merging every jointly skipped neighbour at once would have swallowed c as well.
    assert (
        mine("ccc, d, dbc, dd") == "->(X(tau, ->(*('d', tau), X(tau, 'b'))), X(tau, *('c', tau)))"
    )
    assert mine("abc, ac, a, c, b") == "->(X(tau, 'a'), X(tau, 'b'), X(tau, 'c'))"
