"""The alpha algorithm: textbook nets and the short-loop extension."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import intarsia as ia
from intarsia.convert import reachability_graph
from intarsia.discover import alpha
from intarsia.discover._alpha import _maximal_pairs
from intarsia.models import PetriNet
from intarsia.testing import strategies as ist


def places(net: PetriNet) -> set[tuple[str, str]]:
    """Every place as (input activities, output activities), each joined to a word."""
    return {
        (
            "".join(sorted(t.name for t in net.preset(p))),
            "".join(sorted(t.name for t in net.postset(p))),
        )
        for p in net.places
    }


def language(net: PetriNet, max_length: int) -> frozenset[tuple[str, ...]]:
    return reachability_graph(net, max_states=20_000).traces(max_length=max_length, limit=None)


def words(text: str) -> set[tuple[str, ...]]:
    return {tuple(word) for word in text.split()}


def test_l1_gives_the_textbook_workflow_net() -> None:
    net = alpha(ia.datasets.simple("L1"))
    assert repr(net) == "PetriNet(6 places · 5 transitions · 14 arcs)"
    assert places(net) == {
        ("", "a"),  # start
        ("a", "be"),  # the two places after a: b or e, c or e
        ("a", "ce"),
        ("be", "d"),  # and the two before d
        ("ce", "d"),
        ("d", ""),  # end
    }
    assert [t.name for t in net.transitions] == list("abcde")
    assert all(t.label == t.name for t in net.transitions)
    assert net.initial_marking == ia.Marking(["start"])
    assert net.final_marking == ia.Marking(["end"])
    assert net.is_workflow_net()
    assert language(net, 6) == words("abcd acbd aed")
    system = reachability_graph(net)
    assert system.deadlocks == ()
    assert system.can_finish() == frozenset(range(system.n_states))


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (
            "L2",
            {("", "a"), ("af", "b"), ("af", "c"), ("b", "de"), ("c", "de"), ("e", "f"), ("d", "")},
        ),
        (
            "L3",
            {
                ("", "a"),
                ("af", "b"),
                ("b", "c"),
                ("b", "d"),
                ("c", "e"),
                ("d", "e"),
                ("e", "fg"),
                ("g", ""),
            },
        ),
        ("L4", {("", "ab"), ("ab", "c"), ("c", "de"), ("de", "")}),
    ],
)
def test_l2_to_l4(name: str, expected: set[tuple[str, str]]) -> None:
    log = ia.datasets.simple(name)
    net = alpha(log)
    assert places(net) == expected
    assert net.is_workflow_net()
    accepted = language(net, max(map(len, log.to_variants())))
    assert set(log.to_variants()) <= accepted


def test_l4_language_is_exactly_the_log() -> None:
    assert language(alpha(ia.datasets.simple("L4")), 5) == words("acd ace bcd bce")


def test_l5_shows_the_known_limit_of_alpha() -> None:
    # b sits in a short loop (b c d b) *and* is concurrent to e: alpha finds a net that
    # is a workflow net but cannot replay every trace of the log.
    log = ia.datasets.simple("L5")
    net = alpha(log)
    assert places(net) == {
        ("", "a"), ("a", "e"), ("ad", "b"), ("b", "cf"), ("c", "d"), ("e", "f"), ("f", ""),
    }  # fmt: skip
    assert net.is_workflow_net()
    assert set(log.to_variants()) <= language(net, 7)


def test_classic_alpha_cannot_handle_short_loops() -> None:
    one = ia.EventLog.from_text("ac, abc, abbc")
    net = alpha(one)
    assert net.preset("b") == {}
    assert net.postset("b") == {}  # b is disconnected
    assert places(net) == {("", "a"), ("a", "c"), ("c", "")}
    two = ia.EventLog.from_text("abd, abcbd*2, abcbcbd")  # b c b: a loop of length two
    net = alpha(two)
    assert net.preset("c") == net.postset("c") == {}  # b and c look concurrent
    # the unconnected c may fire anywhere; what remains of the process is a-b-d
    assert {t for t in language(net, 4) if "c" not in t} == words("abd")
    assert ("a", "b", "c", "b", "d") not in language(net, 5)


def test_plus_attaches_loops_of_length_one() -> None:
    log = ia.EventLog.from_text("ac, abc, abbc, abbbc")
    net = alpha(log, variant="plus")
    assert places(net) == {("", "a"), ("ab", "bc"), ("c", "")}
    assert language(net, 4) == words("ac abc abbc")
    assert net.is_workflow_net()


def test_plus_recognises_loops_of_length_two() -> None:
    log = ia.EventLog.from_text("abd, abcbd*2, abcbcbd")
    net = alpha(log, variant="plus")
    assert places(net) == {("", "a"), ("ac", "b"), ("b", "cd"), ("d", "")}
    assert net.is_workflow_net()
    assert language(net, 7) == words("abd abcbd abcbcbd")
    # without the pattern b c b, both orders still mean concurrency
    plain = ia.EventLog.from_text("abcd, acbd")
    assert alpha(plain, variant="plus") == alpha(plain)


def test_plus_with_a_loop_through_the_start_activity_is_not_sound() -> None:
    # a is the start activity and part of the loop a c a: alpha+ finds the places, but a
    # would need a token from both `start` and the loop. A known limit, not a crash.
    net = alpha(ia.EventLog.from_text("ab, acab*2, acacab"), variant="plus")
    assert places(net) == {("", "a"), ("a", "bc"), ("c", "a"), ("b", "")}
    assert language(net, 6) == frozenset()


def test_plus_equals_classic_without_short_loops() -> None:
    for name in ("L1", "L2", "L3", "L4"):
        log = ia.datasets.simple(name)
        assert alpha(log, variant="plus") == alpha(log)


def test_plus_when_everything_loops() -> None:
    net = alpha(ia.EventLog.from_text("aa, aaa"), variant="plus")
    assert repr(net) == "PetriNet(1 place · 1 transition · 2 arcs)"
    assert net.initial_marking == net.final_marking == ia.Marking(["start"])
    assert language(net, 2) == {(), ("a",), ("a", "a")}


def test_plus_with_a_loop_that_has_no_obvious_place() -> None:
    # x repeats, but only after a and before nothing consistent: it must not crash
    net = alpha(ia.EventLog.from_text("axxb, ab, bxxa, ba"), variant="plus")
    assert {t.name for t in net.transitions} == {"a", "b", "x"}


def test_single_activity_single_trace_and_hangul() -> None:
    one = alpha(ia.EventLog.from_text("a"))
    assert places(one) == {("", "a"), ("a", "")}
    assert language(one, 2) == {("a",)}
    chain = alpha(ia.EventLog.from_text("abc"))
    assert language(chain, 3) == {("a", "b", "c")}
    log = ia.EventLog.from_traces(
        [["접수", "결제", "포장", "배송"], ["접수", "포장", "결제", "배송"]]
    )
    net = alpha(log)
    assert language(net, 4) == set(log.to_variants())
    assert len(net.preset("배송")) == 2
    assert [t.name for t in net.postset("start")] == ["접수"]


def test_names_never_clash_with_labels() -> None:
    log = ia.EventLog.from_traces([["start", "p1", "end"], ["start", "p2", "end"]])
    net = alpha(log)
    names = [n.name for n in net.places] + [t.name for t in net.transitions]
    assert len(set(names)) == len(names)
    assert language(net, 3) == set(log.to_variants())


def test_validation_and_piece_usage() -> None:
    with pytest.raises(ia.EmptyLogError, match="empty log"):
        alpha(ia.EventLog.from_traces([]))
    with pytest.raises(ValueError, match="variant must be one of"):
        alpha(ia.datasets.simple("L1"), variant="beta")  # type: ignore[call-overload]
    step = alpha(variant="plus")
    assert repr(step) == "alpha(variant='plus')"
    assert (ia.datasets.simple("L1") | step) == alpha(ia.datasets.simple("L1"))


def brute_force_pairs(causal: np.ndarray, unrelated: np.ndarray) -> set:
    n = causal.shape[0]
    subsets = [s for k in range(1, n + 1) for s in itertools.combinations(range(n), k)]
    independent = [s for s in subsets if all(unrelated[i, j] for i in s for j in s)]
    valid = {
        (a, b) for a in independent for b in independent if all(causal[i, j] for i in a for j in b)
    }
    return {
        (a, b)
        for a, b in valid
        if not any(
            (a2, b2) != (a, b) and set(a) <= set(a2) and set(b) <= set(b2) for a2, b2 in valid
        )
    }


@given(ist.event_logs(min_cases=1, max_cases=10))
def test_places_are_exactly_the_maximal_pairs(log: ia.EventLog) -> None:
    n = log.n_activities
    follows = np.zeros((n, n), dtype=bool)
    for trace in log.to_traces():
        for a, b in itertools.pairwise(trace):
            follows[log.code_of(a), log.code_of(b)] = True
    causal, unrelated = follows & ~follows.T, ~follows & ~follows.T
    expected = brute_force_pairs(causal, unrelated)
    assert set(_maximal_pairs(causal, unrelated)) == expected
    net = alpha(log)
    assert len(net.places) == len(expected) + 2
    assert len(net.transitions) == n


@given(st.integers(0, 2**20 - 1), st.integers(0, 2**20 - 1))
def test_maximal_pairs_on_arbitrary_relations(bits_a: int, bits_b: int) -> None:
    n = 4
    forward = np.array([bits_a >> i & 1 for i in range(n * n)], dtype=bool).reshape(n, n)
    forward &= ~np.eye(n, dtype=bool) | np.array([bits_b >> i & 1 for i in range(n)], dtype=bool)
    causal, unrelated = forward & ~forward.T, ~forward & ~forward.T
    assert set(_maximal_pairs(causal, unrelated)) == brute_force_pairs(causal, unrelated)


@given(ist.event_logs(min_cases=1), st.sampled_from(["classic", "plus"]))
def test_alpha_is_deterministic_and_total(log: ia.EventLog, variant: str) -> None:
    net = alpha(log, variant=variant)  # type: ignore[call-overload]
    assert net == alpha(ia.EventLog.from_variants(log.to_variants()), variant=variant)  # type: ignore[call-overload]
    assert sorted(t.label for t in net.transitions) == list(log.activities)
    assert net.initial_marking.total == 1
