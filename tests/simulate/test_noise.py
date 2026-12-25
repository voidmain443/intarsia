"""Noise pieces and random trees."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import intarsia as ia
from intarsia import simulate as sim
from intarsia.models.tree import Operator

PIECES = {
    "swap": sim.swap_events,
    "drop": sim.drop_events,
    "insert": sim.insert_events,
    "duplicate": sim.duplicate_events,
    "relabel": sim.relabel_events,
}


def timed() -> ia.EventLog:
    return ia.datasets.order_to_cash(n_cases=400)


def plain() -> ia.EventLog:
    return ia.EventLog.from_text("abcd*600, acbd*300, aed*100")


@pytest.mark.parametrize("name", sorted(PIECES))
@pytest.mark.parametrize("make", [timed, plain], ids=["timed", "order-only"])
def test_rate_zero_is_the_identity_and_seeds_reproduce(name: str, make: object) -> None:
    log = make()  # type: ignore[operator]
    piece = PIECES[name]
    assert piece(log, rate=0.0, seed=1) is log
    noisy = piece(log, rate=0.2, seed=1)
    assert not noisy.equals(log)
    assert noisy.equals(piece(log, rate=0.2, seed=1))
    assert not noisy.equals(piece(log, rate=0.2, seed=2))
    assert noisy.equals(log | piece(rate=0.2, seed=1))  # usable as a pipeline step
    assert noisy.roles == log.roles
    assert noisy.case_columns == log.case_columns
    assert set(noisy.case_ids.tolist()) <= set(log.case_ids.tolist())
    with pytest.raises(ValueError, match="rate"):
        piece(log, rate=1.5)


def test_swap_events() -> None:
    log = plain()
    noisy = sim.swap_events(log, rate=0.1, seed=1)
    assert noisy.n_events == log.n_events
    assert noisy.case_lengths.tolist() == log.case_lengths.tolist()
    for before, after in zip(log.to_traces(), noisy.to_traces(), strict=True):
        assert sorted(before) == sorted(after)
        moved = [i for i, (x, y) in enumerate(zip(before, after, strict=True)) if x != y]
        assert all(after[i] == before[i + 1] and after[i + 1] == before[i] for i in moved[::2])
    changed = sum(a != b for a, b in zip(log.to_traces(), noisy.to_traces(), strict=True))
    assert changed == pytest.approx(1000 * (1 - 0.9**3), rel=0.25)
    everything = sim.swap_events(ia.EventLog.from_text("abcdef"), rate=1.0, seed=1)
    assert everything.to_traces() == [tuple("badcfe")]
    # with timestamps, the two events trade places and the timestamps stay in order
    stamped = timed()
    swapped = sim.swap_events(stamped, rate=0.3, seed=1)
    np.testing.assert_array_equal(np.sort(swapped.timestamps), np.sort(stamped.timestamps))
    assert swapped.to_traces() != stamped.to_traces()


def test_drop_duplicate_insert_counts() -> None:
    log = plain()
    n = log.n_events
    dropped = sim.drop_events(log, rate=0.1, seed=1)
    assert dropped.n_events == pytest.approx(0.9 * n, rel=0.02)
    assert sim.drop_events(log, rate=1.0, seed=1).n_events == 0
    doubled = sim.duplicate_events(log, rate=0.1, seed=1)
    assert doubled.n_events == pytest.approx(1.1 * n, rel=0.02)
    assert sim.duplicate_events(ia.EventLog.from_text("abc"), rate=1.0).to_traces() == [
        tuple("aabbcc")
    ]
    more = sim.insert_events(log, rate=0.1, seed=1)
    assert more.n_events == pytest.approx(1.1 * n, rel=0.02)
    assert set(more.activities) == set(log.activities)
    alien = sim.insert_events(log, rate=0.1, seed=1, activities=["x", "y"])
    counts = dict(zip(alien.activities, np.bincount(alien.activity_codes).tolist(), strict=True))
    assert counts["x"] + counts["y"] == alien.n_events - n
    assert counts["x"] == pytest.approx(counts["y"], rel=0.3)
    # removing the inserted events gives the log back
    assert alien.filter_events(~np.isin(alien.labels, ["x", "y"])).to_traces() == log.to_traces()


def test_relabel_events() -> None:
    log = plain()
    noisy = sim.relabel_events(log, rate=0.1, seed=1)
    assert noisy.n_events == log.n_events
    differs = [
        x != y
        for a, b in zip(log.to_traces(), noisy.to_traces(), strict=True)
        for x, y in zip(a, b, strict=True)
    ]
    assert np.mean(differs) == pytest.approx(0.1, abs=0.015)  # a relabeled event always changes
    assert set(noisy.activities) <= set(log.activities)
    assert sim.relabel_events(log, rate=1.0, seed=1, activities=["z"]).activities == ("z",)


def test_jitter_timestamps() -> None:
    log = timed()
    noisy = sim.jitter_timestamps(log, scale="30min", seed=1)
    assert noisy.n_events == log.n_events
    assert noisy.to_traces() != log.to_traces()  # some events changed places
    assert (noisy.start_timestamps <= noisy.timestamps).all()
    took = lambda x: np.sort((x.timestamps - x.start_timestamps).astype(np.int64))  # noqa: E731
    np.testing.assert_array_equal(took(noisy), took(log))  # durations are kept
    order = np.lexsort((log.timestamps, log.case_ids[log.case_index]))
    assert order.tolist() == list(range(log.n_events))
    shift = np.sort(noisy.timestamps.view(np.int64)) - np.sort(log.timestamps.view(np.int64))
    assert np.abs(shift).max() < 6 * 1800 * 1e9
    assert sim.jitter_timestamps(log, scale=0, seed=1) is log
    assert sim.jitter_timestamps(log, rate=0.0, seed=1) is log
    some = sim.jitter_timestamps(log, scale="30min", rate=0.2, seed=1)
    same = np.isin(some.timestamps, log.timestamps).mean()
    assert same == pytest.approx(0.8, abs=0.05)
    with pytest.raises(ia.IntarsiaError, match="timestamp"):
        sim.jitter_timestamps(plain())


def test_add_noise_combines_the_kinds() -> None:
    log = plain()
    assert sim.add_noise(log, seed=1) is log
    noisy = sim.add_noise(
        log, swap=0.05, drop=0.05, insert=0.05, duplicate=0.05, relabel=0.05, seed=1
    )
    assert noisy.equals(
        sim.add_noise(log, swap=0.05, drop=0.05, insert=0.05, duplicate=0.05, relabel=0.05, seed=1)
    )
    assert len(noisy.to_variants()) > 20
    assert noisy.n_events == pytest.approx(log.n_events * 1.05 * 1.05 * 0.95, rel=0.03)
    stamped = sim.add_noise(timed(), jitter="10min", seed=1)
    assert not stamped.equals(timed())
    # noise makes discovery harder: the reason these pieces exist
    clean = ia.discover.dfg(log)
    assert len(ia.discover.dfg(noisy).edges) > len(clean.edges)


# ---------------------------------------------------------------------- random trees


def nodes(tree: ia.ProcessTree) -> list[ia.ProcessTree]:
    out, todo = [], [tree]
    while todo:
        node = todo.pop()
        out.append(node)
        todo.extend(node.children)
    return out


@given(st.integers(1, 40), st.integers(0, 10_000))
def test_random_tree_is_valid_and_reproducible(n: int, seed: int) -> None:
    tree = sim.random_tree(n, seed=seed)
    assert len(tree.activities) == n
    leaves = [x.label for x in nodes(tree) if x.operator is None and x.label is not None]
    assert sorted(leaves) == sorted(tree.activities)  # every activity exactly once
    assert tree == sim.random_tree(n, seed=seed)
    for node in nodes(tree):
        if node.operator is Operator.LOOP:
            assert len(node.children) == 2
        elif node.operator is not None:
            assert 2 <= len(node.children) <= 4  # three, plus a possible silent branch
    log = sim.play_out(tree, n_cases=20, seed=seed, redo=0.3, max_length=100_000)
    assert set(log.activities) <= set(tree.activities)


def test_random_tree_options() -> None:
    assert sim.random_tree(1, seed=1) == ia.ProcessTree(label="a")
    assert sim.random_tree(3, seed=1, labels=["x", "y", "z"]).activities == ("x", "y", "z")
    assert sim.random_tree(30, seed=1).activities[0] == "a01"
    assert len({sim.random_tree(8, seed=s) for s in range(30)}) > 25
    only_seq = sim.random_tree(12, seed=1, weights={"seq": 1})
    assert {x.operator for x in nodes(only_seq)} == {Operator.SEQUENCE, None}
    assert len(only_seq.language()) == 1
    counts = dict.fromkeys(Operator, 0)
    for seed in range(200):
        for node in nodes(sim.random_tree(10, seed=seed, weights={"xor": 3, "par": 1}, silent=0)):
            if node.operator is not None:
                counts[node.operator] += 1
    assert counts[Operator.SEQUENCE] == counts[Operator.LOOP] == 0
    assert counts[Operator.XOR] / counts[Operator.PARALLEL] == pytest.approx(3, rel=0.25)
    no_tau = [x for s in range(50) for x in nodes(sim.random_tree(8, seed=s, silent=0))]
    assert all(x.operator is not None or x.label is not None for x in no_tau)
    wide = [
        len(x.children)
        for s in range(50)
        for x in nodes(sim.random_tree(20, seed=s, max_children=6, silent=0))
    ]
    assert max(wide) == 6
    for bad in (
        lambda: sim.random_tree(0),
        lambda: sim.random_tree(3, weights={"and": 1}),
        lambda: sim.random_tree(3, weights={"seq": 0}),
        lambda: sim.random_tree(3, labels=["a", "a", "b"]),
        lambda: sim.random_tree(3, max_children=1),
    ):
        with pytest.raises(ValueError, match="must|unknown"):
            bad()


def test_random_trees_benchmark_a_discovery_algorithm() -> None:
    # the round trip these generators are for: tree -> log -> discovery -> compare
    rediscovered = 0
    for seed in range(20):
        tree = sim.random_tree(6, seed=seed, weights={"seq": 2, "xor": 1, "par": 1}, silent=0)
        log = sim.play_out(tree, n_cases=2000, seed=seed)
        found = ia.discover.inductive(log)
        rediscovered += found.language() == tree.language()
    assert rediscovered >= 18
