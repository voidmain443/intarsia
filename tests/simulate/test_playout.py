"""play_out: every generated trace belongs to the model, with the right frequencies."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import intarsia as ia
from intarsia import simulate as sim
from intarsia.models.dfg import END, START


def accepts(net: ia.PetriNet, trace: tuple[str, ...]) -> bool:
    """Token-game oracle: can the net replay ``trace`` from the initial to the final marking?"""
    start = (net.initial_marking, 0)
    seen, todo = {start}, [start]
    while todo:
        marking, at = todo.pop()
        if at == len(trace) and net.is_final(marking):
            return True
        for transition in net.enabled(marking):
            if transition.label is None:
                state = (net.fire(marking, transition), at)
            elif at < len(trace) and transition.label == trace[at]:
                state = (net.fire(marking, transition), at + 1)
            else:
                continue
            if state not in seen:
                seen.add(state)
                todo.append(state)
    return False


TREE = ia.seq(
    "a", ia.xor("b", ia.seq("c", "d")), ia.par("e", ia.seq("f", "g")), ia.xor("h", ia.tau())
)


def test_tree_traces_are_in_the_language_and_all_variants_appear() -> None:
    log = sim.play_out(TREE, n_cases=5000, seed=1)
    language = TREE.language()
    variants = log.to_variants()
    assert set(variants) == language
    assert len(language) == 2 * 3 * 2
    assert log.n_cases == 5000


def test_tree_frequencies_match_the_semantics() -> None:
    stats = pytest.importorskip("scipy.stats")
    # xor: uniform; parallel: each branch that can move is equally likely to move next.
    log = sim.play_out(TREE, n_cases=40_000, seed=2)
    variants = log.to_variants()
    interleaving = {("e", "f", "g"): 1 / 2, ("f", "e", "g"): 1 / 4, ("f", "g", "e"): 1 / 4}
    observed, expected = [], []
    for trace in sorted(TREE.language()):
        middle = tuple(x for x in trace if x in "efg")
        observed.append(variants[trace])
        expected.append(40_000 * 0.5 * interleaving[middle] * 0.5)
    assert stats.chisquare(observed, expected).pvalue > 0.001


def test_tree_branch_weights_and_loop_probability() -> None:
    stats = pytest.importorskip("scipy.stats")
    tree = ia.seq(ia.xor("a", "b", "c"), ia.loop("d", "e"))
    log = sim.play_out(
        tree, n_cases=30_000, seed=3, probabilities={"a": 0.6, "b": 0.3, sim.repeat("d"): 0.25}
    )
    first = np.bincount(log.activity_codes[log.offsets[:-1]], minlength=5)[:3]
    assert stats.chisquare(first, 30_000 * np.array([0.6, 0.3, 0.1])).pvalue > 0.001
    redos = (log.case_lengths - 2) // 2  # geometric: P(k redos) = 0.25**k * 0.75
    counts = np.bincount(redos, minlength=4)
    expected = 30_000 * 0.75 * 0.25 ** np.arange(4)
    assert stats.chisquare(counts[:4], expected * counts[:4].sum() / expected.sum()).pvalue > 0.001
    assert abs(redos.mean() - 1 / 3) < 0.01
    # the default: uniform choices and redo=0.5
    plain = sim.play_out(tree, n_cases=30_000, seed=3)
    assert abs((plain.case_lengths - 2).mean() / 2 - 1.0) < 0.03
    assert (
        abs(
            (sim.play_out(tree, n_cases=30_000, seed=3, redo=0.2).case_lengths - 2).mean() / 2
            - 0.25
        )
        < 0.01
    )


@given(st.integers(0, 10_000))
def test_random_tree_play_out_stays_in_the_language(seed: int) -> None:
    tree = sim.random_tree(5, seed=seed, weights={"seq": 3, "xor": 2, "par": 2, "loop": 1})
    log = sim.play_out(tree, n_cases=60, seed=seed, redo=0.3, max_length=10_000)
    loops = max((len(t) for t in log.to_traces()), default=0)
    language = tree.language(max_loops=min(loops, 3), limit=None)
    short = [t for t in log.to_traces() if len(t) <= 8]
    net = ia.convert.to_petri(tree)
    for trace in short:
        assert trace in language or accepts(net, trace)
    for trace in log.to_traces():
        assert accepts(net, trace), trace


def test_empty_traces_are_dropped_and_counted() -> None:
    log = sim.play_out(ia.xor("a", ia.tau()), n_cases=10_000, seed=5)
    missing = 10_000 - log.n_cases
    assert abs(missing - 5000) < 200
    assert log.to_variants() == {("a",): log.n_cases}
    assert log.case_ids.max() < 10_000  # case i is draw i, so the gaps are the empty draws
    assert len(set(log.case_ids.tolist())) == log.n_cases
    assert sim.play_out(ia.tau(), n_cases=10, seed=1).n_cases == 0


def test_dfg_play_out_follows_edges_with_their_frequencies() -> None:
    real = ia.datasets.simple("L2")
    dfg = ia.discover.dfg(real)
    log = sim.play_out(dfg, n_cases=20_000, seed=4)
    played = ia.discover.dfg(log)
    assert set(played.edges) <= set(dfg.edges)
    assert set(played.start_activities) <= set(dfg.start_activities)
    assert set(played.end_activities) <= set(dfg.end_activities)
    truth = dfg.probabilities()
    out = {a: sum(n for (s, _), n in played.edges.items() if s == a) for a in played.activities}
    for (a, b), p in truth.items():
        if a == START or b == END:
            continue
        total = out[a] + played.end_activities.get(a, 0)
        assert (
            abs(played.edges.get((a, b), 0) / total - p) < 4 * np.sqrt(p * (1 - p) / total) + 1e-9
        )
    # uniform=True ignores the frequencies
    flat = ia.discover.dfg(sim.play_out(dfg, n_cases=20_000, seed=4, uniform=True))
    b_out = {t: n for (s, t), n in flat.edges.items() if s == "b"}
    assert max(b_out.values()) / min(b_out.values()) < 1.15


def test_markov_chain_frequencies() -> None:
    chain = sim.Markov(
        {
            (START, "a"): 0.7,
            (START, "b"): 0.3,
            ("a", "b"): 0.5,
            ("a", END): 0.5,
            ("b", "a"): 0.2,
            ("b", END): 0.8,
        }
    )
    log = sim.play_out(chain, n_cases=50_000, seed=6)
    variants = log.to_variants()
    assert abs(variants[("a",)] / 50_000 - 0.35) < 0.01
    assert abs(variants[("b",)] / 50_000 - 0.24) < 0.01
    assert abs(variants[("a", "b")] / 50_000 - 0.7 * 0.5 * 0.8) < 0.01
    # second order: the next step depends on the last two
    second = sim.Markov.from_log(ia.EventLog.from_text("abc*3, bbd*2"), order=2)
    assert set(sim.play_out(second, n_cases=500, seed=1).to_variants()) == {
        tuple("abc"),
        tuple("bbd"),
    }
    assert pickle.loads(pickle.dumps(chain)) == chain


def test_petri_net_play_out_is_a_valid_firing_sequence() -> None:
    for name in ("L1", "L2", "L5"):
        net = (
            ia.discover.alpha(ia.datasets.simple(name))
            if name == "L1"
            else ia.convert.to_petri(ia.discover.inductive(ia.datasets.simple(name)))
        )
        log = sim.play_out(net, n_cases=300, seed=7, max_length=200, on_incomplete="drop")
        assert log.n_cases > 250
        for trace in log.to_variants():
            assert accepts(net, trace), (name, trace)


def test_petri_net_matches_the_tree_it_came_from() -> None:
    tree = ia.seq("a", ia.par("b", "c"), ia.xor("d", "e"))
    log = sim.play_out(ia.convert.to_petri(tree), n_cases=4000, seed=8)
    assert set(log.to_variants()) == tree.language()
    weighted = sim.play_out(
        ia.convert.to_petri(tree), n_cases=4000, seed=8, weights={"d": 9, "e": 1}
    )
    share = (weighted.labels == "d").sum() / 4000
    assert abs(share - 0.9) < 0.02


def test_heuristics_net_is_played_through_its_petri_net() -> None:
    real = ia.datasets.simple("L4")
    net = ia.discover.heuristics(real)
    log = sim.play_out(net, n_cases=500, seed=9, on_incomplete="drop")
    assert log.n_cases > 0
    assert set(log.to_variants()) <= set(real.to_variants())


def test_max_length_guard() -> None:
    endless = sim.Markov({(START, "a"): 1.0, ("a", "a"): 0.999, ("a", END): 0.001})
    with pytest.raises(ia.ModelError, match="did not finish"):
        sim.play_out(endless, n_cases=50, seed=1, max_length=20)
    kept = sim.play_out(endless, n_cases=50, seed=1, max_length=20, on_incomplete="keep")
    assert kept.n_cases == 50
    assert kept.case_lengths.max() == 20
    dropped = sim.play_out(endless, n_cases=2000, seed=1, max_length=20, on_incomplete="drop")
    assert 0 < dropped.n_cases < 100
    assert dropped.case_lengths.max() <= 20
    loop = ia.loop("a", "b")
    with pytest.raises(ia.ModelError, match="max_length"):
        sim.play_out(loop, n_cases=200, seed=1, redo=0.99, max_length=10)
    cut = sim.play_out(loop, n_cases=200, seed=1, redo=0.99, max_length=10, on_incomplete="keep")
    assert cut.case_lengths.max() == 10
    assert (
        sim.play_out(
            loop, n_cases=200, seed=1, redo=0.99, max_length=10, on_incomplete="drop"
        ).n_cases
        < 60
    )


def test_a_deadlocking_net_is_reported() -> None:
    net = ia.PetriNet(
        places=["p0", "p1", "p2"],
        transitions=[("t1", "a"), ("t2", "b")],
        arcs=[("p0", "t1"), ("t1", "p1"), ("p1", "t2"), ("p2", "t2")],
        initial_marking=["p0"],
        final_marking=["p2"],
    )
    with pytest.raises(ia.ModelError, match="deadlock"):
        sim.play_out(net, n_cases=5, seed=1)
    assert sim.play_out(net, n_cases=5, seed=1, on_incomplete="keep").to_variants() == {("a",): 5}


@pytest.mark.parametrize(
    "model",
    [
        TREE,
        ia.discover.dfg(ia.datasets.simple("L2")),
        ia.convert.to_petri(ia.seq("a", ia.par("b", "c"), ia.loop("d", "e"))),
    ],
    ids=["tree", "dfg", "petri"],
)
def test_reproducible(model: object) -> None:
    one = sim.play_out(model, n_cases=500, seed=11)
    two = sim.play_out(model, n_cases=500, seed=11)
    other = sim.play_out(model, n_cases=500, seed=12)
    assert one.equals(two)
    assert one.fingerprint() == two.fingerprint()
    assert one.fingerprint() != other.fingerprint()
    # the first cases do not depend on how many are drawn
    assert sim.play_out(model, n_cases=50, seed=11).to_traces() == one.to_traces()[:50]
    assert sim.play_out(model, n_cases=500, seed=np.random.default_rng(3)).n_cases > 0


def test_synthetic_timestamps_and_pipe() -> None:
    log = sim.play_out(
        ia.seq("a", "b", "c"), n_cases=3, seed=1, start="2024-01-01", step="1h", case_step="1d"
    )
    assert log.has_timestamps
    assert log.timestamps[:4].astype("datetime64[h]").astype(str).tolist() == [
        "2024-01-01T00", "2024-01-01T01", "2024-01-01T02", "2024-01-02T00",
    ]  # fmt: skip
    chain = sim.play_out(
        ia.discover.dfg(ia.datasets.simple("L1")), n_cases=20, seed=1, start="2024-01-01"
    )
    assert (
        np.diff(chain.timestamps.view(np.int64))[chain.case_index[1:] == chain.case_index[:-1]] > 0
    ).all()
    piped = TREE | sim.play_out(n_cases=10, seed=1)
    assert piped.equals(sim.play_out(TREE, n_cases=10, seed=1))


def test_bad_arguments() -> None:
    # core words this message; what must hold is the kind of error and what it names
    with pytest.raises(ia.PieceError, match=r"(?s)play_out\(\).*\bstr\b"):
        sim.play_out("abc", n_cases=3)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="on_incomplete"):
        sim.play_out(TREE, on_incomplete="ignore")  # type: ignore[arg-type]
    with pytest.raises(ia.ModelError, match="process trees"):
        sim.play_out(ia.discover.dfg(ia.datasets.simple("L1")), probabilities={"a": 1.0})
    assert sim.play_out(TREE, n_cases=0, seed=1).n_cases == 0


def test_bpmn_models_are_played_through_their_petri_net() -> None:
    tree = ia.seq("a", ia.xor("b", "c"), ia.par("d", "e"))
    bpmn = ia.convert.to_bpmn(tree)
    assert isinstance(bpmn, ia.BPMN)
    log = sim.play_out(bpmn, n_cases=2000, seed=1)
    assert set(log.to_variants()) == tree.language()
    assert log.equals(sim.play_out(ia.convert.to_petri(bpmn), n_cases=2000, seed=1))
    timed = sim.Process(bpmn, waits={"*": "1min"}).generate(n_cases=200, seed=1)
    assert set(timed.to_variants()) <= tree.language()
    twin = sim.fit(sim.play_out(tree, n_cases=500, seed=2, start="2024-01-01"), flow=bpmn)
    assert set(twin.generate(200, seed=1).to_variants()) <= tree.language()
