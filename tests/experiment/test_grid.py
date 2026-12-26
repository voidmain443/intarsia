"""The experiment runner, its cache, and resampling helpers."""

from __future__ import annotations

import itertools
import operator
import pickle
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import intarsia as ia
from intarsia.experiment import (
    Cache,
    Experiment,
    bootstrap_logs,
    duration,
    kfold,
    metric,
    stability,
    train_test_split,
    variants,
)
from intarsia.experiment._cache import is_secret, shown, token

CALLS: list[str] = []


@ia.piece
def counted_dfg(log: ia.EventLog, /, *, minimum: int = 0) -> ia.DFG:
    """A tiny discovery step that counts its calls."""
    CALLS.append(f"dfg {minimum}")
    if minimum < 0:
        raise ValueError(f"minimum must not be negative, got {minimum}")
    graph = ia.DFG.from_log(log)
    return ia.DFG({e: f for e, f in graph.edges.items() if f >= minimum}, n_cases=graph.n_cases)


@ia.piece
def counted_top(log: ia.EventLog, /, *, k: int = 10) -> ia.EventLog:
    CALLS.append(f"top {k}")
    return log.filter_cases(log.variant_index < k)


@ia.piece
def hashed(log: ia.EventLog, /, *, salt: str = "", factor: int = 1) -> ia.EventLog:
    if factor > 1:
        raise RuntimeError(f"cannot use {salt} with {factor}")
    return log


def n_edges(graph: ia.DFG) -> int:
    return graph.n_edges


def coverage(graph: ia.DFG, log: ia.EventLog) -> float:
    return graph.n_cases / log.n_cases


L2 = ia.datasets.simple("L2")
FLOW = counted_top() | counted_dfg()
GRID = {"counted_top.k": [1, 3, 5], "minimum": [0, 2]}


@pytest.fixture(autouse=True)
def _reset() -> None:
    CALLS.clear()


def test_results_equal_manual_execution() -> None:
    result = Experiment(FLOW, logs=L2, params=GRID, metrics=[n_edges, coverage]).run()
    assert result.table().n_rows == 6
    assert result.params == ("counted_top.k", "counted_dfg.minimum")
    for row in result.table().rows():
        graph = (
            L2
            | counted_top(k=row["counted_top.k"])
            | counted_dfg(minimum=row["counted_dfg.minimum"])
        )
        assert (row["n_edges"], row["coverage"]) == (graph.n_edges, graph.n_cases / L2.n_cases)
        assert row["error"] == ""
        assert row["runtime"] > 0


def test_cache_computes_shared_prefixes_once_and_changes_nothing() -> None:
    experiment = Experiment(FLOW, logs=L2, params=GRID, metrics=[n_edges], repeats=1)
    plain = experiment.run(cache=False)
    assert len(CALLS) == 12
    CALLS.clear()
    store = Cache()
    cached = experiment.run(cache=store)
    assert sorted(CALLS) == sorted([f"top {k}" for k in (1, 3, 5)] + ["dfg 0", "dfg 2"] * 3)
    assert cached.table().drop("runtime") == plain.table().drop("runtime")
    CALLS.clear()
    again = experiment.run(cache=store)
    assert CALLS == []
    assert again.table() == cached.table()  # also the runtimes: those of the original computation
    assert store.hits >= 6
    assert "hits" in repr(store)


def test_disk_cache_survives_processes_and_damage(tmp_path: Path) -> None:
    experiment = Experiment(FLOW, logs=L2, params=GRID, metrics=[n_edges])
    first = experiment.run(cache=tmp_path / "cache")
    CALLS.clear()
    second = experiment.run(cache=str(tmp_path / "cache"))
    assert CALLS == []
    assert first.table() == second.table()
    files = sorted((tmp_path / "cache").iterdir())
    assert len(files) == 9
    files[0].write_bytes(b"damaged")
    assert experiment.run(cache=tmp_path / "cache").table().drop("runtime") == first.table().drop(
        "runtime"
    )
    small = Cache(max_items=2)
    experiment.run(cache=small)
    assert len(small) == 2
    small.clear()
    assert len(small) == 0
    with pytest.raises(ValueError, match="max_items"):
        Cache(max_items=-1)


def test_cache_key_follows_code_parameters_and_content() -> None:
    def make(factor: int) -> object:
        def scale(x: int, *, by: int = 2) -> int:
            return x * by * factor

        return scale

    assert token(make(1)) == token(make(1))
    assert token(make(1)) != token(make(2))
    one, two = (lambda x: x + 1), (lambda x: x + 2)
    assert token(one) != token(two)
    assert token(counted_top(k=1)) != token(counted_top(k=2))
    assert token(1) != token(1.0) != token(True)
    assert token({"a": 1, "b": 2}) == token({"b": 2, "a": 1})
    assert token(np.arange(3)) == token(np.arange(3)) != token(np.arange(4))
    assert token(L2) == token(ia.datasets.simple("L2"))
    assert token(np.random.default_rng(0)) is None
    assert token([object()]) is None
    for value in (None, {1, 2}, (1, "a"), np.float64(1), np.log, len, "x".upper, ia.par("a", "b"),
                  ia.Table({"a": [1]}), duration(), operator.add, int, np.array(["a", None], object),
                  ia.Operator.LOOP, np.timedelta64(1, "s"), ia.stats.funnel, slice(1, 2)):  # fmt: skip
        assert (token(value) is None) == (getattr(value, "__name__", "") == "upper"), value


def test_unkeyable_parameters_work_without_caching() -> None:
    sampler = ia.filters.sample(n=5, seed=np.random.default_rng(0))
    flow = sampler | counted_dfg()
    result = Experiment(flow, logs=L2, params={"minimum": [0, 1]}, metrics=[n_edges]).run()
    assert result.errors.n_rows == 0
    assert len(CALLS) == 2


def test_failures_are_recorded_and_do_not_stop_the_run() -> None:
    def broken(graph: ia.DFG) -> float:
        if graph.n_edges > 6:
            raise ZeroDivisionError("too many edges")
        return 1.0

    result = Experiment(
        FLOW,
        logs=L2,
        params={"minimum": [-1, 0, 100]},
        metrics={"edges": n_edges, "broken": broken, "table": lambda g: g.to_table()},
    ).run()
    first, second, third = result.table().rows()
    assert first["error"].startswith("step 'counted_dfg': ValueError: minimum must not be negative")
    assert np.isnan(first["edges"])
    assert "metric 'broken': ZeroDivisionError: too many edges" in second["error"]
    assert "metric 'table': PieceError: returned Table" in second["error"]
    assert second["edges"] > 6
    assert third["broken"] == 1
    assert result.errors.n_rows == 3
    assert "3 with errors" in repr(result)
    assert result.best("edges")["counted_dfg.minimum"] == 0


def test_seeds_are_derived_shared_and_stable() -> None:
    flow = ia.filters.sample(n=8) | counted_top() | counted_dfg()
    kwargs = {"logs": L2, "metrics": {"edges": n_edges, "cases": lambda g: g.n_cases}, "repeats": 4}
    grid = {"counted_top.k": [2, 3]}
    first = Experiment(flow, params=grid, seed=7, **kwargs).run()  # type: ignore[arg-type]
    assert first.table().drop("runtime") == Experiment(flow, params=grid, seed=7, **kwargs).run(
        cache=False
    ).table().drop("runtime")  # type: ignore[arg-type]
    # The other order and other values of a later step leave each run's draw alone.
    more = Experiment(flow, params={"counted_top.k": [9, 3, 2]}, seed=7, **kwargs).run()  # type: ignore[arg-type]

    def of(result: object, k: int) -> list[float]:
        t = result.table()  # type: ignore[attr-defined]
        return t.filter(t["counted_top.k"] == k)["cases"].tolist()

    assert of(first, 2) == of(more, 2)
    assert of(first, 3) == of(more, 3)
    other = Experiment(flow, params=grid, seed=8, **kwargs).run()  # type: ignore[arg-type]
    assert first.table().drop("runtime") != other.table().drop("runtime")
    draws = Experiment(
        ia.filters.sample(n=3),
        logs=L2,
        repeats=20,
        metrics={"ids": lambda log: str(log.case_ids.tolist())},
    ).run()
    assert len(set(draws.table()["ids"].tolist())) > 5
    fixed = Experiment(flow.with_params({"sample.seed": 1}), logs=L2, metrics=[n_edges])
    assert fixed.run().table()["n_edges"].shape == (1,)
    with pytest.raises(ia.PieceError, match="identical"):
        Experiment(flow.with_params({"sample.seed": 1}), logs=L2, repeats=2)


def test_bootstrap_uses_the_same_samples_for_all_configurations() -> None:
    experiment = Experiment(
        counted_top(),
        logs={"x": L2, "y": ia.datasets.simple("L1")},
        params={"k": [99, 100]},
        metrics={
            "mix": lambda log: str(sorted(log.to_variants().items())),
            "n": lambda r, log: log.n_cases,
        },
        repeats=3,
        bootstrap=True,
    )
    assert len(experiment) == 12
    table = experiment.run().table()
    mixes: dict[tuple[str, int], set[str]] = {}
    for row in table.rows():
        mixes.setdefault((row["log"], row["repetition"]), set()).add(row["mix"])
        assert row["n"] == {"x": L2.n_cases, "y": 6}[row["log"]]
    assert all(len(v) == 1 for v in mixes.values())
    assert len(set.union(*mixes.values())) > 3


def test_parallel_equals_sequential(tmp_path: Path) -> None:
    flow = (
        ia.filters.sample(frac=0.7)
        | ia.filters.top_variants()
        | ia.as_piece(ia.DFG.from_log, name="dfg")
    )
    experiment = Experiment(
        flow,
        logs={"L2": L2, "L4": ia.datasets.simple("L4")},
        params={"top_variants.k": [1, 2, 3]},
        metrics={"edges": operator.attrgetter("n_edges")},
        repeats=2,
        seed=3,
    )
    serial = experiment.run(keep_outputs=True)
    parallel = experiment.run(n_jobs=2, cache=tmp_path, keep_outputs=True)
    assert serial.table().drop("runtime") == parallel.table().drop("runtime")
    assert serial.outputs == parallel.outputs
    assert any(tmp_path.iterdir())
    local = Experiment(flow, logs=L2, params={"k": [1, 2]}, metrics={"x": lambda g: 1})
    with pytest.warns(UserWarning, match="top level of a module") as caught:
        found = local.run(n_jobs=2)
    assert len(caught) == 1
    assert caught[0].filename == __file__
    assert found.table().drop("runtime") == local.run().table().drop("runtime")


def test_parallel_with_user_functions_in_a_script(tmp_path: Path) -> None:
    script = tmp_path / "study.py"
    script.write_text(
        textwrap.dedent(
            """
            import intarsia as ia
            from intarsia.experiment import Experiment, compare_logs, metric

            @ia.piece
            def keep(log: ia.EventLog, /, *, n: int = 1) -> ia.EventLog:
                return log.head(n)

            def size(log):
                return log.n_events

            def lengths(log):
                return log.case_lengths

            if __name__ == "__main__":
                log = ia.datasets.simple("L4")
                run = Experiment(keep(), logs=log, params={"n": [1, 2, 3]}, metrics=[size]).run(n_jobs=2)
                print(run.table()["size"].tolist())
                both = compare_logs(log, log, metrics=[lengths, metric(size, resamples=20)], n_jobs=2)
                print(both["lengths"].pvalue)
            """
        ),
        encoding="utf-8",
    )
    done = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, encoding="locale", check=True
    )
    assert done.stdout.split("\n")[:2] == ["[3, 6, 9]", "1.0"]


def test_secrets_never_reach_results_or_files(tmp_path: Path) -> None:
    secret = "very-secret-salt"
    experiment = Experiment(
        hashed(salt=secret) | counted_dfg(),
        logs=L2,
        params={"hashed.salt": [secret, "other-secret"], "factor": [1, 2]},
        metrics=[n_edges],
    )
    result = experiment.run(cache=tmp_path)
    column = result.table()["hashed.salt"].tolist()
    assert all(cell.startswith("hash:") for cell in column)
    assert len(set(column)) == 2
    assert "cannot use hash:" in result.errors["error"][0]
    texts = [
        repr(experiment),
        repr(result),
        result.table().to_csv() or "",
        str(pickle.dumps(result)),
    ]
    texts += [str(file.read_bytes()) + file.name for file in tmp_path.iterdir()]
    for text in texts:
        assert "secret" not in text.replace("hashed.salt", "")
    assert experiment.pipeline(result.best("n_edges")).get_params()["hashed.salt"] == secret
    names = ["salt", "prep.salt", "API_KEY", "access_token", "password"]
    assert all(map(is_secret, names))
    assert not any(map(is_secret, ["k", "keep", "monkey", "salt.k", "tokens"]))
    assert shown("salt", None) is None


def test_metric_calling_conventions() -> None:
    @ia.piece
    def fitness(log: ia.EventLog, /, *, model: ia.DFG, scale: float = 1.0) -> float:
        return scale * model.n_cases / log.n_cases

    def keyword(graph: ia.DFG, *, log: ia.EventLog) -> int:
        return log.n_cases

    result = Experiment(
        counted_top(k=1) | counted_dfg(),
        logs=L2,
        metrics={
            "piece": fitness,
            "bound": fitness(scale=2.0),
            "keyword": keyword,
            "numpy": lambda g: np.array(3.0),
            "text": lambda g: "ok",
            "none": lambda g: None,
        },
    ).run()
    row = result.table().row(0)
    share = (L2 | counted_top(k=1)).n_cases / L2.n_cases
    assert (row["piece"], row["bound"], row["keyword"]) == (share, 2 * share, L2.n_cases)
    assert (row["numpy"], row["text"]) == (3.0, "ok")
    assert np.isnan(row["none"])
    with pytest.raises(ia.PieceError, match="not numeric"):
        result.best("text")

    timed = ia.datasets.request_handling()
    logs = Experiment(
        ia.filters.top_variants(),
        logs=timed,
        metrics=[duration(), duration(stat="median"), metric(lambda log: log.n_cases, name="n")],
    ).run()
    row = logs.table().row(0)
    assert row["duration"] == pytest.approx(timed.case_durations().mean())
    assert row["duration (median)"] == np.median(timed.case_durations())
    assert row["n"] == 6
    wrong = Experiment(counted_dfg(), logs=timed, metrics=[duration()]).run()
    assert "needs an EventLog" in wrong.table()["error"][0]


def test_result_views(ss: Any) -> None:
    flow = ia.filters.sample(n=20) | counted_top() | counted_dfg()
    result = Experiment(
        flow,
        logs={
            "L4": ia.datasets.simple("L4"),
            "L5": ia.datasets.simple("L5").sample(20, replace=True, seed=0),
        },
        params={"counted_top.k": [1, 3], "minimum": [0, 4]},
        metrics=[n_edges, coverage],
        repeats=5,
    ).run()
    total = result.aggregate()
    assert total.n_rows == 8
    members = result.table()["n_edges"][:5].astype(float)
    low, high = (
        ss.t.interval(0.95, 4, members.mean(), ss.sem(members))
        if np.ptp(members)
        else (members[0],) * 2
    )
    assert (
        total["n_edges"][0],
        total["n_edges_low"][0],
        total["n_edges_high"][0],
    ) == pytest.approx((members.mean(), low, high))
    assert total["repetitions"].tolist() == [5] * 8
    assert set(total["errors"].tolist()) == {0}
    pivot = result.pivot("counted_top.k", "counted_dfg.minimum", "n_edges")
    assert pivot.columns == ("counted_top.k", "counted_dfg.minimum=0", "counted_dfg.minimum=4")
    t = result.table()
    mask = (t["counted_top.k"] == 3) & (t["counted_dfg.minimum"] == 4)
    assert pivot["counted_dfg.minimum=4"][1] == pytest.approx(t["n_edges"][mask].mean())
    best = result.best("n_edges", maximize=False, log="L4")
    assert best["log"] == "L4"
    assert best["n_edges"] == min(total.filter(total["log"] == "L4")["n_edges"])
    assert result.best("runtime")["runtime"] > 0
    assert pickle.loads(pickle.dumps(result)).table() == t
    for call, message in (
        (lambda: result.best("x"), "no metric 'x'"),
        (lambda: result.best("n_edges", log="zz"), "no configuration"),
        (lambda: result.pivot("x", "log", "n_edges"), "no parameter 'x'"),
    ):
        with pytest.raises(ia.PieceError, match=message):
            call()
    with pytest.raises(ValueError, match="confidence"):
        result.aggregate(confidence=1)


def test_grids_and_construction_errors() -> None:
    several = Experiment(FLOW, logs=L2, params=[{"k": [1, 2]}, {"minimum": [3]}], metrics=n_edges)
    assert several.configs == (
        {"counted_top.k": 1},
        {"counted_top.k": 2},
        {"counted_dfg.minimum": 3},
    )
    assert several.run().table()["counted_dfg.minimum"].tolist() == [None, None, 3]
    assert Experiment(FLOW, logs=L2).run().metrics == ()
    assert "3 configurations × 1 log × 1 repetition" in repr(several)
    pieces = Experiment(
        ia.as_piece(lambda log, *, inner: inner(log), name="outer", inner=None),
        logs=L2,
        params={"inner": [counted_dfg(minimum=1), counted_dfg(minimum=4)]},
        metrics=[n_edges],
    ).run()
    assert pieces.table()["outer.inner"].tolist() == [
        "counted_dfg(minimum=1)",
        "counted_dfg(minimum=4)",
    ]
    bad = [
        (lambda: Experiment(FLOW, logs=L2, params={"nope": [1]}), "nope"),
        (lambda: Experiment(FLOW, logs=L2, params={"counted_top.nope": [1]}), "nope"),
        (lambda: Experiment(FLOW, logs=L2, params={"k": 3}), "list of values"),
        (lambda: Experiment(FLOW, logs=L2, params={"k": []}), "no values"),
        (lambda: Experiment(FLOW, logs=L2, params=[]), "empty list"),
        (lambda: Experiment(FLOW, logs=L2, params={"k": [1], "counted_top.k": [2]}), "twice"),
        (lambda: Experiment(FLOW, logs=L2, metrics={"error": n_edges}), "taken"),
        (lambda: Experiment(FLOW, logs=L2, metrics=[n_edges, n_edges]), "differ"),
        (lambda: Experiment(FLOW, logs=L2, metrics=["duration"]), "function"),
        (lambda: Experiment(FLOW, logs=L2, metrics={"x": 3}), "function"),
        (lambda: Experiment(FLOW, logs=L2, metrics=[variants()]), "distribution"),
        (lambda: Experiment(FLOW, logs={}), "at least one log"),
        (lambda: Experiment(FLOW, logs={"x": 3}), "event logs"),  # type: ignore[dict-item]
        (lambda: Experiment(FLOW, logs=L2, repeats=0), "repeats"),
    ]  # fmt: skip
    for call, message in bad:
        with pytest.raises((ia.IntarsiaError, ValueError), match=message):
            call()


# ---------------------------------------------------------------------- resampling


def test_train_test_split_and_kfold() -> None:
    log = ia.EventLog.from_traces(["ab"] * 11, start="2024-01-01", case_step="1d").take_cases(
        np.random.default_rng(0).permutation(11), reindex=True
    )
    for by in ("random", "time"):
        train, test = train_test_split(log, test=0.3, by=by, seed=1)  # type: ignore[arg-type]
        assert (train.n_cases, test.n_cases) == (8, 3)
        assert sorted([*train.case_ids, *test.case_ids]) == log.case_ids.tolist()
    starts = [part.timestamps[part.offsets[:-1]] for part in (train, test)]
    assert starts[0].max() < starts[1].min()
    assert train_test_split(log, test=0.01, seed=0)[1].n_cases == 1
    folds = kfold(log, k=4, seed=0)
    assert sorted(i for _, test in folds for i in test.case_ids) == log.case_ids.tolist()
    assert all(not set(a.case_ids) & set(b.case_ids) for a, b in folds)
    assert {b.n_cases for _, b in folds} == {2, 3}
    order_only = ia.EventLog.from_text("ab*4")
    with pytest.raises(ia.MissingRoleError):
        train_test_split(order_only, by="time")
    with pytest.raises(ia.EmptyLogError):
        train_test_split(order_only.head(1))
    with pytest.raises(ia.EmptyLogError):
        kfold(order_only, k=5)
    with pytest.raises(ia.OptionError, match="by"):
        train_test_split(order_only, by="x")  # type: ignore[arg-type]
    for call in (
        lambda: train_test_split(order_only, test=1),
        lambda: kfold(order_only, k=1),
        lambda: bootstrap_logs(order_only, n=0),
        lambda: stability(order_only, n=0),
    ):
        with pytest.raises(ValueError, match="must be"):
            call()


def test_bootstrap_logs() -> None:
    first = [s.fingerprint() for s in bootstrap_logs(L2, n=4, seed=1)]
    assert first == [s.fingerprint() for s in bootstrap_logs(L2, n=4, seed=1)]
    assert len(set(first)) == 4


def test_stability_matches_the_binomial_probability() -> None:
    log = ia.EventLog.from_text("abc*97, axc*3")
    found = stability(log, n=2000, seed=0)
    expected = 1 - 0.97**100
    assert found.edge_metrics["stability"]["a", "x"] == pytest.approx(expected, abs=0.02)
    assert found.node_metrics["stability"]["x"] == found.edge_metrics["stability"]["a", "x"]
    assert found.edge_metrics["stability"]["a", "b"] == 1
    flow = counted_top(k=1) | counted_dfg()
    strict = stability(log, discover=flow, n=20, seed=0)
    assert strict.edge_metrics["stability"]["a", "x"] == 0
    assert strict.edge_metrics["in_model"]["a", "x"] == 0
    assert strict.edges == ia.DFG.from_log(log).edges
    custom = stability(log, discover=lambda x: x.variants()["variant"][0],
                       edges=lambda v: itertools.pairwise(v), n=5, seed=0)  # fmt: skip
    assert custom.edge_metrics["stability"] == strict.edge_metrics["stability"]
    with pytest.raises(ia.EmptyLogError):
        stability(log.head(0))
    with pytest.raises(ia.SchemaError, match="lacks"):
        stability(log, discover=lambda x: ia.DFG({("p", "q"): 1}), n=1)


# ---------------------------------------------------------------------- with discovery


def test_grid_and_stability_with_discovery() -> None:
    discover = pytest.importorskip("intarsia.discover")
    flow = ia.filters.top_variants() | discover.inductive()
    result = Experiment(
        flow,
        logs=L2,
        params={"top_variants.k": [2, 5], "inductive.noise": [0, 0.2]},
        metrics={"size": operator.attrgetter("size")},
    ).run()
    for row in result.table().rows():
        tree = L2 | flow.with_params(
            {"top_variants.k": row["top_variants.k"], "inductive.noise": row["inductive.noise"]}
        )
        assert row["size"] == tree.size
        assert row["error"] == ""
    for piece in (discover.inductive(), discover.alpha(), discover.heuristics()):
        found = stability(ia.datasets.simple("L1"), discover=piece, n=10, seed=0)
        assert 0 < max(found.edge_metrics["stability"].values()) <= 1
    with pytest.raises(ia.PieceError, match="edges="):
        stability(L2, discover=lambda log: 3, n=1)


def test_grid_with_conformance_metrics() -> None:
    conform = ia.conform
    flow = ia.filters.top_variants() | ia.discover.inductive()
    experiment = Experiment(
        flow,
        logs=L2,
        params={"top_variants.k": [1, 3, 6], "inductive.noise": [0.0, 0.2]},
        metrics={
            "fitness": conform.fitness,
            "replay": conform.fitness(method="token_replay"),
            "precision": conform.precision,
            "simplicity": conform.simplicity,
            "size": operator.attrgetter("size"),
            "all": conform.quality,
        },
    )
    result = experiment.run()
    assert result.errors.n_rows == 0
    for row in result.table().rows():
        tree = L2 | experiment.pipeline(row["config"])
        assert row["fitness"] == conform.fitness(L2, model=tree)
        assert row["replay"] == conform.fitness(L2, model=tree, method="token_replay")
        assert row["precision"] == float(conform.precision(L2, model=tree))
        assert row["simplicity"] == conform.simplicity(tree)
        assert row["size"] == tree.size
        assert row["all.fitness"] == pytest.approx(row["fitness"])
        assert row["all.precision"] == pytest.approx(row["precision"])
    assert "all.f_score" in result.metrics
    assert "all" not in result.metrics
    # Every variant fits; the most frequent one alone does not.
    assert result.best("fitness")["top_variants.k"] > 1
    by_k = result.pivot("top_variants.k", "inductive.noise", "fitness")["inductive.noise=0.0"]
    assert by_k[0] < by_k[-1] == 1
    assert experiment.run(n_jobs=2).table().drop("runtime") == result.table().drop("runtime")


def test_metrics_with_several_numbers() -> None:
    small = (L2 | counted_top(k=1) | counted_dfg()).n_edges

    def shape(graph: ia.DFG) -> dict[str, int]:
        if graph.n_edges > small:
            raise ValueError("too large")
        return {"nodes": len(graph.activities), "edges": graph.n_edges}

    grid = {"counted_top.k": [1, 5]}
    result = Experiment(FLOW, logs=L2, params=grid, metrics={"shape": shape}).run()
    assert result.metrics == ("shape.nodes", "shape.edges")
    assert result.table()["shape.edges"][0] == small
    assert np.isnan(result.table()["shape.edges"][1])
    assert "too large" in result.table()["error"][1]
    clash = Experiment(
        FLOW, logs=L2, params=grid, metrics={"counted_top": lambda g: {"k": 1}, "n": n_edges}
    ).run()
    assert "exist already" in clash.table()["error"][0]
    assert clash.table()["counted_top.k"].tolist() == [1, 5]
    assert clash.metrics == ("counted_top", "n")


def test_units_of_metrics() -> None:
    log = ia.datasets.request_handling()
    flow = ia.filters.top_variants()
    result = Experiment(flow, logs=log, metrics=[duration(), metric(len, name="n")]).run()
    assert result.units == {"duration": "seconds", "runtime": "seconds"}


def test_options_declared_sensitive_are_hidden(tmp_path: Path) -> None:
    @ia.piece(sensitive=("customer",))
    def only(log: ia.EventLog, /, *, customer: str = "", fail: bool = False) -> ia.EventLog:
        if fail:
            raise ValueError(f"nothing known about {customer}")
        return log

    experiment = Experiment(
        only(customer="ACME"),
        logs=L2,
        params={"customer": ["ACME", "Initech"], "fail": [False, True]},
        metrics={"n": lambda log: log.n_cases},
    )
    result = experiment.run(cache=tmp_path)
    assert all(cell.startswith("hash:") for cell in result.table()["only.customer"])
    assert "nothing known about hash:" in result.errors["error"][0]
    text = repr(experiment) + str(result.table().to_csv()) + str(pickle.dumps(result))
    text += "".join(str(file.read_bytes()) for file in tmp_path.iterdir())
    assert "ACME" not in text
    assert "Initech" not in text
