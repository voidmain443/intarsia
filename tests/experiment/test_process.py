"""The difference map against per-case brute force."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pytest

import intarsia as ia
from intarsia.experiment import compare_process, process_differences, stats


def random_log(n: int, seed: int, *, stay: float = 0.4, slow: float = 1.0) -> ia.EventLog:
    """Loops between a, b and c with case-specific tendencies, ended by d."""
    rng = np.random.default_rng(seed)
    traces, times = [], []
    for _i in range(n):
        own = np.clip(rng.normal(stay, 0.15), 0.05, 0.9)
        trace = ["a"]
        while rng.random() < 0.75:
            trace.append("a" if rng.random() < own else str(rng.choice(["b", "c"])))
        trace.append("d")
        pace = rng.lognormal(3, 0.7) * slow
        gaps = np.concatenate(([0], rng.exponential(pace, len(trace) - 1)))
        traces.append(trace)
        times.append(np.datetime64("2024-01-01", "ns") + (np.cumsum(gaps) * 1e9).astype("m8[ns]"))
    lengths = [len(t) for t in traces]
    return ia.EventLog.from_columns(
        {
            "case_id": np.repeat(np.arange(n), lengths),
            "activity": [x for t in traces for x in t],
            "timestamp": np.concatenate(times),
        }
    )


@pytest.fixture(scope="module")
def pair() -> tuple[ia.EventLog, ia.EventLog]:
    return random_log(150, 1), random_log(200, 2, stay=0.6, slow=1.4)


def test_layers_equal_the_separate_graphs(pair: tuple[ia.EventLog, ia.EventLog]) -> None:
    diff = compare_process(list(pair))
    graphs = [ia.DFG.from_log(log) for log in pair]
    edges, nodes = diff.edge_metrics, diff.node_metrics
    for side, g, log in zip("ab", graphs, pair, strict=True):
        assert {e: v for e, v in edges[f"frequency_{side}"].items() if v} == dict(g.edges)
        chances = g.probabilities()
        for e, p in edges[f"probability_{side}"].items():
            assert p == pytest.approx(chances.get(e, 0))
        for name in ("mean_duration", "median_duration"):
            assert dict(edges[f"{name}_{side}"]) == dict(g.edge_metrics[name])
        traces = log.to_traces()
        for e in diff.edges:
            share = np.mean([e in itertools.pairwise(t) for t in traces])
            assert edges[f"case_share_{side}"][e] == pytest.approx(share)
        for v in diff.activities:
            assert nodes[f"case_share_{side}"][v] == pytest.approx(
                np.mean([v in t for t in traces])
            )
            assert nodes[f"per_case_{side}"][v] == pytest.approx(
                np.mean([t.count(v) for t in traces])
            )
            assert nodes[f"end_share_{side}"][v] == g.end_activities.get(v, 0) / g.n_cases
    assert diff.n_cases == 350
    assert diff.edges["a", "b"] == sum(g.edges["a", "b"] for g in graphs)
    for name in ("frequency", "probability", "mean_duration"):
        e = ("a", "b")
        gap = edges[f"{name}_b"][e] - edges[f"{name}_a"][e]
        assert edges[f"{name}_delta"][e] == pytest.approx(gap)


def test_pvalues_equal_per_case_formulas(ss: Any, pair: tuple[ia.EventLog, ia.EventLog]) -> None:
    edges = compare_process(list(pair)).edge_metrics
    nodes = compare_process(list(pair)).node_metrics
    e = ("a", "a")
    hits = [sum(e in itertools.pairwise(t) for t in log.to_traces()) for log in pair]
    assert edges["case_share_pvalue"][e] == pytest.approx(
        stats.two_proportions(hits[0], 150, hits[1], 200).pvalue
    )
    counts = [[t.count("b") for t in log.to_traces()] for log in pair]
    assert nodes["per_case_pvalue"]["b"] == pytest.approx(
        ss.ttest_ind(counts[1], counts[0], equal_var=False).pvalue
    )
    # Transition probability: the score test on per-case residuals.
    x = [np.array([list(itertools.pairwise(t)).count(e) for t in log.to_traces()]) for log in pair]
    y = [np.array([t.count("a") for t in log.to_traces()]) for log in pair]
    p = (x[0].sum() + x[1].sum()) / (y[0].sum() + y[1].sum())
    residual = np.concatenate([x[0] - p * y[0], x[1] - p * y[1]])
    spread = np.mean(residual**2) * (150 / y[0].sum() ** 2 + 200 / y[1].sum() ** 2)
    z = (x[1].sum() / y[1].sum() - x[0].sum() / y[0].sum()) / math.sqrt(spread)
    assert edges["probability_pvalue"][e] == pytest.approx(2 * ss.norm.sf(abs(z)))
    # Mean duration: linearized residuals per case, Welch degrees of freedom.
    parts = []
    for log in pair:
        rows = []
        for t in log:
            gaps = np.diff(t.timestamps) / np.timedelta64(1, "ns") / 1e9
            mine = [g for g, q in zip(gaps, itertools.pairwise(t), strict=True) if q == e]
            if mine:
                rows.append((sum(mine), len(mine)))
        d, k = np.array(rows).T
        mean, m = d.sum() / k.sum(), len(rows)
        parts.append((mean, ((d - mean * k) ** 2).sum() / k.sum() ** 2 * m / (m - 1), m))
    (m_a, v_a, n_a), (m_b, v_b, n_b) = parts
    df = (v_a + v_b) ** 2 / (v_a**2 / (n_a - 1) + v_b**2 / (n_b - 1))
    expected = 2 * ss.t.sf(abs(m_b - m_a) / math.sqrt(v_a + v_b), df)
    assert edges["mean_duration_pvalue"][e] == pytest.approx(expected)


def test_one_visit_per_case_is_the_two_proportion_test() -> None:
    a, b = ia.EventLog.from_text("abd*80, acd*20"), ia.EventLog.from_text("abd*50, acd*50")
    edges = compare_process([a, b]).edge_metrics
    expected = stats.two_proportions(20, 100, 50, 100).pvalue
    assert edges["probability_pvalue"]["a", "c"] == pytest.approx(expected)
    assert "mean_duration_a" not in edges  # order-only logs have no times
    assert edges["significant"]["a", "c"] == 1


def test_adjustment_is_over_all_edge_tests(pair: tuple[ia.EventLog, ia.EventLog]) -> None:
    diff = compare_process(list(pair), correction="holm")
    tests = ("case_share", "probability", "mean_duration")
    keys = [(t, e) for t in tests for e in diff.edge_metrics[f"{t}_pvalue"]]
    raw = [diff.edge_metrics[f"{t}_pvalue"][e] for t, e in keys]
    adjusted = [diff.edge_metrics[f"{t}_p_adjusted"][e] for t, e in keys]
    np.testing.assert_allclose(adjusted, stats.holm(raw).adjusted)
    winners = {e for (_, e), q in zip(keys, adjusted, strict=True) if q < 0.05}
    assert {e for e, v in diff.edge_metrics["significant"].items() if v} == winners


def test_disjoint_and_tiny_logs_do_not_claim_too_much() -> None:
    diff = compare_process([ia.EventLog.from_text("ab*2"), ia.EventLog.from_text("cd*2")])
    assert diff.edge_metrics["probability_a"] == {("a", "b"): 1}
    assert ("a", "b") not in diff.edge_metrics["probability_delta"]
    assert not any(diff.edge_metrics["significant"].values())
    assert not any(diff.node_metrics["significant"].values())
    table = process_differences(diff, metric="probability")
    assert np.isnan(table["delta"]).all()
    single = compare_process([ia.EventLog.from_text("a"), ia.EventLog.from_text("a")])
    assert single.n_edges == 0
    assert process_differences(single).n_rows == 0
    same = ia.EventLog.from_text("ab*50")
    assert set(compare_process([same, same]).edge_metrics["case_share_pvalue"].values()) == {1.0}


def test_difference_table(pair: tuple[ia.EventLog, ia.EventLog]) -> None:
    diff = compare_process({"old": pair[0], "new": pair[1]}, control="old")
    table = process_differences(diff, metric="mean_duration")
    known = table["delta"][~np.isnan(table["delta"])]
    assert (np.diff(np.abs(known)) <= 1e-12).all()
    assert table["significant"].tolist() == (table["p_adjusted"] < 0.05).tolist()
    nodes = process_differences(diff, of="activities", metric="per_case")
    assert nodes.columns[0] == "activity"
    assert nodes.n_rows == 4
    for bad in ({"of": "x"}, {"metric": "x"}, {"of": "activities", "metric": "probability"}):
        with pytest.raises(ia.OptionError, match="must be"):
            process_differences(diff, **bad)  # type: ignore[arg-type]
    with pytest.raises(ia.PieceError, match="compare_process"):
        process_differences(ia.DFG.from_log(pair[0]))


def test_arguments(pair: tuple[ia.EventLog, ia.EventLog]) -> None:
    with pytest.raises(ia.SchemaError, match="exactly two"):
        compare_process([*pair, pair[0]])
    with pytest.raises(ValueError, match="min_cases"):
        compare_process(list(pair), min_cases=0)
    both = ia.concat(pair, keys=["A", "B"], key_name="arm")
    one, two = both | compare_process(), compare_process(list(pair))
    assert one.to_table().equals(two.to_table(), rtol=1e-9)
    assert one.node_table().equals(two.node_table(), rtol=1e-9)
    assert ia.DFG.from_dict(compare_process(list(pair)).to_dict()) == compare_process(list(pair))


def test_table_names_its_measure_and_unit(pair: tuple[ia.EventLog, ia.EventLog]) -> None:
    diff = compare_process(list(pair))
    units = {"case_share": "share", "probability": "share", "mean_duration": "seconds"}
    for measure, unit in units.items():
        table = process_differences(diff, metric=measure)
        assert table.columns[:4] == ("source", "target", "metric", "unit")
        assert set(table["metric"]) == {measure}
        assert set(table["unit"]) == {unit}
    nodes = process_differences(diff, of="activities", metric="per_case")
    assert set(nodes["unit"]) == {"count"}
    assert table.row_units["delta"].difference
    assert list(table.meta["arms"]) == ["A", "B"]
