"""Built-in toy logs."""

from __future__ import annotations

import numpy as np
import pytest

import intarsia as ia
from intarsia.datasets import SIMPLE_LOGS, request_handling, simple

EXPECTED = {
    "L1": {"abcd": 3, "acbd": 2, "aed": 1},
    "L2": {"abcd": 3, "acbd": 4, "abcefbcd": 2, "abcefcbd": 1, "acbefbcd": 2, "acbefbcefcbd": 1},
    "L3": {"abcdefbdceg": 1, "abdceg": 2, "abcdefbcdefbdceg": 1},
    "L4": {"acd": 45, "bcd": 42, "ace": 38, "bce": 22},
    "L5": {"abef": 2, "abecdbf": 3, "abcedbf": 2, "abcdebf": 4, "aebcdbf": 3},
}


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_simple_logs(name: str) -> None:
    log = simple(name)
    expected = {tuple(variant): count for variant, count in EXPECTED[name].items()}
    assert log.to_variants() == dict(sorted(expected.items(), key=lambda kv: (-kv[1], kv[0])))
    assert log.n_cases == sum(expected.values())
    assert log.n_events == sum(len(v) * c for v, c in expected.items())
    assert not log.has_timestamps
    assert simple(name.lower()) == log
    assert simple(name) is not log  # a fresh, equal log every time


def test_simple_defaults_and_errors() -> None:
    assert simple() == simple("L1")
    assert sorted(SIMPLE_LOGS) == sorted(EXPECTED)
    assert (simple("L4").n_cases, simple("L2").n_cases, simple("L5").n_cases) == (147, 13, 14)
    with pytest.raises(
        ia.IntarsiaError, match="unknown toy log 'L9'; available: L1, L2, L3, L4, L5"
    ):
        simple("L9")


def test_request_handling() -> None:
    log = request_handling()
    assert (log.n_cases, log.n_events) == (6, 42)
    assert log.activities == (
        "check ticket", "decide", "examine casually", "examine thoroughly", "pay compensation",
        "register request", "reinitiate request", "reject request",
    )  # fmt: skip
    assert log.roles == ia.Roles("case_id", "activity", "timestamp", None, "resource")
    assert log.columns == ("case_id", "activity", "timestamp", "resource", "cost")
    assert log.case_columns == ("channel", "tier")
    assert log.case_ids.tolist() == [1, 2, 3, 4, 5, 6]
    assert log.case_lengths.tolist() == [5, 5, 9, 5, 13, 5]
    assert log["cost"].dtype.kind == "i"
    assert all(t[0] == "register request" for t in log.to_traces())
    assert {t[-1] for t in log.to_traces()} == {"pay compensation", "reject request"}
    assert all(t.count("decide") == t.count("reinitiate request") + 1 for t in log.to_traces())
    # the written order is the time order: nothing had to be re-sorted
    assert (
        np.diff(log.timestamps)[log.case_index[1:] == log.case_index[:-1]] > np.timedelta64(0, "ns")
    ).all()
    assert (log.case_durations() > 0).all()
    assert request_handling() == log
    dfg = ia.DFG.from_log(log)
    assert dict(dfg.start_activities) == {"register request": 6}
    assert "mean_duration" in dfg.edge_metrics


# ---------------------------------------------------------------------- generated logs

GENERATED = ["order_to_cash", "purchase_to_pay", "loan_application", "support_tickets", "web_shop"]


@pytest.mark.parametrize("name", [*GENERATED, "ab_test_example"])
def test_generated_logs_are_valid_reproducible_and_fast(name: str) -> None:
    import time

    make = getattr(ia.datasets, name)
    started = time.perf_counter()
    log = make()
    assert time.perf_counter() - started < 1.0
    assert log.equals(make())  # the default seed gives the same log every time
    assert log.fingerprint() == make(seed=0).fingerprint()
    assert not log.equals(make(seed=1))
    small = make(n_cases=50, seed=3)
    assert small.n_cases == 50
    assert small.equals(make(n_cases=50, seed=3))
    assert log.has_timestamps
    same = log.case_index[1:] == log.case_index[:-1]
    assert (np.diff(log.timestamps.view(np.int64))[same] >= 0).all()
    if log.has_start_timestamps:
        assert (log.start_timestamps <= log.timestamps).all()
    assert all(label.isascii() and label == label.lower() for label in log.activities)
    assert 5 <= log.n_activities <= 12
    assert len(log.case_columns) >= 2


def test_dataset_processes_are_the_ground_truth() -> None:
    for name in GENERATED:
        process = ia.datasets.process(name)
        default = getattr(ia.datasets, name)()
        assert set(default.activities) <= set(process.activities)
        start = str(default.time_range[0])[:10]
        assert process.generate(default.n_cases, start=start, seed=0).n_events == default.n_events
    assert ia.datasets.process("web_shop") == ia.datasets.process("web_shop")
    with pytest.raises(
        ia.IntarsiaError, match="unknown dataset process 'nope'; available: order_to_cash"
    ):
        ia.datasets.process("nope")


def test_dataset_features() -> None:
    orders = ia.datasets.order_to_cash()
    assert {"finance", "warehouse"} == set(orders.resources.tolist()) - {None}
    assert orders.case_attr("order_value").dtype.kind == "f"
    rejected = np.zeros(orders.n_cases, dtype=bool)
    rejected[orders.case_index[orders.labels == "reject order"]] = True
    new = orders.case_attr("customer") == "new"
    assert rejected[new].mean() > 2 * rejected[~new].mean()  # 15% against 3%
    traces = orders.to_traces()
    both = [t for t in traces if "pick items" in t]
    assert {t.index("send invoice") < t.index("pick items") for t in both} == {True, False}

    loans = ia.datasets.loan_application()
    people = set(loans.resources.tolist()) - {None}
    assert people == {
        "clerk-1",
        "clerk-2",
        "clerk-3",
        "analyst-1",
        "analyst-2",
        "analyst-3",
        "analyst-4",
    }
    risk = np.flatnonzero(loans.labels == "assess risk")
    waited = loans.start_timestamps[risk] - loans.timestamps[risk - 1]
    assert (waited > np.timedelta64(0, "ns")).mean() > 0.3  # people queue for the analysts

    tickets = ia.datasets.support_tickets()
    assert tickets.case_lengths.max() > 12  # rework: some tickets go around many times
    assert set(tickets.to_traces()[0][:3]) == {"open ticket", "assign agent", "investigate"}

    shop = ia.datasets.web_shop()
    assert not shop.has_start_timestamps
    assert all(t[0] == "visit" for t in shop.to_traces())


def conversion_and_checkout_time(log: ia.EventLog) -> tuple[float, float]:
    bought = np.flatnonzero(log.labels == "purchase")
    begun = np.flatnonzero(log.labels == "start checkout")
    begin_of = np.full(log.n_cases, -1)
    begin_of[log.case_index[begun]] = begun
    took = log.timestamps[bought] - log.timestamps[begin_of[log.case_index[bought]]]
    return bought.size / log.n_cases, float(took.mean() / np.timedelta64(1, "s"))


def test_ab_test_example_contains_its_documented_effect() -> None:
    effects = ia.datasets.AB_TEST_EFFECTS
    assert set(effects) == {"conversion", "checkout_time"}
    for effect in effects.values():
        assert effect["difference"] == pytest.approx(effect["treatment"] - effect["control"])
        assert effect["relative"] == pytest.approx(effect["difference"] / effect["control"])
    with pytest.raises(TypeError):
        effects["conversion"]["control"] = 0.5  # type: ignore[index]

    # the documented numbers follow from the processes behind the two arms
    for arm in ("control", "treatment"):
        process = ia.datasets.process(f"ab_test_{arm}")
        rows = {r["branch"]: r["probability"] for r in process.choices().to_records()}
        cart = 0.6 * 0.30 + 0.4 * 0.40  # 60% mobile
        checkout = next(v for k, v in rows.items() if k.startswith("->('start checkout'"))
        assert cart * checkout * rows["'purchase'"] == pytest.approx(effects["conversion"][arm])
        expected = process.waits["enter payment"].mean() + process.waits["purchase"].mean()
        assert expected == pytest.approx(effects["checkout_time"][arm])

    # and a large sample shows them
    log = ia.datasets.ab_test_example(n_cases=400_000, seed=1)
    assert log.case_columns == ("device", "source", "arm")
    arms = log.split_by("arm")
    assert list(arms) == ["control", "treatment"]
    assert arms["treatment"].n_cases / log.n_cases == pytest.approx(0.5, abs=0.005)
    measured = {arm: conversion_and_checkout_time(part) for arm, part in arms.items()}
    for arm in ("control", "treatment"):
        assert measured[arm][0] == pytest.approx(effects["conversion"][arm], abs=0.003)
        assert measured[arm][1] == pytest.approx(effects["checkout_time"][arm], rel=0.02)
    difference = measured["treatment"][0] - measured["control"][0]
    assert difference == pytest.approx(effects["conversion"]["difference"], abs=0.004)

    # the default log is large enough for the effect to be significant
    default = ia.datasets.ab_test_example().split_by("arm")
    p = {arm: conversion_and_checkout_time(part)[0] for arm, part in default.items()}
    n = {arm: part.n_cases for arm, part in default.items()}
    error = np.sqrt(sum(p[a] * (1 - p[a]) / n[a] for a in p))
    assert (p["treatment"] - p["control"]) / error > 3
    # everything but the checkout is the same in both arms
    for part in default.values():
        assert (part.case_attr("device") == "mobile").mean() == pytest.approx(0.6, abs=0.02)


def test_completion_shows_the_datasets_only() -> None:
    names = dir(ia.datasets)
    assert names == sorted(names) or set(names) == set(ia.datasets.__all__)
    assert set(names) == {
        "AB_TEST_EFFECTS", "ab_test_example", "loan_application", "order_to_cash",
        "purchase_to_pay", "request_handling", "simple", "support_tickets", "web_shop",
    }  # fmt: skip
    assert callable(ia.datasets.process)  # still there by name, like SIMPLE_LOGS
    assert set(dir(ia.simulate)) == set(ia.simulate.__all__)
    assert not [name for name in dir(ia.simulate) if name.startswith("_")]
