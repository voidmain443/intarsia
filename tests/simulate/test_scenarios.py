"""Modifiers, scenarios with common random numbers, A/B tests and drift."""

from __future__ import annotations

import copy
import math
import pickle

import numpy as np
import pytest

import intarsia as ia
from intarsia import simulate as sim
from intarsia.models.dfg import END, START


def ns(values: np.ndarray) -> np.ndarray:
    return values.view(np.int64)


def shop() -> sim.Process:
    return sim.Process(
        ia.seq("visit", ia.loop("browse", "add to cart"), ia.xor("checkout", ia.tau())),
        probabilities={"add to cart": 0.4, "checkout": sim.by("device", mobile=0.2, desktop=0.5)},
        durations={"checkout": sim.lognormal("2min", 0.6)},
        waits={"*": sim.exponential("40s")},
        arrivals="200/day",
        attributes={"device": sim.categorical({"mobile": 0.7, "desktop": 0.3})},
        resources={"support": 2},
        performed_by={"checkout": "support"},
        calendar={"checkout": sim.business_hours("00:00", "24:00", days="daily")},
        name="shop",
    )


def conversion(log: ia.EventLog, activity: str = "checkout") -> float:
    return log.filter_events(log.labels == activity).n_cases / log.n_cases


# ---------------------------------------------------------------------- modifiers

MODIFIERS = {
    "with_probability": lambda p: p.with_probability("checkout", 0.9),
    "with_probabilities": lambda p: p.with_probabilities({"add to cart": 0.1, "checkout": 0.3}),
    "with_duration": lambda p: p.with_duration("checkout", sim.constant("1min")),
    "with_duration scale": lambda p: p.with_duration("checkout", scale=0.8),
    "with_duration all": lambda p: p.with_duration("*", scale=2),
    "with_wait": lambda p: p.with_wait("browse", "5min"),
    "with_wait scale": lambda p: p.with_wait("*", scale=0.5),
    "with_arrivals": lambda p: p.with_arrivals("50/day"),
    "with_arrivals scale": lambda p: p.with_arrivals(scale=2),
    "with_resources": lambda p: p.with_resources(support=5),
    "with_performed_by": lambda p: p.with_performed_by({"browse": "support"}),
    "with_attributes": lambda p: p.with_attributes(tier=sim.categorical(["gold", "basic"])),
    "with_calendar": lambda p: p.with_calendar(sim.business_hours()),
    "with_name": lambda p: p.with_name("other"),
    "with_flow": lambda p: p.with_flow(ia.seq("visit", "checkout")),
    "without": lambda p: p.without("add to cart"),
    "insert": lambda p: p.insert("coupon", before="checkout", probability=0.5, duration="10s"),
    "for_segment": lambda p: p.for_segment(device="mobile", probabilities={"checkout": 0.4}),
    "for_segment times": lambda p: p.for_segment(
        device="mobile", scale_durations={"checkout": 0.5}
    ),
    "modified": lambda p: p.modified(scale_durations={"checkout": 0.5}, resources={"support": 1}),
}


@pytest.mark.parametrize("name", sorted(MODIFIERS))
def test_modifiers_never_mutate(name: str) -> None:
    base, twin = shop(), shop()
    frozen = pickle.dumps(base)
    before = base.generate(300, seed=1)
    changed = MODIFIERS[name](base)
    assert isinstance(changed, sim.Process)
    assert changed is not base
    assert changed != base, name
    assert base == twin
    assert pickle.dumps(base) == frozen
    assert base.generate(300, seed=1).equals(before)
    assert changed.generate(300, seed=1).n_cases == 300
    assert copy.deepcopy(changed) == changed


def test_exposed_settings_are_copies() -> None:
    base = shop()
    base.durations["checkout"] = sim.constant("1s")
    base.resources["support"] = 99
    base.attributes.clear()
    assert base == shop()


def test_with_duration_scale() -> None:
    base = shop()
    faster = base.with_duration("checkout", scale=0.8)
    assert faster.durations["checkout"].mean() == pytest.approx(
        0.8 * base.durations["checkout"].mean()
    )
    a, b = base.generate(4000, seed=1), faster.generate(4000, seed=1)
    assert a.to_traces() == b.to_traces()
    at = np.flatnonzero(a.labels == "checkout")
    took_a = ns(a.timestamps)[at] - ns(a.start_timestamps)[at]
    took_b = ns(b.timestamps)[at] - ns(b.start_timestamps)[at]
    np.testing.assert_allclose(took_b, 0.8 * took_a, atol=2)  # the same draws, scaled
    with pytest.raises(ValueError, match="scale= or shift="):
        base.with_duration("checkout")
    later = base.with_duration("checkout", scale=0.5, shift="1min")
    assert later.durations["checkout"].mean() == pytest.approx(
        0.5 * base.durations["checkout"].mean() + 60
    )
    with pytest.raises(ia.ModelError):
        base.with_duration("browse", scale=0.5)  # browse has no duration to scale


def test_without_and_insert() -> None:
    base = sim.Process(
        ia.seq("receive", ia.xor("manual check", "auto check"), "pay"),
        durations={"manual check": "1h"},
        performed_by={"manual check": "clerk"},
    )
    lean = base.without("manual check")
    assert "manual check" not in lean.activities
    assert "manual check" not in lean.durations
    assert "manual check" not in lean.performed_by
    variants = lean.generate(4000, seed=1).to_variants()
    assert set(variants) == {("receive", "pay"), ("receive", "auto check", "pay")}
    assert variants[("receive", "pay")] == pytest.approx(2000, abs=150)  # the choice is unchanged
    with pytest.raises(ia.ModelError, match="no such activity"):
        base.without("nothing")
    with pytest.raises(ia.ModelError):
        sim.Process(ia.seq("a")).without("a")

    more = base.insert("fraud check", after="receive", probability=0.25, duration="5min")
    log = more.generate(8000, seed=1)
    assert conversion(log, "fraud check") == pytest.approx(0.25, abs=0.02)
    assert all(t[1] == "fraud check" for t in log.to_traces() if "fraud check" in t)
    assert more.durations["fraud check"] == sim.constant("5min")
    always = base.insert("log", before="pay")
    assert all(t[-2:] == ("log", "pay") for t in always.generate(100, seed=1).to_traces())
    assert base.insert("archive").generate(5, seed=1).to_traces()[0][-1] == "archive"

    chain = sim.Process(
        sim.Markov({(START, "a"): 1, ("a", "b"): 0.5, ("a", END): 0.5, ("b", END): 1})
    )
    assert set(chain.without("b").generate(200, seed=1).to_variants()) == {("a",)}
    longer = chain.insert("x", after="a", probability=1.0).generate(500, seed=1)
    assert set(longer.to_variants()) == {("a", "x"), ("a", "x", "b")}


def test_for_segment() -> None:
    base = shop().with_resources(support=None)
    special = base.for_segment(
        device="desktop", probabilities={"checkout": 0.9}, scale_durations={"checkout": 0.5}
    )
    a, b = base.generate(30_000, seed=1), special.generate(30_000, seed=1)
    desktop = a.case_attr("device") == "desktop"
    parts_a, parts_b = a.split_by("device"), b.split_by("device")
    assert parts_b["mobile"].equals(parts_a["mobile"])  # the other segment is untouched
    assert conversion(parts_b["desktop"]) == pytest.approx(0.9, abs=0.01)
    assert conversion(parts_a["desktop"]) == pytest.approx(0.5, abs=0.02)
    assert desktop.mean() == pytest.approx(0.3, abs=0.01)
    with pytest.raises(ValueError, match="segment"):
        base.for_segment(probabilities={"checkout": 0.9})


# ---------------------------------------------------------------------- common random numbers


def test_scenarios_share_everything_that_did_not_change() -> None:
    base = shop().with_resources(support=None)
    logs = sim.scenarios(
        base,
        {
            "faster": {"scale_durations": {"checkout": 0.5}},
            "persuasive": {"probabilities": {"checkout": 0.6}},
            "by function": lambda p: p.with_wait("*", scale=2),
            "a process": base.without("add to cart"),
        },
        n_cases=5000,
        seed=3,
    )
    assert list(logs) == ["baseline", "faster", "persuasive", "by function", "a process"]
    baseline = logs["baseline"]
    assert baseline.equals(base.generate(5000, seed=3))
    for name in ("faster", "by function"):
        assert logs[name].to_traces() == baseline.to_traces(), name
        np.testing.assert_array_equal(logs[name].case_attr("device"), baseline.case_attr("device"))
    # only the checkout decision changed: every case keeps its browsing, and nobody who
    # checked out before stops doing so when the probability goes up
    old, new = baseline.to_traces(), logs["persuasive"].to_traces()
    assert all(
        a[: len(a) - (a[-1] == "checkout")] == b[: len(b) - (b[-1] == "checkout")]
        for a, b in zip(old, new, strict=True)
    )
    assert all(b[-1] == "checkout" for a, b in zip(old, new, strict=True) if a[-1] == "checkout")
    assert conversion(logs["persuasive"]) > conversion(baseline) + 0.2
    # every case arrives at the same moment in all scenarios (one of them doubles the
    # wait before the first activity, which moves the first event but not the arrival)
    for name, log in logs.items():
        if name == "by function":
            continue
        np.testing.assert_array_equal(
            log.timestamps[log.offsets[:-1]], baseline.timestamps[baseline.offsets[:-1]]
        )
    assert "baseline" not in sim.scenarios(base, {"x": {}}, n_cases=10, seed=1, baseline=None)
    with pytest.raises(TypeError, match="does not know"):
        sim.scenarios(base, {"x": {"speed": 2}}, n_cases=10, seed=1)


def test_common_random_numbers_reduce_the_noise_of_a_comparison() -> None:
    base = shop().with_resources(support=None)
    better = base.with_wait("*", scale=0.9)

    def mean_duration(process: sim.Process, seed: int) -> float:
        return float(process.generate(2000, seed=seed).case_durations().mean())

    paired = [mean_duration(better, s) - mean_duration(base, s) for s in range(20)]
    independent = [mean_duration(better, 100 + s) - mean_duration(base, s) for s in range(20)]
    assert np.std(paired) < np.std(independent) / 3
    assert max(paired) < 0  # with common random numbers the improvement shows in every run


def test_scenarios_without_a_seed_still_share_one() -> None:
    logs = sim.scenarios(shop(), {"same": {}}, n_cases=200)
    assert logs["same"].equals(logs["baseline"])


# ---------------------------------------------------------------------- A/B tests


def test_ab_test_assigns_at_random_and_contains_the_effect() -> None:
    base = shop().with_resources(support=None).with_probability("checkout", 0.2)
    log = sim.ab_test(base, base.with_probability("checkout", 0.3), n_cases=40_000, seed=1)
    assert log.n_cases == 40_000
    arm = log.case_attr("arm")
    assert set(arm.tolist()) == {"control", "treatment"}
    assert (arm == "treatment").mean() == pytest.approx(0.5, abs=0.01)
    parts = log.split_by("arm")
    assert conversion(parts["control"]) == pytest.approx(0.2, abs=0.012)
    assert conversion(parts["treatment"]) == pytest.approx(0.3, abs=0.012)
    # assignment is independent of the case attributes
    device = log.case_attr("device")
    share = [(device[arm == a] == "mobile").mean() for a in ("control", "treatment")]
    assert share[0] == pytest.approx(share[1], abs=0.02)
    assert log.equals(
        sim.ab_test(base, base.with_probability("checkout", 0.3), n_cases=40_000, seed=1)
    )
    assert not log.equals(
        sim.ab_test(base, base.with_probability("checkout", 0.3), n_cases=40_000, seed=2)
    )


def test_ab_test_with_effects_split_and_more_arms() -> None:
    base = shop().with_resources(support=None).with_probability("checkout", 0.2)
    log = sim.ab_test(
        base, effects={"probabilities": {"checkout": 0.5}}, n_cases=20_000, split=0.2, seed=2,
        arm="variant", names=("A", "B"),
    )  # fmt: skip
    arm = log.case_attr("variant")
    assert (arm == "B").mean() == pytest.approx(0.2, abs=0.01)
    assert conversion(log.split_by("variant")["B"]) == pytest.approx(0.5, abs=0.03)
    assert conversion(log.split_by("variant")["A"]) == pytest.approx(0.2, abs=0.015)

    three = sim.ab_test(
        {"control": base, "red": base.with_probability("checkout", 0.4), "blue": base.with_probability("checkout", 0.6)},
        n_cases=30_000, split=[2, 1, 1], seed=3,
    )  # fmt: skip
    arms = three.case_attr("arm")
    assert [(arms == a).mean() for a in ("control", "red", "blue")] == pytest.approx(
        [0.5, 0.25, 0.25], abs=0.01
    )
    rates = {a: conversion(part) for a, part in three.split_by("arm").items()}
    assert rates == pytest.approx({"control": 0.2, "red": 0.4, "blue": 0.6}, abs=0.02)

    with pytest.raises(ValueError, match="either"):
        sim.ab_test(base, n_cases=10)
    with pytest.raises(ValueError, match="split"):
        sim.ab_test(base, base, n_cases=10, split=1.5)
    with pytest.raises(TypeError):
        sim.ab_test(base, "treatment", n_cases=10)  # type: ignore[arg-type]


def test_ab_test_arms_share_limited_resources() -> None:
    desk = sim.Process(
        ia.seq("register", "review"),
        durations={"review": sim.exponential("20min")},
        arrivals="2/h",
        resources={"clerk": 1},
        performed_by={"review": "clerk"},
    )
    log = sim.ab_test(desk, desk.with_duration("review", scale=0.5), n_cases=20_000, seed=4)
    at = np.flatnonzero(log.labels == "review")
    start, end = ns(log.start_timestamps)[at], ns(log.timestamps)[at]
    order = np.argsort(start, kind="stable")
    assert (start[order][1:] >= end[order][:-1]).all()  # one clerk for both arms
    took = (end - start) / 1e9
    arm = log.case_attr("arm")[log.case_index[at]]
    assert took[arm == "control"].mean() == pytest.approx(1200, rel=0.05)
    assert took[arm == "treatment"].mean() == pytest.approx(600, rel=0.05)


# ---------------------------------------------------------------------- drift


def old_and_new() -> tuple[sim.Process, sim.Process]:
    old = sim.Process(
        ia.seq("a", ia.xor("b", "c")),
        probabilities={"b": 0.9},
        arrivals="10/h",
        waits={"*": "1min"},
    )
    return old, old.with_probability("b", 0.1)


def b_share(log: ia.EventLog) -> np.ndarray:
    has_b = np.zeros(log.n_cases, dtype=bool)
    has_b[log.case_index[log.labels == "b"]] = True
    return has_b


def test_sudden_drift_contains_both_regimes() -> None:
    old, new = old_and_new()
    log = sim.drift(old, new, n_cases=6000, at=0.5, seed=1)
    regime = log.case_attr("regime")
    assert regime[:3000].tolist() == ["before"] * 3000
    assert regime[3000:].tolist() == ["after"] * 3000
    has_b = b_share(log)
    assert has_b[:3000].mean() == pytest.approx(0.9, abs=0.02)
    assert has_b[3000:].mean() == pytest.approx(0.1, abs=0.02)
    first = ns(log.timestamps)[log.offsets[:-1]]
    assert (np.diff(first) >= 0).all()  # cases are numbered in order of arrival
    assert log.equals(sim.drift(old, new, n_cases=6000, at=0.5, seed=1))
    assert "regime" not in sim.drift(old, new, n_cases=100, seed=1, label=None).case_columns


def test_gradual_drift_mixes_the_regimes_inside_the_window() -> None:
    old, _ = old_and_new()
    log = sim.drift(old, {"probabilities": {"b": 0.1}}, n_cases=10_000, at=0.3, window=0.4, seed=2)
    after = log.case_attr("regime") == "after"
    assert not after[:3000].any()
    assert after[7000:].all()
    middle = after[3000:7000]
    assert middle.mean() == pytest.approx(0.5, abs=0.03)
    assert middle[:1000].mean() < 0.25 < 0.75 < middle[-1000:].mean()
    assert b_share(log)[4500:5500].mean() == pytest.approx(0.5, abs=0.06)


def test_drift_at_a_point_in_time() -> None:
    old, new = old_and_new()
    log = sim.drift(old, new, n_cases=5000, start="2024-01-01", at="2024-01-08", seed=3)
    first = log.timestamps[log.offsets[:-1]]
    after = log.case_attr("regime") == "after"
    np.testing.assert_array_equal(after, first >= np.datetime64("2024-01-08"))
    assert 0.6 < after.mean() < 0.72  # 10 an hour: about 1680 of the 5000 cases in week one
    slow = sim.drift(
        old, new, n_cases=5000, start="2024-01-01", at="2024-01-08", window="7d", seed=3
    )
    mixed = slow.case_attr("regime") == "after"
    week_two = (first >= np.datetime64("2024-01-08")) & (first < np.datetime64("2024-01-15"))
    assert 0.3 < mixed[week_two].mean() < 0.7
    with pytest.raises(ValueError, match="share"):
        sim.drift(old, new, n_cases=10, at=1.5)
    with pytest.raises(ValueError, match="arrive over time"):
        sim.drift(sim.Process(ia.seq("a")), sim.Process(ia.seq("b")), n_cases=10, at="2024-01-08")
    assert math.isclose(sim.drift(old, new, n_cases=1000, seed=1).n_cases, 1000)


def test_changing_one_branch_rebalances_the_others() -> None:
    choice = ia.xor("a", "b", "c")
    base = sim.Process(ia.seq("s", choice), probabilities={choice: [0.5, 0.3, 0.2]})

    def shares(process: sim.Process) -> list[float]:
        return process.choices()["probability"].tolist()

    assert shares(base.with_probability("a", 0.8)) == pytest.approx([0.8, 0.12, 0.08])
    assert shares(base.with_probabilities({"a": 0.1, "b": 0.1})) == pytest.approx([0.1, 0.1, 0.8])
    assert shares(base.with_probability("a", 1.0)) == [1.0, 0.0, 0.0]
    assert shares(base) == [0.5, 0.3, 0.2]
    log = base.with_probability("a", 0.8).generate(20_000, seed=1)
    assert (log.labels == "b").sum() / 20_000 == pytest.approx(0.12, abs=0.01)
    # a fitted tree has a number on every branch, and can still be changed one at a time
    twin = sim.fit(ia.datasets.order_to_cash(), flow="tree")
    fewer = twin.with_probability("send reminder", 0.05)
    assert (fewer.generate(20_000, seed=1).labels == "send reminder").sum() < 1000
    with pytest.raises(ia.ModelError, match="add up to 1.3, more than 1"):
        sim.Process(ia.seq("s", choice), probabilities={"a": 0.7, "b": 0.6})
    with pytest.raises(ia.ModelError, match="must add up to 1, got 0.9"):
        sim.Process(ia.seq("s", choice), probabilities={choice: [0.5, 0.3, 0.1]})
    with pytest.raises(ia.ModelError, match="never end"):
        sim.Process(ia.loop("a", "b", "c"), probabilities={"b": 0.6, "c": 0.5})


# ---------------------------------------------------------------------- what-ifs on a fitted twin


def tickets_twin() -> tuple[ia.EventLog, sim.Process]:
    real = ia.datasets.support_tickets(n_cases=2000)
    return real, sim.fit(real)


def test_an_activity_name_addresses_every_transition_into_it() -> None:
    _, twin = tickets_twin()
    into = [k for k in twin.waits if k[1] == "investigate"]
    assert len(into) == 4  # the default twin keeps its waits per transition
    sooner = twin.with_wait("investigate", scale=0.5)
    for key in into:
        assert sooner.waits[key].mean() == pytest.approx(0.5 * twin.waits[key].mean())
    later = twin.with_wait("investigate", shift="1h")
    for key in into:
        assert later.waits[key].mean() == pytest.approx(twin.waits[key].mean() + 3600)
    fixed = twin.with_wait("investigate", "10min")
    assert fixed.waits["investigate"] == sim.constant("10min")
    assert not [k for k in fixed.waits if isinstance(k, tuple) and k[1] == "investigate"]
    assert twin.modified(waits={"investigate": "10min"}) == fixed
    assert twin.modified(scale_waits={"investigate": 0.5}) == sooner
    one = twin.with_wait(("escalate", "investigate"), scale=0.5)  # a single transition
    assert (
        one.waits["escalate", "investigate"].mean() < twin.waits["escalate", "investigate"].mean()
    )
    assert one.waits["assign agent", "investigate"] == twin.waits["assign agent", "investigate"]
    assert len([k for k in twin.waits if k[1] == "investigate"]) == 4  # the twin is untouched
    with pytest.raises(ia.ModelError, match=r"has no wait to change.*with_wait\('open ticket'"):
        twin.with_wait("open ticket", scale=0.5)

    a = twin.generate(2000, seed=1)
    b = sooner.generate(2000, seed=1)
    assert a.to_traces() == b.to_traces()  # the same paths, other times
    assert b.case_durations().mean() < a.case_durations().mean()
    at = np.flatnonzero(a.labels == "investigate")
    gap_a = ns(a.start_timestamps)[at] - ns(a.timestamps)[at - 1]
    gap_b = ns(b.start_timestamps)[at] - ns(b.timestamps)[at - 1]
    np.testing.assert_allclose(gap_b, 0.5 * gap_a, atol=2)  # the same draws, halved


def test_removing_and_scaling_an_activity_on_a_markov_twin_keeps_the_other_cases() -> None:
    _, twin = tickets_twin()
    before = twin.generate(4000, seed=1).to_traces()

    never = twin.with_probability("reopen ticket", 0.0)
    assert "reopen ticket" not in never.activities
    rows = never.flow.probabilities()
    assert rows["resolve ticket", "close ticket"] == pytest.approx(1.0)
    after = never.generate(4000, seed=1).to_traces()
    assert not any("reopen ticket" in t for t in after)
    reopened = ["reopen ticket" in t for t in before]
    assert 100 < sum(reopened) < 800
    # every case that was not reopened is exactly what it was
    assert all(a == b for a, b, hit in zip(before, after, reopened, strict=True) if not hit)
    # and the others are the same up to the step that is no longer possible
    for a, b, hit in zip(before, after, reopened, strict=True):
        if hit:
            cut = a.index("reopen ticket")
            assert b[:cut] == a[:cut]
            assert b[cut] == "close ticket"

    half = twin.with_probability("escalate", scale=0.5)
    old, new = twin.flow.probabilities(), half.flow.probabilities()
    assert new["investigate", "escalate"] == pytest.approx(0.5 * old["investigate", "escalate"])
    others = [k for k in old if k[0] == "investigate" and k[1] != "escalate"]
    ratio = {new[k] / old[k] for k in others}
    assert max(ratio) == pytest.approx(min(ratio))  # the rest keeps its proportions
    assert sum(new[k] for k in new if k[0] == "investigate") == pytest.approx(1.0)
    halved = half.generate(4000, seed=1).to_traces()
    escalated = ["escalate" in t for t in before]
    assert all(a == b for a, b, hit in zip(before, halved, escalated, strict=True) if not hit)
    assert sum("escalate" in t for t in halved) == pytest.approx(0.5 * sum(escalated), rel=0.2)
    by_key = twin.with_probability(("investigate", "escalate"), scale=0.5)
    assert by_key.flow.probabilities() == pytest.approx(new)
    more = twin.with_probability("escalate", scale=2).generate(4000, seed=1).to_traces()
    assert all("escalate" in b for b, hit in zip(more, escalated, strict=True) if hit)
    assert sum("escalate" in t for t in more) > 1.5 * sum(escalated)


def test_an_ambiguous_probability_says_what_to_write() -> None:
    _, twin = tickets_twin()
    with pytest.raises(ia.ModelError) as info:
        twin.with_probability("investigate", 0.3)
    message = str(info.value)
    assert "with_probability(('assign agent', 'investigate'), 0.3)" in message
    assert "scale=" in message
    assert "flow='tree'" in message
    # the transition it names is a real one
    assert twin.with_probability(("resolve ticket", "reopen ticket"), 0.3) != twin
    # one transition into the activity: an absolute probability is unambiguous
    assert twin.with_probability("reopen ticket", 0.3) == twin.with_probability(
        ("resolve ticket", "reopen ticket"), 0.3
    )
    with pytest.raises(ia.ModelError, match="not an activity"):
        twin.with_probability("nothing", 0.0)
    with pytest.raises(ia.ModelError, match="only transition"):
        twin.with_probability("open ticket", 0.0)
    with pytest.raises(ValueError, match="either"):
        twin.with_probability("escalate")
    with pytest.raises(ia.ModelError, match="tree give the new probability"):
        shop().with_probability("checkout", scale=0.5)


def test_markov_changes_are_coupled() -> None:
    chain = sim.Markov(
        {(sim.START, "s"): 1, ("s", "a"): 0.1, ("s", "b"): 0.5, ("s", "c"): 0.2, ("s", "d"): 0.2}
        | {(x, sim.END): 1 for x in "abcd"}
    )
    before = [t[1] for t in sim.play_out(chain, n_cases=20_000, seed=1).to_traces()]
    for changed, loser in (
        (chain.with_activity("b", probability=0.0), "b"),
        (chain.with_activity("b", scale=0.5), "b"),
        (chain.with_probability("s", "c", 0.05), "c"),
    ):
        after = [t[1] for t in sim.play_out(changed, n_cases=20_000, seed=1).to_traces()]
        moved = {x for x, y in zip(before, after, strict=True) if x != y}
        assert moved == {loser}  # only cases of the target that lost probability move
        shares = {x: after.count(x) / 20_000 for x in "abcd"}
        truth = changed.probabilities()
        for x in "abcd":
            assert shares[x] == pytest.approx(truth.get(("s", x), 0.0), abs=0.012)
    raised = chain.with_probability("s", "a", 0.6)
    after = [t[1] for t in sim.play_out(raised, n_cases=20_000, seed=1).to_traces()]
    assert all(y == "a" for x, y in zip(before, after, strict=True) if x != y)  # all move to a
    assert pickle.loads(pickle.dumps(raised)) == raised
    assert raised != chain.with_probability("s", "a", 0.6).with_probability("s", "b", 0.2)
    same = sim.play_out(pickle.loads(pickle.dumps(raised)), n_cases=500, seed=3)
    assert same.equals(sim.play_out(raised, n_cases=500, seed=3))


def test_a_twin_starts_where_its_log_started() -> None:
    real, twin = tickets_twin()
    first = real.time_range[0]
    assert twin.start == first
    log = twin.generate(500, seed=1)
    assert abs(log.time_range[0] - first) < np.timedelta64(1, "h")
    for scenario in sim.scenarios(
        twin, {"x": {"scale_waits": {"close ticket": 0.5}}}, n_cases=300, seed=1
    ).values():
        assert abs(scenario.time_range[0] - first) < np.timedelta64(1, "h")
    ab = sim.ab_test(twin, twin.with_wait("close ticket", scale=0.5), n_cases=300, seed=1)
    assert abs(ab.time_range[0] - first) < np.timedelta64(1, "h")
    assert str(twin.generate(10, seed=1, start="2030-05-01").time_range[0])[:10] == "2030-05-01"
    assert twin.with_wait("close ticket", scale=0.5).start == first  # modifiers keep it
    assert pickle.loads(pickle.dumps(twin)).start == first
    # written by hand: the old default, unless the process says otherwise
    assert shop().start is None
    assert str(shop().generate(10, seed=1).time_range[0])[:10] == "2024-01-01"
    moved = shop().modified(start="2031-01-01")
    assert str(moved.generate(10, seed=1).time_range[0])[:10] == "2031-01-01"
    hand = sim.Process(ia.seq("a", "b"), waits={"b": "1h"}, start="2029-02-03")
    assert str(hand.generate(n_cases=3, seed=1).time_range[0])[:10] == "2029-02-03"
    assert sim.fit(ia.datasets.simple("L1")).start is None  # an order-only log has no start


def test_generate_takes_n_cases_by_position_or_keyword() -> None:
    process = sim.Process(ia.seq("a", "b"))
    assert process.generate(7, seed=1).equals(process.generate(n_cases=7, seed=1))
    assert process.generate(n_cases=7, seed=1).n_cases == 7
