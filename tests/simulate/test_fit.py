"""fit learns a simulator that reproduces the log; evaluate measures how well."""

from __future__ import annotations

import numpy as np
import pytest

import intarsia as ia
from intarsia import simulate as sim


def distances(real: ia.EventLog, simulated: ia.EventLog) -> dict[str, float]:
    table = sim.evaluate(real, simulated)
    return dict(zip(table["metric"].tolist(), table["distance"].tolist(), strict=True))


# ---------------------------------------------------------------------- evaluate


def test_evaluate_is_zero_for_identical_logs_and_one_for_disjoint_ones() -> None:
    log = ia.datasets.order_to_cash(n_cases=300)
    same = sim.evaluate(log, log)
    assert same.columns == ("metric", "distance", "summary", "real", "simulated", "unit")
    assert same["unit"].tolist() == ["count"] * 4 + ["seconds"] * 2 + ["share"] * 2
    assert same["real"].dtype == np.float64  # numbers, whatever the display says
    shown = dict(zip(same["metric"].tolist(), repr(same).splitlines()[1:], strict=False))
    assert "%" in shown["arrival_weekday"]
    assert "%" in shown["arrival_hour"]
    assert "d " in shown["case_duration"]
    # the shares are what they say: recomputed from the case starts
    starts = np.minimum.reduceat(log.start_timestamps, log.offsets[:-1])
    value = dict(zip(same["metric"].tolist(), same["real"].tolist(), strict=True))
    weekday = (starts.astype("datetime64[D]").astype(np.int64) + 3) % 7  # 0 is Monday
    assert value["arrival_weekday"] == pytest.approx(float((weekday >= 5).mean()))
    hour = starts.astype("datetime64[h]").astype(np.int64) % 24
    assert value["arrival_hour"] == pytest.approx(float(((hour >= 9) & (hour < 17)).mean()))

    assert same["metric"].tolist() == [
        "variants", "directly_follows", "activities", "case_length",
        "case_duration", "interarrival", "arrival_hour", "arrival_weekday",
    ]  # fmt: skip
    assert same["distance"].tolist() == [0.0] * 8
    np.testing.assert_array_equal(same["real"], same["simulated"])
    a = ia.EventLog.from_text("abc*10", start="2024-01-01")
    b = ia.EventLog.from_text("xy*10", start="2024-01-01")
    far = distances(a, b)
    assert (
        far["variants"] == far["directly_follows"] == far["activities"] == far["case_length"] == 1.0
    )
    assert (
        sim.evaluate(ia.datasets.simple("L1"), ia.datasets.simple("L2")).n_rows == 4
    )  # order-only


def test_evaluate_values_by_hand() -> None:
    a = ia.EventLog.from_text("ab*3, ac*1")
    b = ia.EventLog.from_text("ab*1, ac*1")
    d = distances(a, b)
    assert d["variants"] == pytest.approx(0.25)  # |0.75 - 0.5| + |0.25 - 0.5|, halved
    assert d["activities"] == pytest.approx(0.125)  # a .5/.5, b .375/.25, c .125/.25
    # pairs with starts and ends: [4, 3, 1, 3, 1] / 12 against [2, 1, 1, 1, 1] / 6
    assert d["directly_follows"] == pytest.approx(1 / 6)
    assert d["case_length"] == 0.0
    assert distances(b, a) == pytest.approx(d)
    with pytest.raises(ia.EmptyLogError):
        sim.evaluate(a, a.head(0))
    with pytest.raises(TypeError):
        sim.evaluate(a, "log")  # type: ignore[arg-type]


def test_evaluate_grows_with_the_difference() -> None:
    base = ia.datasets.process("web_shop")
    real = base.generate(4000, start="2025-03-03", seed=1)
    same = distances(real, base.generate(4000, start="2025-03-03", seed=2))
    slower = distances(
        real, base.with_wait("*", scale=3).generate(4000, start="2025-03-03", seed=2)
    )
    other = distances(
        real, base.with_probability("add to cart", 0.9).generate(4000, start="2025-03-03", seed=2)
    )
    assert same["case_duration"] < 0.05 < 0.3 < slower["case_duration"]
    assert same["variants"] < 0.1 < 0.4 < other["variants"]
    assert same["directly_follows"] < 0.03 < other["directly_follows"]
    assert slower["variants"] == pytest.approx(same["variants"], abs=0.02)


# ---------------------------------------------------------------------- fit


def test_fit_markov_reproduces_a_toy_log() -> None:
    real = ia.datasets.simple("L4")  # acd*45, bcd*42, ace*38, bce*22
    twin = sim.fit(real)
    assert isinstance(twin.flow, sim.Markov)
    assert twin.flow.probabilities() == pytest.approx(ia.discover.dfg(real).probabilities())
    d = distances(real, twin.generate(40_000, seed=1))
    assert d["directly_follows"] < 0.01
    assert d["activities"] < 0.01
    assert d["case_length"] == 0.0
    # the first-order chain cannot know that e is rarer after b; the second-order one does
    assert d["variants"] > 0.03
    second = sim.fit(real, order=2)
    assert distances(real, second.generate(40_000, seed=1))["variants"] < 0.015


DATASETS = ["order_to_cash", "purchase_to_pay", "support_tickets", "web_shop", "loan_application"]


@pytest.mark.parametrize("name", DATASETS)
def test_fit_generate_evaluate_on_the_built_in_datasets(name: str) -> None:
    real = getattr(ia.datasets, name)(n_cases=3000)
    twin = sim.fit(real, flow="auto")
    simulated = twin.generate(3000, start=real.time_range[0], seed=1)
    d = distances(real, simulated)
    assert d["variants"] < 0.1, d
    assert d["directly_follows"] < 0.03, d
    assert d["case_length"] < 0.03, d
    assert d["case_duration"] < 0.06, d
    assert d["activities"] < 0.02
    assert d["interarrival"] < 0.1
    assert d["arrival_hour"] < 0.1
    assert d["arrival_weekday"] < 0.06
    assert simulated.case_columns == real.case_columns
    assert simulated.has_start_timestamps == real.has_start_timestamps
    span_real = (real.time_range[1] - real.time_range[0]) / np.timedelta64(1, "D")
    span_twin = (simulated.time_range[1] - simulated.time_range[0]) / np.timedelta64(1, "D")
    assert span_twin == pytest.approx(span_real, rel=0.25)
    assert simulated.equals(twin.generate(3000, start=real.time_range[0], seed=1))


def test_fit_tree_estimates_the_probabilities_of_the_generating_tree() -> None:
    truth = sim.Process(
        ia.seq("a", ia.xor("b", "c", ia.tau()), ia.loop("d", "e"), ia.par("f", "g")),
        probabilities={"b": 0.5, "c": 0.3, "e": 0.3},
        waits={"*": sim.exponential("10min")},
        arrivals="100/day",
    )
    real = truth.generate(20_000, seed=1)
    twin = sim.fit(real, flow=truth.flow)
    rows = {r["branch"]: r["probability"] for r in twin.choices().to_records()}
    assert rows["'b'"] == pytest.approx(0.5, abs=0.015)
    assert rows["'c'"] == pytest.approx(0.3, abs=0.015)
    assert rows["tau"] == pytest.approx(0.2, abs=0.015)
    assert rows["redo 'e'"] == pytest.approx(0.3, abs=0.015)
    d = distances(real, twin.generate(20_000, seed=2))
    assert d["variants"] < 0.05
    assert d["directly_follows"] < 0.02
    assert d["case_duration"] < 0.12  # waits of concurrent activities are only approximated

    discovered = sim.fit(real, flow="tree")
    assert isinstance(discovered.flow, ia.ProcessTree)
    assert set(discovered.activities) == set("abcdefg")
    d = distances(real, discovered.generate(20_000, seed=2))
    assert d["activities"] < 0.02
    assert d["case_length"] < 0.05


def test_fit_times() -> None:
    truth = sim.Process(
        ia.seq("a", "b", "c"),
        durations={"b": sim.lognormal(mean="10min", std="5min")},
        waits={"b": sim.exponential("30min"), "c": sim.gamma(mean="2h", std="1h")},
        arrivals="50/day",
    )
    real = truth.generate(20_000, seed=1)
    empirical = sim.fit(real)
    assert empirical.durations["b"].mean() == pytest.approx(600, rel=0.02)
    assert empirical.waits["a", "b"].mean() == pytest.approx(1800, rel=0.03)
    assert ("b", "a") not in empirical.waits
    assert empirical.arrivals.mean_rate() == pytest.approx(50 / 86_400, rel=0.03)
    for kind, family in (
        ("lognormal", sim.LogNormal),
        ("gamma", sim.Gamma),
        ("exponential", sim.Exponential),
        ("normal", sim.Normal),
    ):
        twin = sim.fit(real, times=kind, waits="activity")
        assert isinstance(twin.durations["b"], family)
        # (a normal curve cut off at zero has a slightly larger mean than the one fitted)
        assert twin.durations["b"].mean() == pytest.approx(600, rel=0.04)
        assert twin.waits["c"].mean() == pytest.approx(7200, rel=0.05)
    moments = sim.fit(real, times="lognormal").durations["b"]
    assert moments.std() == pytest.approx(300, rel=0.05)
    assert len(sim.fit(real, max_values=50).durations["b"].sample(1, 5000)) == 5000
    assert len(set(sim.fit(real, max_values=50).durations["b"].sample(1, 5000).tolist())) <= 50

    order_only = sim.fit(ia.datasets.simple("L1"))
    assert not order_only.is_timed
    assert not order_only.generate(10, seed=1).has_timestamps
    single = sim.fit(ia.datasets.request_handling())  # one timestamp: all time is waiting
    assert single.durations == {}
    assert single.waits


def test_fit_arrivals_and_attributes() -> None:
    real = ia.datasets.support_tickets(n_cases=4000)
    twin = sim.fit(real)
    assert isinstance(twin.arrivals, sim.Poisson)
    assert twin.arrivals.hourly is not None  # more than two weeks and 500 cases: seasonal
    assert sim.fit(real, arrivals="poisson").arrivals.hourly is None
    assert isinstance(sim.fit(real, arrivals="empirical").arrivals, sim.Interarrival)
    assert sorted(twin.attributes) == ["channel", "priority"]
    simulated = twin.generate(20_000, seed=1)
    for name in ("channel", "priority"):
        for value in set(real.case_attr(name).tolist()):
            assert (simulated.case_attr(name) == value).mean() == pytest.approx(
                (real.case_attr(name) == value).mean(), abs=0.015
            )
    assert sim.fit(real, attributes=False).attributes == {}
    numeric = sim.fit(ia.datasets.order_to_cash()).generate(5000, seed=1).case_attr("order_value")
    assert numeric.mean() == pytest.approx(
        ia.datasets.order_to_cash().case_attr("order_value").mean(), rel=0.1
    )


def test_fit_resources_learns_pools_calendars_and_queues() -> None:
    real = ia.datasets.loan_application(n_cases=2000)
    twin = sim.fit(real, resources=True)
    assert sorted(twin.resources.values()) == [3, 4]
    pool_of = twin.performed_by
    assert pool_of["assess risk"] == pool_of["make offer"] == pool_of["appraise collateral"]
    assert (
        pool_of["check completeness"] == pool_of["check credit history"] != pool_of["assess risk"]
    )
    # the working hours are found, and service times are counted in working time
    office = sim.business_hours("09:00", "17:00")
    staffed = [
        "appraise collateral",
        "assess risk",
        "check completeness",
        "check credit history",
        "make offer",
    ]
    assert twin.calendar == dict.fromkeys(staffed, office)
    truth = ia.datasets.process("loan_application").durations
    for activity in staffed:
        assert twin.durations[activity].mean() == pytest.approx(truth[activity].mean(), rel=0.1)
    raw = sim.fit(real).durations["appraise collateral"].mean()  # with the nights in it
    assert raw > 1.8 * twin.durations["appraise collateral"].mean()
    # waits that are not queueing (the customer takes days to answer) are still learned
    assert twin.waits["make offer", "accept offer"].mean() == pytest.approx(3 * 86_400, rel=0.15)
    simulated = twin.generate(2000, seed=1)
    assert simulated.has_resources
    assert set(simulated.resources.tolist()) - {None} == {
        f"{pool}-{i + 1}" for pool, n in twin.resources.items() for i in range(n)
    }
    plain = sim.fit(real)
    assert plain.resources == {}
    assert plain.calendar == {}
    with_queues = distances(real, simulated)["case_duration"]
    without = distances(real, plain.generate(2000, seed=1))["case_duration"]
    assert with_queues < 0.2  # it was 0.9 when nights and weekends were counted twice
    assert with_queues < without + 0.12
    assert simulated.case_durations().mean() == pytest.approx(real.case_durations().mean(), rel=0.2)


def test_fit_resources_tells_people_from_roles() -> None:
    orders = ia.datasets.order_to_cash(n_cases=2000)  # "finance", "warehouse": departments
    twin = sim.fit(orders, resources=True)
    assert twin.resources == {}  # a department does many things at once: no capacity
    assert set(twin.performed_by.values()) == {"finance", "warehouse"}
    office = sim.business_hours("08:00", "18:00")
    assert twin.calendar == dict.fromkeys(["check credit", "pack items", "pick items"], office)
    d = distances(orders, twin.generate(2000, seed=1))
    assert d["case_duration"] < 0.08

    tickets = ia.datasets.support_tickets(n_cases=2000)  # six agents around the clock
    twin = sim.fit(tickets, resources=True)
    assert list(twin.resources.values()) == [6]
    assert twin.calendar == {}
    assert distances(tickets, twin.generate(2000, seed=1))["case_duration"] < 0.1


def test_fit_errors() -> None:
    log = ia.datasets.simple("L1")
    with pytest.raises(ia.EmptyLogError):
        sim.fit(log.head(0))
    with pytest.raises(ValueError, match="flow"):
        sim.fit(log, flow="petri")
    with pytest.raises(ia.ModelError, match="flow"):
        sim.fit(log, flow=3)
    with pytest.raises(ValueError, match="times"):
        sim.fit(log, times="weibull")  # type: ignore[arg-type]
    piped = log | sim.fit(order=2)
    assert piped == sim.fit(log, order=2)


def test_auto_picks_a_chain_for_rework_and_a_tree_for_concurrency() -> None:
    tickets = ia.datasets.support_tickets(n_cases=2000)
    assert isinstance(sim.fit(tickets, flow="auto").flow, sim.Markov)
    orders = ia.datasets.order_to_cash(n_cases=2000)
    start = orders.time_range[0]
    assert isinstance(sim.fit(orders, flow="auto").flow, ia.ProcessTree)
    # a first-order chain gets the pairs right but not the cases, where work is concurrent
    chain = distances(orders, sim.fit(orders).generate(2000, start=start, seed=1))
    auto = distances(orders, sim.fit(orders, flow="auto").generate(2000, start=start, seed=1))
    assert chain["directly_follows"] < 0.03
    assert auto["case_length"] < 0.03 < 0.15 < chain["case_length"]


def test_evaluate_does_not_depend_on_summation_order() -> None:
    from intarsia.simulate import _evaluate

    # 0.1 + 0.2 + 0.3 is 0.6000000000000001 or 0.6 depending on the order with a naive
    # sum (the built-in one before Python 3.12); the distance must not care
    a = {"x": 1.0, "y": 2.0, "z": 3.0, "w": 4.0}
    b = dict.fromkeys("pqrs", 1.0)
    assert _evaluate._total_variation(a, b) == 1.0
    assert _evaluate._total_variation(dict(reversed(a.items())), b) == 1.0
    tenths = dict(zip("abcdefghij", [0.1] * 10, strict=True))
    assert _evaluate._total_variation(tenths, {"other": 1.0}) == 1.0
    assert _evaluate._total_variation(tenths, tenths) == 0.0
    left, right = ia.EventLog.from_traces([("a", "b")] * 3), ia.EventLog.from_traces([("c",)] * 7)
    table = sim.evaluate(left, right)
    assert table["distance"].tolist() == [1.0, 1.0, 1.0, 1.0]


def test_bad_options_are_intarsia_errors_and_still_the_builtin_ones() -> None:
    real = ia.datasets.simple("L1")
    for call, builtin in (
        (lambda: sim.fit(real, flow="fastest"), ValueError),
        (lambda: sim.fit(real, max_values=1), ValueError),
        (lambda: sim.exponential("5min", rate="3/h"), ValueError),
        (lambda: sim.uniform("3min", "1min"), ValueError),
        (lambda: sim.business_hours("09:00", "09:00"), ValueError),
        (lambda: sim.Process(ia.seq("a", "b")).generate(n_cases=-1), ValueError),
        (lambda: sim.random_tree(0), ValueError),
        (lambda: sim.by("device"), ValueError),
    ):
        with pytest.raises(ia.OptionError) as info:
            call()
        assert isinstance(info.value, builtin)
        assert isinstance(info.value, ia.IntarsiaError)
    for call in (
        lambda: sim.by(3, a=1),  # type: ignore[arg-type]
        lambda: sim.evaluate(real, "log"),  # type: ignore[arg-type]
        lambda: sim.repeat(3),  # type: ignore[arg-type]
        lambda: sim.Process(ia.seq("a", "b")).modified(speed=2),
    ):
        with pytest.raises(ia.PieceError) as info:
            call()
        assert isinstance(info.value, TypeError)
