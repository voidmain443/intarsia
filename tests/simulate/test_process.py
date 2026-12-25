"""Process.generate: valid logs, right distributions, queues, calendars, reproducibility."""

from __future__ import annotations

import math
import pickle

import numpy as np
import pytest

import intarsia as ia
from intarsia import simulate as sim
from intarsia.models.dfg import END, START


def ns(values: np.ndarray) -> np.ndarray:
    return values.view(np.int64)


def of(log: ia.EventLog, activity: str) -> np.ndarray:
    return np.flatnonzero(log.labels == activity)


def assert_canonical(log: ia.EventLog) -> None:
    """Timestamps never go back inside a case, and work starts before it completes."""
    same = log.case_index[1:] == log.case_index[:-1]
    assert (np.diff(ns(log.timestamps))[same] >= 0).all()
    if log.has_start_timestamps:
        assert (ns(log.start_timestamps) <= ns(log.timestamps)).all()
    rebuilt = ia.EventLog.from_columns(
        log.to_columns(case_attributes=True),
        **log.roles.as_dict(),
        case_attributes=log.case_columns,
    )
    assert rebuilt.equals(log)


def shop() -> sim.Process:
    return sim.Process(
        ia.seq("visit", ia.loop("browse", "add to cart"), ia.xor("checkout", ia.tau())),
        probabilities={
            "add to cart": 0.4,
            "checkout": sim.by("device", mobile=0.2, desktop=0.5),
        },
        durations={"checkout": sim.lognormal("2min", 0.6)},
        waits={"*": sim.exponential("40s")},
        arrivals="200/day",
        attributes={"device": sim.categorical({"mobile": 0.7, "desktop": 0.3})},
    )


def desk(clerks: int = 1, service: object = None, rate: str = "2/h") -> sim.Process:
    return sim.Process(
        ia.seq("register", "review"),
        durations={"review": service if service is not None else sim.exponential("20min")},
        arrivals=rate,
        resources={"clerk": clerks},
        performed_by={"review": "clerk"},
    )


# ---------------------------------------------------------------------- the basics


def test_generated_log_is_canonical_and_complete() -> None:
    log = shop().generate(5000, start="2026-01-01", seed=1)
    assert log.n_cases == 5000
    assert log.case_ids.tolist() == list(range(5000))
    assert log.roles.as_dict() == {
        "case": "case_id", "activity": "activity", "timestamp": "timestamp",
        "start_timestamp": "start_timestamp", "resource": None,
    }  # fmt: skip
    assert log.case_columns == ("device",)
    assert log.time_range[0] >= np.datetime64("2026-01-01")
    assert_canonical(log)
    tree = ia.seq("visit", ia.loop("browse", "add to cart"), ia.xor("checkout", ia.tau()))
    assert set(log.to_variants()) <= tree.language(max_loops=30)
    # default start, and a process without any time is order-only
    assert shop().generate(10, seed=1).time_range[0] >= np.datetime64("2024-01-01")
    plain = sim.Process(ia.seq("a", "b")).generate(10, seed=1)
    assert not plain.has_timestamps
    assert plain.to_variants() == {("a", "b"): 10}


def test_probabilities_and_attribute_dependence() -> None:
    stats = pytest.importorskip("scipy.stats")
    log = shop().generate(60_000, seed=2)
    device = log.case_attr("device")
    assert (device == "mobile").mean() == pytest.approx(0.7, abs=0.01)
    bought = np.zeros(log.n_cases, dtype=bool)
    bought[log.case_index[of(log, "checkout")]] = True
    for name, p in (("mobile", 0.2), ("desktop", 0.5)):
        part = bought[device == name]
        assert part.mean() == pytest.approx(p, abs=4 * math.sqrt(p * (1 - p) / part.size))
    carts = np.bincount(log.case_index[of(log, "add to cart")], minlength=log.n_cases)
    expected = 60_000 * 0.6 * 0.4 ** np.arange(6)
    assert (
        stats.chisquare(
            np.bincount(carts, minlength=6)[:6], expected * (carts < 6).sum() / expected.sum()
        ).pvalue
        > 0.001
    )


def test_service_times_and_waits_follow_their_distributions() -> None:
    stats = pytest.importorskip("scipy.stats")
    log = shop().generate(60_000, seed=3)
    at = of(log, "checkout")
    service = (ns(log.timestamps)[at] - ns(log.start_timestamps)[at]) / 1e9
    assert stats.kstest(service, stats.lognorm(0.6, scale=120).cdf).pvalue > 0.001
    assert service.mean() == pytest.approx(sim.lognormal("2min", 0.6).mean(), rel=0.02)
    wait = (ns(log.start_timestamps)[at] - ns(log.timestamps)[at - 1]) / 1e9
    assert stats.kstest(wait, stats.expon(scale=40).cdf).pvalue > 0.001
    first = log.offsets[:-1]
    gaps = np.diff(np.sort(ns(log.timestamps)[first] - 0)) / 1e9  # "visit" takes no time
    assert gaps.mean() == pytest.approx(432 + 0, rel=0.03)  # 200 a day: one every 432 s


def test_times_depend_on_attributes_and_transitions() -> None:
    process = sim.Process(
        ia.seq("a", ia.xor("b", "c"), "d"),
        durations={"a": sim.by("tier", gold="1min", default="5min")},
        waits={"d": "10min", ("b", "d"): "1min", "*": "30s"},
        attributes={"tier": sim.categorical({"gold": 0.5, "basic": 0.5})},
    )
    log = process.generate(2000, seed=4)
    a = of(log, "a")
    took = (ns(log.timestamps)[a] - ns(log.start_timestamps)[a]) / 1e9
    gold = log.case_attr("tier")[log.case_index[a]] == "gold"
    assert set(took[gold].tolist()) == {60.0}
    assert set(took[~gold].tolist()) == {300.0}
    d = of(log, "d")
    before_d = (ns(log.start_timestamps)[d] - ns(log.timestamps)[d - 1]) / 1e9
    after_b = log.labels[d - 1] == "b"
    assert set(before_d[after_b].tolist()) == {60.0}  # the transition wins over the activity
    assert set(before_d[~after_b].tolist()) == {600.0}
    b = of(log, "b")
    assert set(((ns(log.start_timestamps)[b] - ns(log.timestamps)[b - 1]) / 1e9).tolist()) == {30.0}
    assert_canonical(log)


def test_parallel_branches_run_concurrently_and_join() -> None:
    process = sim.Process(
        ia.seq("a", ia.par(ia.seq("b", "c"), "d"), "e"),
        durations={"b": "10min", "c": "10min", "d": "15min", "e": "1min"},
    )
    log = process.generate(50, start="2024-01-01", seed=1)
    assert log.to_variants() == {("a", "b", "d", "c", "e"): 50}
    trace = log.trace(0)
    done = ((ns(trace.timestamps) - ns(trace.timestamps)[0]) / 60e9).tolist()
    assert done == [0, 10, 15, 20, 21]  # e starts when both branches are done
    begun = ((ns(trace.start_timestamps) - ns(trace.timestamps)[0]) / 60e9).tolist()
    assert begun == [0, 0, 0, 10, 20]


def test_reproducible_and_seed_sensitive() -> None:
    one = shop().generate(3000, start="2026-01-01", seed=1)
    two = shop().generate(3000, start="2026-01-01", seed=1)
    other = shop().generate(3000, start="2026-01-01", seed=2)
    assert one.equals(two)
    assert one.fingerprint() == two.fingerprint()
    assert one.fingerprint() != other.fingerprint()
    queued = desk().generate(3000, seed=5)
    assert queued.equals(desk().generate(3000, seed=5))
    assert not queued.equals(desk().generate(3000, seed=6))
    assert pickle.loads(pickle.dumps(shop())).generate(3000, start="2026-01-01", seed=1).equals(one)
    assert shop() == shop()
    assert "Process" in repr(shop())


def test_generate_until_an_end_date() -> None:
    log = shop().generate(start="2026-01-01", end="2026-01-11", seed=1)
    assert log.n_cases == pytest.approx(2000, abs=4 * math.sqrt(2000))
    first = ns(log.timestamps)[log.offsets[:-1]]
    assert first.max() < ns(np.array(["2026-01-11"], dtype="datetime64[ns]"))[0]
    capped = shop().generate(100, start="2026-01-01", end="2026-01-11", seed=1)
    assert capped.n_cases == 100
    with pytest.raises((ValueError, ia.IntarsiaError)):
        sim.Process(ia.seq("a")).generate(end="2026-01-11")


# ---------------------------------------------------------------------- resources


def waits_of(log: ia.EventLog, activity: str) -> np.ndarray:
    at = of(log, activity)
    return (ns(log.start_timestamps)[at] - ns(log.timestamps)[at - 1]) / 1e9


def test_mm1_mean_wait_matches_the_formula() -> None:
    # lambda = 2/h, mu = 3/h: Wq = rho / (mu - lambda) = 40 minutes
    log = desk().generate(200_000, seed=1)
    assert waits_of(log, "review").mean() == pytest.approx(2400, rel=0.05)
    # share of customers that do not wait at all: 1 - rho
    assert (waits_of(log, "review") == 0).mean() == pytest.approx(1 / 3, abs=0.01)
    assert_canonical(log)


def test_md1_and_mmc_mean_waits_match_the_formulas() -> None:
    # Pollaczek-Khinchine with constant service: Wq = rho / (2 (mu - lambda)) = 20 minutes
    constant = desk(service=sim.constant("20min")).generate(200_000, seed=2)
    assert waits_of(constant, "review").mean() == pytest.approx(1200, rel=0.05)
    # M/M/3 with lambda = 6/h, mu = 3/h: Erlang C = 4/9, Wq = C / (c mu - lambda)
    three = desk(clerks=3, rate="6/h").generate(200_000, seed=3)
    assert waits_of(three, "review").mean() == pytest.approx(4 / 9 / 3 * 3600, rel=0.05)
    assert (waits_of(three, "review") > 0).mean() == pytest.approx(4 / 9, abs=0.01)


def test_capacity_is_never_exceeded_and_units_do_not_overlap() -> None:
    process = sim.Process(
        ia.seq("register", ia.par("check", "review"), ia.loop("decide", "rework")),
        probabilities={"rework": 0.3},
        durations={
            "check": sim.exponential("12min"),
            "review": sim.gamma(2, "8min"),
            "decide": sim.uniform("1min", "9min"),
            "rework": sim.exponential("10min"),
        },
        waits={"decide": sim.exponential("5min")},
        arrivals="5/h",
        resources={"clerk": 3, "boss": 1},
        performed_by={"check": "clerk", "review": "clerk", "rework": "clerk", "decide": "boss"},
    )
    log = process.generate(20_000, seed=4)
    assert_canonical(log)
    resource = np.array([str(r) for r in log.resources.tolist()])
    assert set(resource) == {"None", "boss", "clerk-1", "clerk-2", "clerk-3"}
    start, end = ns(log.start_timestamps), ns(log.timestamps)
    for unit in ("boss", "clerk-1", "clerk-2", "clerk-3"):
        mine = np.flatnonzero(resource == unit)
        order = mine[np.argsort(start[mine], kind="stable")]
        assert (start[order][1:] >= end[order][:-1]).all(), unit  # one job at a time
    clerks = np.flatnonzero(np.char.startswith(resource, "clerk"))
    moments = np.concatenate((start[clerks], end[clerks]))
    change = np.concatenate((np.ones(clerks.size), -np.ones(clerks.size)))
    busy = np.cumsum(change[np.lexsort((change, moments))])  # releases before seizures on ties
    assert busy.max() == 3
    assert busy.min() >= 0
    assert (log.resources[of(log, "register")] == None).all()  # noqa: E711


def test_queue_is_first_come_first_served() -> None:
    log = desk(rate="2.7/h").generate(20_000, seed=5)
    at = of(log, "review")
    ready, begun = ns(log.timestamps)[at - 1], ns(log.start_timestamps)[at]
    order = np.argsort(ready, kind="stable")
    assert (np.diff(begun[order]) >= 0).all()
    # the clerk is never idle while somebody waits
    done = ns(log.timestamps)[at][order]
    assert (begun[order][1:] == np.maximum(ready[order][1:], done[:-1])).all()


def test_more_capacity_means_less_waiting_and_unlimited_pools_are_labels() -> None:
    one = waits_of(desk(rate="2.7/h").generate(20_000, seed=6), "review").mean()
    two = waits_of(
        desk(rate="2.7/h").with_resources(clerk=2).generate(20_000, seed=6), "review"
    ).mean()
    assert two < one / 5
    free = desk().with_resources(clerk=None).generate(5000, seed=6)
    assert (waits_of(free, "review") == 0).all()
    assert set(free.resources[of(free, "review")].tolist()) == {"clerk"}


# ---------------------------------------------------------------------- calendars


def test_calendars_are_honored() -> None:
    stats = pytest.importorskip("scipy.stats")
    office = sim.business_hours("09:00", "17:00", lunch="12:00-13:00")
    process = sim.Process(
        ia.seq("request", "handle", "archive"),
        durations={"handle": sim.exponential("3h"), "archive": "10min"},
        arrivals=sim.poisson("20/day"),
        calendar={"handle": office},
    )
    log = process.generate(5000, start="2024-01-01", seed=7)
    assert_canonical(log)
    at = of(log, "handle")
    start, end = log.start_timestamps[at], log.timestamps[at]
    assert office.is_working(start).all()
    assert office.is_working(end - np.timedelta64(1, "ns")).all()
    worked = office.working_time(start, end)
    assert stats.kstest(worked, stats.expon(scale=3 * 3600).cdf).pvalue > 0.001
    arrived = log.timestamps[at - 1]
    np.testing.assert_array_equal(start, office.next_working(arrived))
    assert (end - start > np.timedelta64(16, "h")).any()  # some work spans a night
    archive = of(log, "archive")  # no calendar: starts immediately, around the clock
    np.testing.assert_array_equal(log.start_timestamps[archive], end)


def test_calendar_with_a_limited_resource() -> None:
    office = sim.business_hours("09:00", "17:00")
    process = sim.Process(
        ia.seq("request", "handle"),
        durations={"handle": sim.exponential("30min")},
        arrivals="10/day",
        resources={"clerk": 1},
        performed_by={"handle": "clerk"},
        calendar=office,
    )
    log = process.generate(3000, start="2024-01-01", seed=8)
    at = of(log, "handle")
    start, end = log.start_timestamps[at], log.timestamps[at]
    assert office.is_working(start).all()
    assert office.is_working(end - np.timedelta64(1, "ns")).all()
    order = np.argsort(start, kind="stable")
    assert (start[order][1:] >= end[order][:-1]).all()
    np.testing.assert_allclose(office.working_time(start, end).mean(), 1800, rtol=0.06)


# ---------------------------------------------------------------------- other flows


def test_markov_and_petri_flows_with_time() -> None:
    chain = sim.Markov(
        {
            (START, "open"): 1.0,
            ("open", "work"): 1.0,
            ("work", "work"): 0.25,
            ("work", "close"): 0.75,
            ("close", END): 1.0,
        }
    )
    process = sim.Process(
        chain,
        durations={"work": sim.exponential("10min")},
        waits={("work", "work"): "1h", "close": "5min"},
        arrivals="50/day",
    )
    log = process.generate(20_000, seed=9)
    assert_canonical(log)
    assert (log.case_lengths - 2).mean() == pytest.approx(4 / 3, rel=0.02)
    work = of(log, "work")
    again = work[log.labels[work - 1] == "work"]
    assert set(
        ((ns(log.start_timestamps)[again] - ns(log.timestamps)[again - 1]) / 1e9).tolist()
    ) == {3600.0}

    net = ia.convert.to_petri(ia.seq("a", ia.par("b", "c"), "d"))
    timed = sim.Process(net, durations={"b": "5min", "c": "7min"}, arrivals="10/h").generate(
        500, seed=1
    )
    assert set(timed.to_variants()) == {("a", "b", "c", "d"), ("a", "c", "b", "d")}
    assert_canonical(timed)

    mixed = sim.Process(
        sim.by("kind", simple=ia.seq("a", "b"), complex=ia.seq("a", "x", "y", "b")),
        attributes={"kind": sim.categorical({"simple": 0.75, "complex": 0.25})},
        waits={"*": "1min"},
    ).generate(8000, seed=1)
    lengths = mixed.case_lengths
    kind = mixed.case_attr("kind")
    assert set(lengths[kind == "simple"].tolist()) == {2}
    assert set(lengths[kind == "complex"].tolist()) == {4}
    assert (kind == "complex").mean() == pytest.approx(0.25, abs=0.02)


def test_choices_table() -> None:
    table = shop().choices()
    assert table.columns == ("at", "kind", "branch", "probability")
    rows = {(r["kind"], r["branch"]): r["probability"] for r in table.to_records()}
    assert rows["loop", "redo 'add to cart'"] == 0.4
    assert rows["loop", "(exit)"] == pytest.approx(0.6)
    assert "device" in str(rows["choice", "'checkout'"])


def test_errors_name_the_problem() -> None:
    tree = ia.seq("a", ia.xor("b", "c"))
    with pytest.raises(ia.ModelError, match="no such activity|unknown|not an activity"):
        sim.Process(tree, durations={"zzz": "1min"})
    with pytest.raises(ia.ModelError):
        sim.Process(tree, probabilities={"b": 1.5})
    with pytest.raises(ia.ModelError):
        sim.Process(tree, probabilities={"a": 0.5})  # a is not under a choice
    with pytest.raises((ia.ModelError, ValueError)):
        sim.Process(tree, resources={"clerk": 0})
    with pytest.raises(ia.IntarsiaError, match="device"):
        sim.Process(tree, probabilities={"b": sim.by("device", mobile=0.2)}).generate(10, seed=1)
    with pytest.raises(ia.ModelError, match="max_length"):
        sim.Process(ia.loop("a", "b"), probabilities={"b": 0.999}).generate(
            200, seed=1, max_length=50
        )


def test_tables_say_what_their_numbers_are() -> None:
    process = sim.Process(ia.seq("a", ia.xor("b", "c")), probabilities={"b": 0.25})
    choices = process.choices()
    assert dict(choices.units) == {"probability": "share"}
    assert "25.0%" in repr(choices)
    chain = sim.Markov(
        {(sim.START, "a"): 1, ("a", "b"): 0.25, ("a", sim.END): 0.75, ("b", sim.END): 1}
    )
    table = chain.to_table()
    assert dict(table.units) == {"probability": "share"}
    assert table["probability"].tolist() == pytest.approx([1.0, 0.25, 0.75, 1.0])  # still numbers


@pytest.mark.parametrize("bad", ["9-17", ["a"], 3])
def test_a_mapping_option_refuses_other_types_and_shows_a_valid_value(bad: object) -> None:
    tree = ia.seq("a", ia.xor("b", "c"))
    base = sim.Process(
        tree,
        waits={"b": "1h"},
        durations={"a": "5min"},
        attributes={"device": {"m": 0.5, "d": 0.5}},
    )
    calls: dict[str, object] = {
        "calendar() takes a mapping of days": lambda: sim.calendar(bad),  # type: ignore[arg-type]
        "the transitions of a Markov chain": lambda: sim.Markov(bad),  # type: ignore[arg-type]
        "the values of by('device', ...)": lambda: sim.by("device", bad),  # type: ignore[arg-type]
        "weights must be a mapping": lambda: sim.random_tree(5, weights=bad, seed=1),  # type: ignore[arg-type]
        "effects must be a Process, a mapping": lambda: sim.ab_test(
            base,
            effects=bad,  # type: ignore[arg-type]
            n_cases=5,
            seed=1,
        ),
        "variant 'x' must be a Process": lambda: sim.scenarios(base, {"x": bad}, n_cases=5),  # type: ignore[dict-item]
        "calendar must be a Calendar": lambda: base.with_calendar(bad),  # type: ignore[arg-type]
        "the segment of for_segment": lambda: base.for_segment(bad, waits={"b": "2h"}),  # type: ignore[arg-type]
    }
    for option, example in (
        ("probabilities", "{'checkout': 0.3}"),
        ("durations", "{'review': '10min'}"),
        ("waits", "{'review': '10min'}"),
        ("resources", "{'clerk': 2}"),
        ("performed_by", "{'review': 'clerk'}"),
        ("attributes", "{'device': {'mobile': 0.7, 'desktop': 0.3}}"),
    ):
        text = f"{option} must be a mapping such as {example}"
        calls[text] = lambda option=option: sim.Process(tree, **{option: bad})  # type: ignore[misc]
        calls[text + " "] = lambda option=option: base.modified(**{option: bad})  # type: ignore[misc]
    for option in ("scale_durations", "scale_waits"):
        text = f"{option} must be a mapping such as {{'review': 0.8}}"
        calls[text] = lambda option=option: base.modified(**{option: bad})  # type: ignore[misc]
        calls[text + " "] = lambda option=option: base.for_segment(device="m", **{option: bad})  # type: ignore[misc]
    for text, call in calls.items():
        with pytest.raises(ia.PieceError) as info:
            call()  # type: ignore[operator]
        message = str(info.value)
        assert text.strip() in message, (text, message)
        assert type(bad).__name__ in message  # says what it got
        assert isinstance(info.value, TypeError)


def test_calendar_says_what_to_pass() -> None:
    with pytest.raises(ia.PieceError) as info:
        sim.calendar("9-17")  # type: ignore[arg-type]
    assert str(info.value) == (
        "calendar() takes a mapping of days to working hours such as "
        "{'mon-fri': '09:00-17:00'}, got str '9-17'. For the same hours on every working "
        "day there is also business_hours('09:00', '17:00')."
    )
    assert sim.calendar({"mon-fri": "09:00-17:00"}) == sim.business_hours("09:00", "17:00")
    with pytest.raises(ia.PieceError, match="the working hours of 'mon-fri' must be a string"):
        sim.calendar({"mon-fri": 9})  # type: ignore[dict-item]
    with pytest.raises(ia.PieceError, match="categorical expects a mapping"):
        sim.categorical(3)  # type: ignore[arg-type]
