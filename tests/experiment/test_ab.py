"""Metrics and the A/B engine."""

from __future__ import annotations

import itertools
import math
import pickle
from typing import Any

import numpy as np
import pytest

import intarsia as ia
from intarsia.experiment import (
    ABResult,
    Metric,
    ab_test,
    activities,
    attribute,
    case_length,
    compare_funnel,
    compare_logs,
    conversion,
    count,
    directly_follows,
    distribution,
    duration,
    ends_with,
    follows,
    metric,
    reach,
    segment_test,
    starts_with,
    stats,
    time_between,
    time_to,
    variants,
)


def shop(n: int, pay: float, slow: float, seed: int, **attrs: object) -> ia.EventLog:
    """view (help)* cart? pay?, with lognormal gaps scaled by ``slow``."""
    rng = np.random.default_rng(seed)
    traces, times = [], []
    for i in range(n):
        trace = ["view", *["help"] * int(rng.integers(0, 3))]
        if rng.random() < 0.6:
            trace.append("cart")
            if rng.random() < pay:
                trace.append("pay")
        gaps = rng.lognormal(4, 1, len(trace)) * slow
        gaps[0] = 0
        start = np.datetime64("2024-01-01", "ns") + np.timedelta64(i, "m")
        traces.append(trace)
        times.append(start + (np.cumsum(gaps) * 1e9).astype("timedelta64[ns]"))
    lengths = [len(t) for t in traces]
    return ia.EventLog.from_columns(
        {
            "case_id": np.repeat(np.arange(n), lengths),
            "activity": [a for t in traces for a in t],
            "timestamp": np.concatenate(times),
            "price": rng.uniform(1, 9, sum(lengths)),
            **{k: np.repeat(np.asarray(v), lengths) for k, v in attrs.items()},
        },
        case_attributes=list(attrs),
    )


@pytest.fixture(scope="module")
def logs() -> tuple[ia.EventLog, ia.EventLog]:
    return shop(600, 0.4, 1.0, 1), shop(500, 0.6, 1.5, 2)


# ---------------------------------------------------------------------- metrics


def test_metric_values_match_a_plain_loop(logs: tuple[ia.EventLog, ia.EventLog]) -> None:
    log = logs[0]

    def loop(function: object) -> list[float]:
        return [function(t.activities, t.timestamps) for t in log]  # type: ignore[operator]

    def seconds(a: np.datetime64, b: np.datetime64) -> float:
        return float((b - a) / np.timedelta64(1, "ns")) / 1e9

    expected = {
        reach("pay"): loop(lambda a, _: "pay" in a),
        reach(["pay", "help"]): loop(lambda a, _: "pay" in a or "help" in a),
        count("help"): loop(lambda a, _: a.count("help")),
        case_length(): loop(lambda a, _: len(a)),
        duration(): loop(lambda _, t: seconds(t[0], t[-1])),
        time_to("cart"): loop(lambda a, t: seconds(t[0], t[a.index("cart")]) if "cart" in a else math.nan),
        time_between("cart", "pay"): loop(lambda a, t: seconds(t[a.index("cart")], t[a.index("pay")]) if "pay" in a else math.nan),
        follows("help", "cart"): loop(lambda a, _: ("help", "cart") in itertools.pairwise(a)),
        follows("help", "pay", eventually=True): loop(lambda a, _: "help" in a and "pay" in a),
        conversion("cart", "pay"): loop(lambda a, _: math.nan if "cart" not in a else "pay" in a),
        starts_with("view"): loop(lambda a, _: a[0] == "view"),
        ends_with("cart"): loop(lambda a, _: a[-1] == "cart"),
        attribute("price", agg="sum"): [float(t["price"].sum()) for t in log],
        attribute("price", agg="mean"): [float(t["price"].mean()) for t in log],
        attribute("price", agg="max"): [float(t["price"].max()) for t in log],
        attribute("price", agg="last"): [float(t["price"][-1]) for t in log],
    }  # fmt: skip
    for m, values in expected.items():
        np.testing.assert_allclose(np.asarray(m(log), float), values, rtol=1e-12, err_msg=m.name)
        assert pickle.loads(pickle.dumps(m)) == m
    with pytest.warns(ia.MissingActivityWarning, match="nope"):
        assert not reach("nope")(log).any()
    with ia.ignore_missing_activities():
        assert np.isnan(time_to("nope")(log)).all()


def test_conversion_agrees_with_stats(logs: tuple[ia.EventLog, ia.EventLog]) -> None:
    for within in (None, "3min"):
        values = conversion("cart", "pay", within=within)(logs[0])
        expected = ia.stats.conversion(logs[0], start="cart", goal="pay", within=within)
        assert np.nanmean(values) == pytest.approx(expected)


def test_distributions() -> None:
    log = ia.EventLog.from_text("ab*3, abb")
    assert variants()(log) == {("a", "b"): 0.75, ("a", "b", "b"): 0.25}
    assert activities()(log) == {"a": 4 / 9, "b": 5 / 9}
    assert directly_follows()(log) == {("a", "b"): 0.8, ("b", "b"): 0.2}


def test_after_and_pipelines_ending_in_a_metric() -> None:
    log = ia.EventLog.from_text("view pay, view, help view")
    keep = ia.filters.start_activities(keep="view")
    filtered = reach("pay").after(keep)
    assert filtered.name == "reach(pay) after start_activities"
    assert filtered(log).tolist() == [True, False]
    trimmed = case_length().after(ia.filters.prefix(n=1)).after(keep)
    assert [s.name for s in trimmed.before] == ["start_activities", "prefix"]
    result = compare_logs(log, log, metrics=[keep | reach("pay"), keep | case_length()])
    assert [c.metric for c in result] == [filtered.name, "case length after start_activities"]
    assert result[filtered.name].n_control == 2


def test_metric_construction_and_errors() -> None:
    log = ia.EventLog.from_text("ab*3, abb*3")
    assert duration(stat="median").name == "duration (median)"
    assert duration(stat="median").using("p90").name == "duration (p90)"
    assert duration(stat="median").using("mean").name == "duration"
    assert case_length().named("n").name == "n"
    assert metric(ia.stats.reaches(activity="a")).name == "reaches"
    assert metric(ia.stats.case_lengths).name == "case_lengths"
    assert "case" in repr(reach("a"))
    bad = [
        (lambda: metric(3), "function"),  # type: ignore[arg-type]
        (lambda: metric(reach("a")), "already"),
        (lambda: metric(len, kind="x"), "kind"),  # type: ignore[arg-type]
        (lambda: metric(len, stat="mode"), "mode"),
        (lambda: metric(len, resamples=1), "resamples"),
        (lambda: variants().using("median"), "per-case"),
        (lambda: attribute("x", agg="mode"), "agg"),  # type: ignore[arg-type]
        (lambda: ab_test([log, log], metrics="pay"), "reach"),
        (lambda: ab_test([log, log], metrics=[]), "at least one"),
        (lambda: ab_test([log, log], metrics=3), "list of metrics"),  # type: ignore[arg-type]
        (lambda: ab_test([log, log], metrics=[reach("a"), reach("a")]), "named"),
        (lambda: ab_test([log, log], metrics=lambda x: "text"), "returned str"),
        (lambda: ab_test([log, log], metrics=lambda x: x.variants()), "returned Table"),
        (lambda: ab_test([log, log], metrics=lambda x: np.ones(99)), "one per case"),
        (lambda: ab_test([log, log], metrics=lambda x: ["x"] * x.n_cases), "not numbers"),
        (lambda: ab_test([log, log], metrics=lambda x: [("x",)] * x.n_cases), "not numbers"),
        (lambda: ab_test([log, log], metrics=metric(len, kind="case")), "one value per case"),
        (lambda: ab_test([log, log], metrics=metric(ia.stats.case_lengths, kind="log")), "one number"),
        (lambda: ab_test([log, log], metrics=lambda x: np.full(x.n_cases, np.inf)), "infinite"),
    ]  # fmt: skip
    for call, message in bad:
        with pytest.raises((ia.PieceError, ia.OptionError), match=message):
            call()
    with pytest.raises(ia.SchemaError, match="agg='sum'"):
        attribute("cost")(ia.datasets.request_handling())


# ---------------------------------------------------------------------- the engine


def test_results_agree_with_scipy(ss: Any, logs: tuple[ia.EventLog, ia.EventLog]) -> None:
    a, b = logs
    result = compare_logs(
        a, b, metrics=[duration(), reach("pay"), time_to("pay")], correction="none"
    )
    x, y = a.case_durations(), b.case_durations()
    found = result["duration"]
    oracle = ss.ttest_ind(y, x, equal_var=False)
    assert found.method == "Welch t"
    assert found.pvalue == pytest.approx(oracle.pvalue, rel=1e-8)
    assert found.ci == pytest.approx(tuple(oracle.confidence_interval()), rel=1e-8)
    assert (found.control_value, found.treatment_value) == pytest.approx((x.mean(), y.mean()))
    assert found.lift == pytest.approx(y.mean() / x.mean() - 1)
    paid = [int(reach("pay")(log).sum()) for log in logs]
    table = [[paid[0], a.n_cases - paid[0]], [paid[1], b.n_cases - paid[1]]]
    assert result["reach(pay)"].pvalue == pytest.approx(
        ss.chi2_contingency(table, correction=False).pvalue
    )
    assert (result["time to pay"].n_control, result["time to pay"].n_treatment) == tuple(paid)


def test_single_log_mapping_and_pair_give_the_same_numbers(
    logs: tuple[ia.EventLog, ia.EventLog],
) -> None:
    both = ia.concat(logs, keys=["A", "B"], key_name="arm")
    chosen = [duration(), duration(stat="median"), variants(), reach("pay")]
    one = ab_test(both, metrics=chosen, seed=5)
    two = ab_test(list(logs), metrics=chosen, seed=5)
    three = both | ab_test(metrics=chosen, seed=5)
    assert one.table().equals(two.table(), rtol=1e-12)
    assert one == three
    as_event_column = both.broadcast_to_events("arm")
    four = ab_test(as_event_column, metrics=chosen, seed=5)
    assert one.table() == four.table()


def test_arms(logs: tuple[ia.EventLog, ia.EventLog]) -> None:
    a, b = logs
    many = ab_test({"Control": a, "new": b, "newer": b}, metrics="case_length")
    assert [n for n, _ in many.arms] == ["Control", "new", "newer"]
    assert many.get("case length", arm="newer").control == "Control"
    with pytest.raises(KeyError, match="2 times"):
        many["case length"]
    with pytest.raises(KeyError, match="metrics are"):
        many["x"]
    assert ab_test({"x": a, "y": b}, metrics="case_length").arms[0][0] == "x"
    assert ab_test({"x": a, "y": b}, control="y", metrics="case_length").arms[0][0] == "y"
    numbered = a.with_case_attr("arm", np.arange(a.n_cases) % 2)
    assert ab_test(numbered, metrics="case_length").arms[0][0] == "0"


def test_arm_errors(logs: tuple[ia.EventLog, ia.EventLog]) -> None:
    a, b = logs
    empty = a.head(0)
    with pytest.raises(ia.EmptyLogError, match="'B' has no cases"):
        ab_test([a, empty])
    with pytest.raises(ia.EmptyLogError, match="nothing to compare"):
        ab_test(empty)
    with pytest.raises(ia.SchemaError, match="no case attribute or column 'arm'"):
        ab_test(a)
    with pytest.raises(ia.SchemaError, match="at least two arms"):
        ab_test(a.with_case_attr("arm", ["A"] * a.n_cases))
    with pytest.raises(ia.SchemaError, match="1 cases have no value"):
        ab_test(a.with_case_attr("arm", ["A", None] + ["B"] * (a.n_cases - 2)))
    with pytest.raises(ia.OptionError, match="not an arm"):
        ab_test([a, b], control="C")
    with pytest.raises(ia.PieceError, match="not an EventLog"):
        ab_test({"a": a, "b": 3})  # type: ignore[dict-item]
    with pytest.raises(ia.SchemaError, match="activity"):
        ab_test(a, by="activity")
    with pytest.raises(ia.OptionError, match="different names"):
        compare_logs(a, b, names=("x", "x"))
    for option in ({"alpha": 0}, {"method": "x"}, {"n_resamples": 1}):
        with pytest.raises(ValueError, match=next(iter(option))):
            ab_test([a, b], **option)


@pytest.mark.parametrize("method", ["auto", "welch", "permutation", "bootstrap", "mannwhitney"])
def test_methods_agree_on_a_clear_effect(
    logs: tuple[ia.EventLog, ia.EventLog], method: str
) -> None:
    found = compare_logs(*logs, metrics=duration(), method=method, seed=1)["duration"]  # type: ignore[arg-type]
    assert found.pvalue < 0.01
    assert found.ci[0] > 0
    assert found.effect_size > 0.1


def test_auto_picks_the_procedure() -> None:
    def picked(x: list[float], y: list[float], unit: str = "") -> str:
        parts = [ia.EventLog.from_traces(["a"] * len(v), case_attributes={"v": v}) for v in (x, y)]
        found = compare_logs(
            *parts, metrics=metric(lambda log: log.case_attr("v"), name="v", unit=unit)
        )
        return found["v"].method

    rng = np.random.default_rng(0)
    assert picked([0, 1] * 50, [1, 1] * 50, "share") == "two-proportion z"
    assert picked([0] * 99 + [1], [0] * 98 + [1, 1], "share") == "Fisher exact"
    assert picked(rng.normal(size=100).tolist(), rng.normal(size=100).tolist()) == "Welch t"
    skewed = rng.lognormal(0, 1.5, 1000).tolist()
    assert picked(skewed[:30], skewed[30:]) == "permutation t"
    assert picked([1, 1, 1, 1], [1, 2, 3, 4]) == "permutation t"
    assert picked([0, 1, 2], [2, 3], "share") in ("Welch t", "permutation t")  # not 0/1 values


def test_permutation_interval_agrees_with_its_test() -> None:
    rng = np.random.default_rng(0)
    for i in range(60):
        x, y = rng.lognormal(0, 1, 12), rng.lognormal(0.5, 1, 15)
        parts = [ia.EventLog.from_traces(["a"] * len(v), case_attributes={"v": v}) for v in (x, y)]
        c = compare_logs(*parts, metrics=attribute("v"), method="permutation", seed=i)["v"]
        if abs(c.pvalue - 0.05) > 0.005:
            assert (c.pvalue < 0.05) == (not c.ci[0] <= 0 <= c.ci[1])
        assert c.ci[0] <= c.difference <= c.ci[1]


def test_log_level_metrics_use_the_case_bootstrap(logs: tuple[ia.EventLog, ia.EventLog]) -> None:
    """A mean written as a per-log number gets the standard error of the per-case mean."""
    a, b = logs
    whole = metric(lambda log: float(log.case_lengths.mean()), name="whole", resamples=800)
    found = compare_logs(a, b, metrics=[whole, case_length()], seed=0)
    as_number, per_case = found["whole"], found["case length"]
    assert as_number.method == "case bootstrap"
    assert as_number.difference == pytest.approx(per_case.difference)
    assert np.ptp(as_number.ci) == pytest.approx(np.ptp(per_case.ci), rel=0.12)
    piece = compare_logs(
        a, b, metrics={"cr": ia.stats.conversion(start="view", goal="pay")}, seed=0
    )
    assert piece["cr"].significant


def test_undefined_and_degenerate_values() -> None:
    a = ia.EventLog.from_text("ab*30, a*30", start="2024-01-01", step="1min")
    b = ia.EventLog.from_text("a*40", start="2024-01-01", step="1min")
    result = compare_logs(
        a,
        b,
        metrics={
            "time": time_to("b"),
            "reach": reach("b"),
            "gone": reach("a").after(ia.filters.contains(activity="b")),
            "gone variants": variants().after(ia.filters.contains(activity="b")),
            "gone number": metric(lambda x: x.n_events, kind="log").after(
                ia.filters.contains(activity="b")
            ),
            "nan": lambda x: math.nan,
            "constant": lambda x: 1.0,
            "a": count("a"),
            "one case": time_to("b").after(ia.filters.sample(n=1, seed=0)),
        },
    )
    for name in ("time", "gone", "gone variants", "gone number", "nan"):
        assert math.isnan(result[name].pvalue), name
        assert math.isnan(result[name].p_adjusted)
        assert not result[name].significant
        assert result[name].note
        assert "not tested" in result[name].describe()
    assert (result["time"].n_control, result["time"].n_treatment) == (30, 0)
    assert result["reach"].significant
    assert result["constant"].pvalue == result["a"].pvalue == 1
    assert "Not tested:" in result.summary()
    assert result.table().n_rows == 9


def test_order_only_logs() -> None:
    a, b = ia.EventLog.from_text("ab*30, a*30"), ia.EventLog.from_text("ab*30, b*30")
    default = compare_logs(a, b)
    assert [c.metric for c in default] == [
        "case length",
        "variants",
        "activities",
        "directly-follows",
    ]
    for timed in (duration(), time_to("b"), time_between("a", "b")):
        with pytest.raises(ia.MissingRoleError):
            compare_logs(a, b, metrics=timed)


def test_very_unequal_arms(logs: tuple[ia.EventLog, ia.EventLog]) -> None:
    result = ab_test([logs[0], logs[1].head(3)], metrics=[duration(), reach("pay"), variants()])
    assert not result.srm_ok
    assert "WARNING" in result.summary()
    assert "sample ratio mismatch" in repr(result)
    planned = ab_test([logs[0], logs[1].head(3)], split={"A": 200, "B": 1}, metrics=duration())
    assert planned.srm_ok
    for split in ({"A": 1}, "half", [1, 1]):
        with pytest.raises((ia.SchemaError, ia.OptionError), match="split"):
            ab_test(list(logs), split=split)  # type: ignore[arg-type]


# ---------------------------------------------------------------------- distributions


def _brute_force(a: ia.EventLog, b: ia.EventLog, m: Metric, n: int, seed: int) -> float:
    """Shuffle whole cases and recompute the divergence from scratch."""
    rng = np.random.default_rng(seed)
    traces = [*a.to_traces(), *b.to_traces()]

    def divergence(order: np.ndarray) -> float:
        parts = [order[: a.n_cases], order[a.n_cases :]]
        shares = [m(ia.EventLog.from_traces([traces[i] for i in part])) for part in parts]
        return stats.jensen_shannon(*shares).estimate or 0.0

    observed = divergence(np.arange(len(traces)))
    hits = sum(divergence(rng.permutation(len(traces))) >= observed - 1e-12 for _ in range(n))
    return (1 + hits) / (1 + n)


@pytest.mark.parametrize("make", [variants, activities, directly_follows])
def test_distribution_test_matches_brute_force(make: object) -> None:
    m = make()  # type: ignore[operator]
    a = ia.EventLog.from_text("abc*14, acb*10, abcbc*6")
    b = ia.EventLog.from_text("abc*8, acb*15, abcbc*9, ab*2")
    found = compare_logs(a, b, metrics=m, n_resamples=20_000, seed=0)[m.name]
    assert found.difference == pytest.approx(stats.jensen_shannon(m(a), m(b)).estimate)
    assert found.pvalue == pytest.approx(_brute_force(a, b, m, 1500, 1), abs=0.05)


def test_distribution_with_mostly_unique_variants_matches_the_grouped_path() -> None:
    rng = np.random.default_rng(0)
    a, b = (
        ia.EventLog.from_traces([rng.choice(list("abcd"), 6, p=p).tolist() for _ in range(40)])
        for p in ([0.25] * 4, [0.35, 0.25, 0.2, 0.2])
    )
    found = compare_logs(a, b, metrics=activities(), n_resamples=20_000, seed=0)["activities"]
    assert found.pvalue == pytest.approx(_brute_force(a, b, activities(), 1500, 1), abs=0.05)


def test_variant_test_with_many_unique_cases_matches_brute_force() -> None:
    """Unique cases are pooled internally; that must not change the null distribution."""
    rng = np.random.default_rng(3)

    def noisy(n: int, common: int) -> ia.EventLog:
        rare = ["".join(rng.choice(list("abcdef"), 5)) for _ in range(n - common)]
        return ia.EventLog.from_traces([*["abc"] * common, *["abd"] * 6, *rare])

    a, b = noisy(40, 12), noisy(50, 24)
    found = compare_logs(a, b, metrics=variants(), n_resamples=20_000, seed=0)["variants"]
    assert found.difference == pytest.approx(
        stats.jensen_shannon(variants()(a), variants()(b)).estimate
    )
    assert found.pvalue == pytest.approx(_brute_force(a, b, variants(), 1500, 1), abs=0.05)


def test_custom_distribution() -> None:
    first_two = distribution(lambda v, *, k: [v[:k]], name="prefix", k=2)
    a, b = ia.EventLog.from_text("abc*40, abd*10"), ia.EventLog.from_text("abd*50, acd*30")
    found = compare_logs(a, b, metrics=first_two, seed=0)["prefix"]
    assert found.significant
    assert found.unit == "JSD"
    assert "divergence" in found.describe()


# ---------------------------------------------------------------------- reproducibility


ALL = (
    duration(),
    duration(stat="median"),
    reach("pay"),
    variants(),
    directly_follows(),
    metric(ia.stats.conversion(start="view", goal="pay"), resamples=30),
)


def test_same_seed_same_result_and_recorded_seed(logs: tuple[ia.EventLog, ia.EventLog]) -> None:
    first = compare_logs(*logs, metrics=ALL, method="permutation", seed=3)
    assert first == compare_logs(*logs, metrics=ALL, method="permutation", seed=3)
    free = compare_logs(*logs, metrics=ALL)
    assert free == compare_logs(*logs, metrics=ALL, seed=free.seed)
    assert compare_logs(*logs, metrics=ALL, seed=np.random.default_rng(1)) == compare_logs(
        *logs, metrics=ALL, seed=np.random.default_rng(1)
    )
    # A metric keeps its random stream when others are added or reordered.
    alone = compare_logs(*logs, metrics=ALL[1], seed=3)[ALL[1].name]
    assert alone.ci == first[ALL[1].name].ci


def test_case_order_does_not_matter(logs: tuple[ia.EventLog, ia.EventLog]) -> None:
    rng = np.random.default_rng(0)
    per_case = ALL[:5]

    def shuffled(log: ia.EventLog) -> ia.EventLog:
        return log.take_cases(rng.permutation(log.n_cases), reindex=True)

    first = compare_logs(*logs, metrics=per_case, method="permutation", seed=3)
    again = compare_logs(*map(shuffled, logs), metrics=per_case, method="permutation", seed=3)
    assert first.table().equals(again.table(), rtol=1e-9)
    # Shuffled input rows give an identical log, hence identical results for all metrics.
    columns = logs[0].to_columns()
    order = rng.permutation(logs[0].n_events)
    same = ia.EventLog.from_columns({k: v[order] for k, v in columns.items()})
    assert compare_logs(logs[0], logs[1], metrics=ALL, seed=3) == compare_logs(
        same, logs[1], metrics=ALL, seed=3
    )


def test_parallel_runs_are_identical(logs: tuple[ia.EventLog, ia.EventLog]) -> None:
    serial = compare_logs(*logs, metrics=ALL, method="permutation", seed=3)
    assert serial == compare_logs(*logs, metrics=ALL, method="permutation", seed=3, n_jobs=2)
    local = {"x": lambda log: float(log.n_events), "y": reach("pay")}
    with pytest.warns(UserWarning, match="top level of a module"):
        found = compare_logs(*logs, metrics=local, seed=3, n_jobs=2)
    assert found == compare_logs(*logs, metrics=local, seed=3)
    with pytest.raises(ValueError, match="n_jobs"):
        compare_logs(*logs, n_jobs=0)


def test_result_is_a_picklable_value_with_readable_text(
    logs: tuple[ia.EventLog, ia.EventLog],
) -> None:
    result = compare_logs(*logs, metrics={"custom": lambda log: log.case_lengths, "d": duration()})
    copy = pickle.loads(pickle.dumps(result))
    assert isinstance(copy, ABResult)
    assert copy.summary() == result.summary()
    assert len(result) == 2
    text = result.summary()
    for part in ("B (500 cases)", "control A (600 cases)", "Holm", "95% CI", "d: ", "alpha = 0.05"):
        assert part in text
    wide = compare_logs(*logs, metrics=duration(), alpha=0.1, correction="none")
    assert "90% CI" in wide.summary()
    assert "no correction" in wide.summary()


def test_correction_covers_all_metrics_and_arms(logs: tuple[ia.EventLog, ia.EventLog]) -> None:
    a, b = logs
    chosen = [duration(), reach("pay"), case_length()]
    for method in ("holm", "bonferroni", "bh"):
        result = ab_test([a, b, b.head(300)], metrics=chosen, correction=method, seed=0)  # type: ignore[arg-type]
        raw = result.table()["pvalue"]
        assert raw.shape == (6,)
        np.testing.assert_allclose(
            result.table()["p_adjusted"],
            stats.adjust(raw, method=method).adjusted,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------- funnel and segments


def test_funnel_numbers_equal_the_funnel_statistics(
    logs: tuple[ia.EventLog, ia.EventLog],
) -> None:
    steps = ["view", ("cart", "help"), "pay"]
    result = compare_funnel(list(logs), steps=steps, within="1h")
    assert [c.metric for c in result] == [
        "view → cart | help",
        "cart | help → pay",
        "view ⇒ pay (overall)",
    ]
    for side, log in zip(("control_value", "treatment_value"), logs, strict=True):
        table = ia.stats.funnel(log, steps=steps, within="1h")
        assert [getattr(c, side) for c in result] == pytest.approx(
            [*table["step_conversion"][1:], table["conversion"][2]]
        )
    assert (
        result["cart | help → pay"].n_control
        == ia.stats.funnel(logs[0], steps=steps, within="1h")["cases"][1]
    )
    with pytest.warns(ia.MissingActivityWarning, match="'nope'") as caught:
        missing = compare_funnel(list(logs), steps=["nope", "view"])
    assert len(caught) == 1
    assert math.isnan(missing["nope → view"].pvalue)
    with pytest.raises(ia.OptionError, match="two steps"):
        compare_funnel(list(logs), steps=["view"])


def test_segments() -> None:
    n = 800
    rng = np.random.default_rng(0)
    arm, device = rng.choice(["A", "B"], n), rng.choice(["phone", "web"], n)
    device[:5] = "tv"
    paid = rng.random(n) < np.where((arm == "B") & (device == "phone"), 0.7, 0.4)
    log = ia.EventLog.from_traces(
        [["view", "pay"] if p else ["view"] for p in paid],
        case_attributes={"arm": arm, "device": device},
    )
    result = segment_test(log, segment="device", metrics=[reach("pay"), case_length()], seed=0)
    assert result.exploratory
    assert result.skipped == ("tv",)
    assert result.table().columns[0] == "segment"
    assert result.get("reach(pay)", segment="phone").significant
    assert not result.get("reach(pay)", segment="web").significant
    assert result.table().n_rows == 4
    assert "EXPLORATORY" in result.summary()
    assert "tv" in result.summary()
    inside = log.split_by("device")["phone"]
    alone = ab_test(inside, metrics=reach("pay"))["reach(pay)"]
    assert result.get("reach(pay)", segment="phone").pvalue == alone.pvalue
    with pytest.raises(ia.ColumnNotFoundError, match="nope"):
        segment_test(log, segment="nope")


def test_summary_names_the_control_once(logs: tuple[ia.EventLog, ia.EventLog]) -> None:
    named = ab_test({"control": logs[0], "new": logs[1]}, metrics=reach("pay"))
    assert "compared with control (600 cases)" in named.summary()


def test_built_in_example_with_a_known_effect() -> None:
    """The documented effects are found, and nothing where there is nothing."""
    log, truth = ia.datasets.ab_test_example(), ia.datasets.AB_TEST_EFFECTS
    metrics = {
        "conversion": reach("purchase"),
        "checkout_time": time_between("start checkout", "purchase"),
    }
    result = ab_test(log, metrics=metrics, seed=0)
    assert result.arms[0][0] == "control"
    assert result.srm_ok
    for name in metrics:
        found = result[name]
        assert found.significant
        assert found.ci[0] <= truth[name]["difference"] <= found.ci[1]
        assert 0 not in (found.ci[0], found.ci[1])
        assert found.ci[0] * found.ci[1] > 0

    control = log.split_by("arm")["control"]
    alarms = 0
    for seed in range(20):
        half = np.random.default_rng(seed).random(control.n_cases) < 0.5
        same = compare_logs(
            control.filter_cases(half), control.filter_cases(~half), metrics=metrics, seed=0
        )
        alarms += any(c.significant for c in same)
    assert alarms <= 4  # 5% of 20 expected; more than 4 has a probability of 0.3%


# ---------------------------------------------------------------------- the same cases twice


@pytest.fixture(scope="module")
def twins() -> tuple[ia.EventLog, ia.EventLog]:
    """The same cases twice; the second log is faster, pays more often and is shuffled."""
    rng = np.random.default_rng(5)
    n = 300
    luck, pace = rng.random(n), rng.lognormal(4, 1, n)

    def world(pay: float, slow: float, order: np.ndarray) -> ia.EventLog:
        rows = []
        for i in order:
            clock = np.datetime64("2024-01-01", "ns")
            for name in ("view", "read", "pay")[: 3 if luck[i] < pay else 2]:
                rows.append({"case_id": f"c{i}", "activity": name, "timestamp": clock})
                clock = clock + np.timedelta64(int(pace[i] * slow * 1e9), "ns")
        return ia.EventLog.from_records(rows)

    return world(0.4, 1.0, np.arange(n)), world(0.44, 0.9, rng.permutation(n))


PAIRED = [
    reach("pay"),
    time_between("view", "read"),
    time_between("view", "read", stat="median").named("median"),
    time_to("pay"),
    variants(),
    directly_follows(),
    metric(lambda log: float(log.case_lengths.mean()), name="length per log", resamples=100),
]


def test_paired_comparison(ss: Any, twins: tuple[ia.EventLog, ia.EventLog]) -> None:
    a, b = twins
    paired = compare_logs(a, b, metrics=PAIRED, paired=True, seed=1)
    plain = compare_logs(a, b, metrics=PAIRED, seed=1)
    assert paired.paired
    assert "paired" in repr(paired)
    assert "compared with itself" in paired.summary()

    def values(log: ia.EventLog, m: object) -> np.ndarray:
        found = dict(zip(log.case_ids.tolist(), np.asarray(m(log), float), strict=True))  # type: ignore[operator]
        return np.array([found[f"c{i}"] for i in range(300)])

    x, y = (values(log, reach("pay")) for log in twins)
    exact = ss.binomtest(int(((x == 0) & (y == 1)).sum()), int((x != y).sum())).pvalue
    assert paired["reach(pay)"].pvalue == pytest.approx(exact)
    x, y = (values(log, time_between("view", "read")) for log in twins)
    oracle = ss.ttest_rel(y, x)
    found = paired["time view → read"]
    assert found.pvalue == pytest.approx(oracle.pvalue)
    assert found.ci == pytest.approx(tuple(oracle.confidence_interval()))
    x, y = (values(log, time_to("pay")) for log in twins)
    both = ~np.isnan(x) & ~np.isnan(y)
    found = paired["time to pay"]
    assert found.n_control == found.n_treatment == both.sum()
    assert found.difference == pytest.approx((y - x)[both].mean())

    for one, two in zip(paired, plain, strict=True):
        assert one.pvalue <= two.pvalue, one.metric
        if one.metric != "time to pay":  # which leaves out other cases
            assert one.difference == pytest.approx(two.difference)
    assert not any(c.significant for c in plain)
    assert all(c.significant for c in paired)


def test_paired_results_do_not_depend_on_order_or_workers(
    twins: tuple[ia.EventLog, ia.EventLog],
) -> None:
    a, b = twins
    order = np.random.default_rng(0).permutation(a.n_cases)
    first = compare_logs(a, b, metrics=PAIRED[:-1], paired=True, seed=1)
    assert first == compare_logs(a.take_cases(order), b, metrics=PAIRED[:-1], paired=True, seed=1)
    assert first == compare_logs(a, b, metrics=PAIRED[:-1], paired=True, seed=1, n_jobs=2)


def test_swaps_within_pairs_match_brute_force() -> None:
    rng = np.random.default_rng(2)
    a = [str(rng.choice(["ab", "abb", "ac"])) for _ in range(30)]
    b = [str(rng.choice(["ab", "acc", t, t])) for t in a]
    logs = [ia.EventLog.from_traces(t) for t in (a, b)]
    found = compare_logs(*logs, metrics=activities(), paired=True, n_resamples=20_000, seed=0)

    def divergence(x: list[str], y: list[str]) -> float:
        shares = [
            np.array([sum(t.count(c) for t in side) for c in "abc"], float) for side in (x, y)
        ]
        return stats.jensen_shannon(*(s / s.sum() for s in shares)).estimate or 0.0

    observed = divergence(a, b)
    null = []
    for _ in range(2000):
        swap = rng.random(30) < 0.5
        pairs = [(q, p) if s else (p, q) for p, q, s in zip(a, b, swap, strict=True)]
        null.append(divergence([p for p, _ in pairs], [q for _, q in pairs]))
    assert found["activities"].difference == pytest.approx(observed)
    expected = np.mean(np.array(null) >= observed - 1e-12)
    assert found["activities"].pvalue == pytest.approx(expected, abs=0.04)


def test_paired_edge_cases(twins: tuple[ia.EventLog, ia.EventLog]) -> None:
    a, b = twins
    same = compare_logs(a, a, metrics=PAIRED, paired=True, seed=0)
    assert [c.pvalue for c in same] == [1.0] * len(PAIRED)
    part = compare_logs(a.head(200), b, metrics=reach("pay"), paired=True)["reach(pay)"]
    assert part.n_control == part.n_treatment == 200
    assert part.note == "100 cases without a partner left out"
    # A shift that is the same everywhere is not infinitely strong evidence.
    short, longer = ia.EventLog.from_text("ab*4"), ia.EventLog.from_text("abc*4")
    assert compare_logs(short, longer, metrics=case_length(), paired=True)[
        "case length"
    ].pvalue == pytest.approx(1 / 8)
    with ia.ignore_missing_activities():
        never = compare_logs(a, b, metrics=time_to("nothing"), paired=True)["time to nothing"]
    assert math.isnan(never.pvalue)
    one = compare_logs(short.head(1), longer, metrics=case_length(), paired=True)["case length"]
    assert math.isnan(one.pvalue)
    filtered = reach("read").after(ia.filters.contains(activity="pay"))
    row = compare_logs(a, b, metrics=filtered, paired=True).comparisons[0]
    assert row.n_control == reach("pay")(a).sum()  # who paid before still does
    with pytest.raises(ia.SchemaError, match="one log per arm"):
        ab_test(ia.concat([a, b], keys=["A", "B"], key_name="arm"), paired=True)
    with pytest.raises(ia.SchemaError, match="no case id in common"):
        compare_logs(a, short, paired=True)
    with pytest.raises(ia.PieceError, match="paired"):
        compare_logs(a, b, paired=True, method="welch")
