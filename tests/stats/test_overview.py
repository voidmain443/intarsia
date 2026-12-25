"""Overview, activity, variant and case statistics."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from hypothesis import given

import intarsia as ia
from intarsia import stats
from intarsia.testing import assert_table_equal
from intarsia.testing import strategies as ist

if TYPE_CHECKING:
    import pandas as pd
else:  # the oracle of these tests
    pd = pytest.importorskip("pandas")

L1 = ia.datasets.simple("L1")
REQ = ia.datasets.request_handling()
EMPTY = L1.head(0)
TIMED_EMPTY = REQ.head(0)


def frame(log: ia.EventLog) -> pd.DataFrame:
    return pd.DataFrame(log.to_columns())


def shuffled(log: ia.EventLog, seed: int = 0) -> ia.EventLog:
    """Rebuild a log from rows in random order (its timestamps must be distinct per case)."""
    order = np.random.default_rng(seed).permutation(log.n_events)
    data = {k: v[order] for k, v in log.to_columns(case_attributes=True).items()}
    return ia.EventLog.from_columns(data, **log.roles.as_dict(), case_attributes=log.case_columns)


def test_summary_exact() -> None:
    row = stats.summary(L1).row(0)
    assert row == {
        "cases": 6, "events": 23, "activities": 5, "variants": 3,
        "min_length": 3.0, "median_length": 4.0, "mean_length": 23 / 6, "p95_length": 4.0, "max_length": 4.0,
    }  # fmt: skip
    timed = stats.summary(REQ).row(0)
    assert timed["first_event"] == np.datetime64("2024-03-04T09:02")
    assert timed["last_event"] == np.datetime64("2024-03-14T09:00")
    assert timed["span"] == 10 * 86400 - 120
    assert timed["median_duration"] == pytest.approx(np.median(REQ.case_durations()))


def test_summary_of_empty_logs() -> None:
    assert stats.summary(EMPTY)["cases"].tolist() == [0]
    row = stats.summary(TIMED_EMPTY).row(0)
    assert np.isnat(row["first_event"])
    assert np.isnan(row["median_duration"])
    assert np.isnan(row["span"])


def test_activity_frequency_exact() -> None:
    table = stats.activity_frequency(L1)
    assert table["activity"].tolist() == ["a", "d", "b", "c", "e"]
    assert table["events"].tolist() == [6, 6, 5, 5, 1]
    assert table["cases"].tolist() == [6, 6, 5, 5, 1]
    np.testing.assert_allclose(table["event_share"], np.array([6, 6, 5, 5, 1]) / 23)
    np.testing.assert_allclose(table["case_share"], np.array([6, 6, 5, 5, 1]) / 6)


@given(ist.event_logs(min_cases=1))
def test_activity_statistics_match_pandas(log: ia.EventLog) -> None:
    df = frame(log)
    table = stats.activity_frequency(log)
    events = df["activity"].value_counts()
    cases = df.groupby("activity")["case_id"].nunique()
    for row in table.rows():
        assert row["events"] == events[row["activity"]]
        assert row["cases"] == cases[row["activity"]]
    assert table["event_share"].sum() == pytest.approx(1)

    df["index"] = df.groupby("case_id").cumcount()
    size = df.groupby("case_id")["activity"].transform("size")
    df["relative"] = (df["index"] / (size - 1)).fillna(0)
    means = df.groupby("activity")[["index", "relative"]].mean()
    for row in stats.activity_position(log).rows():
        assert row["mean_index"] == pytest.approx(means.loc[row["activity"], "index"])
        assert row["mean_position"] == pytest.approx(means.loc[row["activity"], "relative"])

    per = df.groupby(["case_id", "activity"]).size()
    for row in stats.rework(log).rows():
        counts = per.xs(row["activity"], level="activity")
        assert row["rework_cases"] == (counts > 1).sum()
        assert row["repetitions"] == (counts - 1).sum()
        assert row["rework_rate"] == pytest.approx((counts > 1).mean())
    by_case = (per - 1).groupby("case_id").sum()
    assert stats.rework(log, by="case")["repetitions"].tolist() == by_case.tolist()
    assert stats.rework_rate(log) == pytest.approx((by_case > 0).mean())

    follows = df["activity"].eq(df.groupby("case_id")["activity"].shift())
    loops = df[follows].groupby("activity")
    found = {r["activity"]: (r["frequency"], r["cases"]) for r in stats.self_loops(log).rows()}
    assert found == {a: (len(g), g["case_id"].nunique()) for a, g in loops}


def test_start_end_activities_and_ties() -> None:
    log = ia.EventLog.from_text("ab*2, ba*2, c")
    assert stats.start_activities(log).to_dict() == {
        "activity": ["a", "b", "c"], "cases": [2, 2, 1], "share": [0.4, 0.4, 0.2],
    }  # fmt: skip
    assert stats.end_activities(log)["activity"].tolist() == ["a", "b", "c"]
    assert dict(ia.DFG.from_log(REQ).end_activities)["pay compensation"] == 3
    assert stats.end_activities(REQ)["cases"].tolist() == [3, 3]


def test_rework_rejects_unknown_grouping() -> None:
    with pytest.raises(ia.OptionError, match="`by` must be one of"):
        stats.rework(L1, by="week")  # type: ignore[arg-type]


def test_variants_table() -> None:
    table = stats.variants(L1)
    assert table["cases"].tolist() == [3, 2, 1]
    assert stats.variants(L1, k=2) == table.head(2)
    assert stats.variants(L1, k=99) == table
    assert stats.variants(L1, k=0).columns == table.columns
    with pytest.raises(ia.OptionError, match="`k`"):
        stats.variants(L1, k=-1)
    with pytest.raises(ia.PieceError, match="`k`"):
        stats.variants(L1, k="2")  # type: ignore[call-overload]
    assert table["cumulative_share"].tolist() == pytest.approx([0.5, 5 / 6, 1])
    assert table["length"].tolist() == [4, 4, 3]
    assert "median_duration" not in table
    timed = stats.variants(REQ)
    expected = pd.Series(REQ.case_durations()).groupby(REQ.variant_index).median()
    np.testing.assert_allclose(timed["median_duration"], expected)


def test_variant_coverage() -> None:
    assert [stats.variant_coverage(L1, k=k) for k in (0, 1, 2, 3, 99)] == pytest.approx(
        [0, 0.5, 5 / 6, 1, 1]
    )
    assert np.isnan(stats.variant_coverage(EMPTY))
    with pytest.raises(ia.OptionError, match="at least 0"):
        stats.variant_coverage(L1, k=-1)


def test_case_table() -> None:
    table = stats.case_table(REQ)
    assert table.columns == (
        "case_id", "start", "end", "duration", "length", "variant_index", "channel", "tier",
    )  # fmt: skip
    grouped = frame(REQ).groupby("case_id")["timestamp"]
    assert table["start"].tolist() == grouped.min().to_numpy().tolist()
    assert table["end"].tolist() == grouped.max().to_numpy().tolist()
    np.testing.assert_allclose(
        table["duration"], (grouped.max() - grouped.min()).dt.total_seconds()
    )
    assert stats.case_table(L1).columns == ("case_id", "length", "variant_index")


def test_case_table_keeps_clashing_attributes() -> None:
    log = ia.EventLog.from_traces(
        ["ab", "a"], case_attributes={"length": [9, 8], "duration": [1, 2]}
    )
    table = stats.case_table(log)
    assert table["length"].tolist() == [2, 1]
    assert table["length_attr"].tolist() == [9, 8]
    assert table["duration"].tolist() == [1, 2]


def test_quantiles() -> None:
    q = [0.1, 0.5, 0.9]
    table = stats.duration_quantiles(REQ, q=q)
    np.testing.assert_allclose(table["duration"], pd.Series(REQ.case_durations()).quantile(q))
    assert stats.length_quantiles(L1, q=(0, 1))["length"].tolist() == [3, 4]
    assert np.isnan(stats.length_quantiles(EMPTY)["length"]).all()
    with pytest.raises(ia.OptionError, match="between 0 and 1"):
        stats.length_quantiles(L1, q=[50])
    with pytest.raises(ia.PieceError, match="sequence of numbers"):
        stats.length_quantiles(L1, q="median")  # type: ignore[call-overload]


ALL_DEFAULT = [
    n
    for n in stats.__all__
    if n not in {"conversion", "drop_off", "funnel", "reaches", "time_between"}
]


@pytest.mark.parametrize("name", ALL_DEFAULT)
def test_every_statistic_handles_empty_single_and_shuffled_logs(name: str) -> None:
    func = getattr(stats, name)
    empty = func(TIMED_EMPTY)
    if isinstance(empty, ia.Table) and name not in {
        "summary",
        "duration_quantiles",
        "length_quantiles",
    }:
        assert empty.n_rows == 0
        assert empty.columns == func(REQ).columns
    func(ia.EventLog.from_text("a", start="2024-01-01"))
    first, second = func(REQ), func(shuffled(REQ))
    if isinstance(first, ia.Table):
        assert_table_equal(second, first)
    else:
        np.testing.assert_array_equal(second, first)


def test_durations_counts_and_shares_carry_units() -> None:
    steps = {"steps": ["decide"]}
    given: dict[str, dict[str, object]] = {"funnel": steps, "drop_off": {"goal": "decide"}}
    skip = {"conversion", "reaches", "time_between"}
    for name in set(stats.__all__) - skip:
        table = getattr(stats, name)(REQ, **given.get(name, {}))
        if not isinstance(table, ia.Table):
            continue
        for column in table.columns:
            unit = table.unit(column)
            if "duration" in column or column == "span":
                assert unit == "seconds", (name, column)
            elif "share" in column or "rate" in column:
                assert unit == "share", (name, column)
            elif column in {"cases", "events", "frequency", "pairs", "length"}:
                assert unit == "count", (name, column)
            assert column != "count", name
    marked = REQ.with_case_attr("share", np.arange(REQ.n_cases))
    assert stats.case_table(marked).unit("share") is None  # the user's column, not ours


def test_every_statistic_is_a_piece() -> None:
    for name in stats.__all__:
        assert type(getattr(stats, name)).__name__ == "PieceFactory", name


def test_hangul_labels() -> None:
    log = ia.EventLog.from_text("접수 심사 지급 *2, 접수 반려")
    assert stats.activity_frequency(log)["activity"].tolist()[0] == "접수"
    assert stats.funnel(log, steps=["접수", "지급"])["cases"].tolist() == [3, 2]
    assert stats.directly_follows(log)["frequency"].tolist() == [2, 2, 1]
