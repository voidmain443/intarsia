"""Filters: exact results on toy logs and invariants."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import intarsia as ia
from intarsia import filters
from intarsia.testing import assert_log_equal
from intarsia.testing import strategies as ist

L1 = ia.datasets.simple("L1")
REQ = ia.datasets.request_handling()

# One representative configuration per filter; `amount` / `segment` come from ist.event_logs.
CONFIGS: dict[str, dict[str, Any]] = {
    "activities": {"drop": ["a", "b"]},
    "attribute": {"column": "amount", "keep": lambda x: x > 500},
    "between": {"start": "a", "end": "b"},
    "case_duration": {"min": "1h", "max": "2d"},
    "case_length": {"min": 2, "max": 5},
    "contains": {"eventually": ["a", "b"], "within": "1d"},
    "end_activities": {"keep": ["a", "b"]},
    "excludes": {"directly": ["a", "b"]},
    "outlier_cases": {"lower": 0.2, "upper": 0.8},
    "prefix": {"n": 3},
    "rare_activities": {"min_share": 0.5},
    "sample": {"frac": 0.5, "seed": 1},
    "since": {"activity": "b"},
    "start_activities": {"drop": "a"},
    "suffix": {"n": 2},
    "time_range": {"start": "2024-01-05", "end": "2024-01-20"},
    "top_variants": {"k": 2},
    "until": {"activity": "b", "inclusive": False},
    "variant_coverage": {"fraction": 0.5},
    "variants": {"keep": [0]},
    "where": {"events": lambda log: log["amount"] % 2 == 0},
}


def test_every_filter_has_a_configuration() -> None:
    assert set(CONFIGS) == set(filters.__all__)


def rebuilt(log: ia.EventLog) -> ia.EventLog:
    return ia.EventLog.from_columns(
        log.to_columns(case_attributes=True),
        **log.roles.as_dict(),
        case_attributes=log.case_columns,
    )


@pytest.mark.parametrize("name", sorted(CONFIGS))
@given(log=ist.event_logs(timestamps=True, attributes=True))
def test_filters_only_remove(name: str, log: ia.EventLog) -> None:
    log = log.with_column("row", np.arange(log.n_events))
    with ia.ignore_missing_activities():
        out = getattr(filters, name)(log, **CONFIGS[name])
    # The surviving rows are a subset of the original rows, unchanged and in order.
    assert (np.diff(out["row"]) > 0).all()
    for column in ("case_id", "activity", "timestamp", "amount"):
        assert out[column].tolist() == log[column][out["row"]].tolist()
    assert (out.case_lengths >= 1).all()
    assert set(out.labels.tolist()) == set(out.activities)
    assert_log_equal(rebuilt(out), out)


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_filters_accept_the_empty_log(name: str) -> None:
    empty = REQ.head(0).with_column("amount", np.empty(0, dtype=np.int64))
    with ia.ignore_missing_activities():
        assert getattr(filters, name)(empty, **CONFIGS[name]).n_cases == 0


@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("activities", {"drop": ["a", "zz"]}),
        ("between", {"start": "a", "end": "zz"}),
        ("contains", {"activity": "zz"}),
        ("contains", {"directly": ["a", ("b", "zz")]}),
        ("excludes", {"eventually": ["a", "zz"]}),
        ("start_activities", {"keep": "zz"}),
        ("end_activities", {"drop": ["zz"]}),
        ("since", {"activity": "zz"}),
        ("until", {"activity": "zz"}),
        ("variants", {"drop": [("a", "zz")]}),
    ],
)
def test_unknown_activities_warn_once(name: str, options: dict[str, Any]) -> None:
    with pytest.warns(ia.MissingActivityWarning, match="zz") as caught:
        getattr(filters, name)(L1, **options)
    assert len(caught) == 1
    assert str(caught[0].message).startswith(f"{name}(): ")


def test_sample_says_how_many_cases_there_are() -> None:
    log = ia.EventLog.from_text("ab, ac")
    assert filters.sample(log, n=2) == log
    with pytest.raises(ia.OptionError, match="at most 2, the number of cases in the log"):
        filters.sample(log, n=3)
    for options in ({}, {"n": 1, "frac": 0.5}, {"n": -1}, {"frac": 1.5}):
        with pytest.raises(ia.OptionError):
            filters.sample(log, **options)
    with pytest.raises(ia.PieceError):
        filters.sample(log, n="2")  # type: ignore[call-overload]


@given(ist.event_logs(), st.integers(0, 6))
def test_top_variants_bound(log: ia.EventLog, k: int) -> None:
    out = filters.top_variants(log, k=k)
    assert out.variants().n_rows == min(k, log.variants().n_rows)


@given(ist.event_logs(min_cases=1), st.floats(0, 1))
def test_variant_coverage_is_minimal(log: ia.EventLog, fraction: float) -> None:
    out = filters.variant_coverage(log, fraction=fraction)
    assert out.n_cases >= fraction * log.n_cases - 1e-6
    kept = np.bincount(out.variant_index)
    if kept.size:
        assert out.n_cases - kept[-1] < fraction * log.n_cases


@given(ist.event_logs())
def test_contains_and_excludes_are_complements(log: ia.EventLog) -> None:
    for options in ({"activity": "a"}, {"directly": ["a", "b"]}, {"eventually": ["a", "b", "a"]}):
        with ia.ignore_missing_activities():
            inside, outside = filters.contains(log, **options), filters.excludes(log, **options)
        ids = [*inside.case_ids.tolist(), *outside.case_ids.tolist()]
        assert sorted(ids) == log.case_ids.tolist()
    with ia.ignore_missing_activities():
        text = ["".join(t) for t in filters.contains(log, directly=["a", "b"]).to_traces()]
    assert all("ab" in t for t in text)
    assert len(text) == sum("ab" in "".join(t) for t in log.to_traces())


def test_contains_within() -> None:
    log = ia.EventLog.from_text("ab, axb", start="2024-01-01", step="1h")
    assert filters.contains(log, eventually=["a", "b"], within="1h").n_cases == 1
    with pytest.raises(ia.OptionError, match="exactly one"):
        filters.contains(log, activity="a", directly=["a", "b"])
    with pytest.raises(ia.OptionError, match="within"):
        filters.contains(log, activity="a", within="1h")
    with pytest.raises(ia.MissingRoleError):
        filters.contains(L1, eventually=["a", "b"], within="1h")


def test_variants_accepts_tuples_and_numbers() -> None:
    aed = ("a", "e", "d")
    assert filters.variants(L1, keep=aed).to_variants() == {aed: 1}
    assert filters.variants(L1, keep=[list("aed"), list("abcd")]).n_cases == 4
    assert filters.variants(L1, drop=[0, 2]).n_cases == 2
    assert_log_equal(filters.variants(L1, drop=[("d", "a")]), L1)  # never occurs
    with pytest.raises(ia.OptionError, match="exactly one of keep"):
        filters.variants(L1)
    with pytest.raises(ia.PieceError, match="list of variants"):
        filters.variants(L1, keep="aed")
    with pytest.raises(ia.PieceError, match="list of variants"):
        filters.variants(L1, keep=[1, "aed"])


def test_attribute_levels_and_values() -> None:
    assert filters.attribute(REQ, column="tier", drop="gold").case_ids.tolist() == [1, 2, 4, 6]
    assert filters.attribute(REQ, column="case_id", keep=[1, 2]).n_cases == 2
    assert filters.attribute(REQ, column="cost", keep=[50, 400]).n_events == 9
    assert filters.attribute(
        REQ, column="resource", keep="Teo", level="case"
    ).case_ids.tolist() == [3, 4, 5]
    assert filters.attribute(
        REQ, column="resource", drop="Teo", level="case"
    ).case_ids.tolist() == [1, 2, 6]
    with pytest.raises(ia.OptionError, match="once per case"):
        filters.attribute(REQ, column="tier", keep="gold", level="event")
    with pytest.raises(ia.ColumnNotFoundError, match="nope"):
        filters.attribute(REQ, column="nope", keep=1)
    with pytest.raises(ia.PieceError, match="boolean"):
        filters.attribute(REQ, column="cost", keep=lambda c: c)


def test_attribute_matches_missing_values() -> None:
    log = ia.EventLog.from_text("abc")
    for values in ([1.0, np.nan, 2.0], ["x", None, "y"]):
        marked = log.with_column("v", values)
        assert filters.attribute(marked, column="v", keep=[None]).to_traces() == [("b",)]
        assert filters.attribute(marked, column="v", drop=[None]).to_traces() == [("a", "c")]


def test_time_range_modes() -> None:
    pick = {
        mode: filters.time_range(
            REQ, start="2024-03-04", end="2024-03-07", mode=mode
        ).case_ids.tolist()
        for mode in ("contained", "intersecting", "started", "completed")
    }
    assert pick == {
        "contained": [1, 2], "intersecting": [1, 2, 3, 4], "started": [1, 2, 3, 4], "completed": [1, 2],
    }  # fmt: skip
    first, second = (
        filters.time_range(REQ, end="2024-03-08 09:20"),
        filters.time_range(REQ, start="2024-03-08 09:20"),
    )
    assert first.n_events + second.n_events == REQ.n_events  # half-open: no event twice
    assert_log_equal(filters.time_range(REQ), REQ)
    with pytest.raises(ia.OptionError, match="mode"):
        filters.time_range(REQ, mode="during")  # type: ignore[arg-type]
    with pytest.raises(ia.MissingRoleError):
        filters.time_range(L1, start="2024-01-01")


def test_case_filters_need_timestamps_only_for_time() -> None:
    with pytest.raises(ia.MissingRoleError):
        filters.case_duration(L1, min="1h")
    with pytest.raises(ia.MissingRoleError):
        filters.outlier_cases(L1)
    assert filters.outlier_cases(L1, metric="length", lower=0.0, upper=1.0) == L1


def test_trims() -> None:
    log = ia.EventLog.from_text("xaybzb, ba, a")
    assert filters.between(log, start="a", end="b").to_traces() == [("a", "y", "b")]
    assert filters.between(log, start="b", end="b").to_traces() == [("b", "z", "b")]
    assert filters.until(log, activity="b", inclusive=False).to_traces() == [
        ("x", "a", "y"),
        ("a",),
    ]
    assert filters.since(log, activity="b", inclusive=False).to_traces() == [("z", "b"), ("a",)]
    for func in (filters.prefix, filters.suffix):
        with pytest.raises(ia.OptionError, match="at least 1"):
            func(log, n=0)


def test_rare_activities() -> None:
    assert filters.rare_activities(L1, min_share=0.5).activities == ("a", "b", "c", "d")
    log = ia.EventLog.from_text("abbbbbbbb*2")
    assert filters.rare_activities(log, min_share=0.5).activities == ("a", "b")
    assert filters.rare_activities(log, min_share=0.5, of="events").activities == ("b",)


def test_where_variants_agree_and_validate() -> None:
    by_cases = filters.where(L1, cases=lambda log: log.case_lengths == 3)
    assert_log_equal(filters.where(L1, traces=lambda t: len(t) == 3), by_cases)
    assert_log_equal(filters.where(L1, cases=L1.case_lengths == 3), by_cases)
    with pytest.raises(ia.OptionError, match="exactly one"):
        filters.where(L1)
    with pytest.raises(ia.PieceError, match="needs a function"):
        filters.where(L1, traces="abcd")  # type: ignore[call-overload]
    assert filters.suffix(L1, n=10**30) == filters.prefix(L1, n=10**30) == L1


def test_filters_compose_and_pickle() -> None:
    flow = filters.contains(activity="decide") | filters.top_variants(k=2) | filters.prefix(n=2)
    again = pickle.loads(pickle.dumps(flow))
    assert again == flow
    expected = filters.prefix(
        filters.top_variants(filters.contains(REQ, activity="decide"), k=2), n=2
    )
    assert_log_equal(REQ | again, expected)


def test_hangul_and_single_event() -> None:
    log = ia.EventLog.from_text("접수 심사 지급 *2, 접수 반려")
    assert filters.excludes(log, activity="반려").n_cases == 2
    assert filters.between(ia.EventLog.from_text("a"), start="a", end="a").n_cases == 0
