"""Organizational mining, checked against pandas and by hand."""

from __future__ import annotations

from collections import Counter
from itertools import combinations, pairwise
from typing import TYPE_CHECKING

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import intarsia as ia
from intarsia import org
from intarsia.testing import assert_table_equal

if TYPE_CHECKING:
    import pandas as pd
else:  # the oracle of these tests
    pd = pytest.importorskip("pandas")

REQ = ia.datasets.request_handling()


@st.composite
def resource_logs(draw: st.DrawFn) -> ia.EventLog:
    """Small logs with resources (some missing) and start timestamps."""
    n = draw(st.integers(0, 25))
    column = lambda values: draw(st.lists(values, min_size=n, max_size=n))  # noqa: E731
    end = np.datetime64("2024-01-01", "ns") + np.array(
        column(st.integers(0, 500)), dtype="timedelta64[s]"
    )
    work = np.array(column(st.integers(0, 100)), dtype="timedelta64[s]")
    return ia.EventLog.from_columns(
        {
            "case_id": np.array(column(st.integers(0, 4)), dtype=np.int64),
            "activity": column(st.sampled_from("abc")),
            "timestamp": end,
            "start_timestamp": end - work,
            "resource": np.array(column(st.sampled_from(["Kim", "이", "Zoe", None])), dtype=object),
        }
    )


@given(resource_logs(), st.booleans())
def test_handover_matches_brute_force(log: ia.EventLog, include_self: bool) -> None:
    pairs: Counter[tuple[str, str]] = Counter()
    cases: Counter[tuple[str, str]] = Counter()
    for trace in log:
        who = trace["resource"].tolist()
        found = [(a, b) for a, b in pairwise(who) if a and b and (include_self or a != b)]
        pairs.update(found)
        cases.update(set(found))
    table = org.handover_of_work(log, include_self=include_self)
    keys = list(zip(table["source"].tolist(), table["target"].tolist(), strict=True))
    assert dict(zip(keys, table["frequency"].tolist(), strict=True)) == pairs
    assert dict(zip(keys, table["cases"].tolist(), strict=True)) == cases
    matrix = org.handover_matrix(log, include_self=include_self)
    for row in matrix.rows():
        for target in matrix.columns[1:]:
            assert row[target] == pairs[row["source"], target]


@given(resource_logs())
def test_working_together_matches_brute_force(log: ia.EventLog) -> None:
    teams = [{r for r in t["resource"].tolist() if r} for t in log]
    expected = Counter(pair for team in teams for pair in combinations(sorted(team), 2))
    table = org.working_together(log)
    got = {(r["resource_a"], r["resource_b"]): r for r in table.rows()}
    assert {k: r["cases"] for k, r in got.items()} == expected
    for (a, b), row in got.items():
        assert row["jaccard"] == pytest.approx(row["cases"] / sum(a in t or b in t for t in teams))


@given(resource_logs())
def test_workload_and_summary_match_references(log: ia.EventLog) -> None:
    df = pd.DataFrame(log.to_columns())
    df = df[df["resource"].notna()]
    workload = org.resource_workload(log)
    summary = org.resource_summary(log)
    assert workload["resource"].tolist() == summary["resource"].tolist()
    assert sorted(workload["resource"].tolist()) == sorted(df["resource"].unique())
    for load, info in zip(workload.rows(), summary.rows(), strict=True):
        own = df[df["resource"] == load["resource"]]
        assert load["events"] == info["events"] == len(own)
        assert load["cases"] == info["cases"] == own["case_id"].nunique()
        assert info["activities"] == own["activity"].nunique()
        assert info["main_share"] == pytest.approx(own["activity"].value_counts().max() / len(own))
        assert info["first_event"] == own["timestamp"].min().to_datetime64()
        assert info["last_event"] == own["timestamp"].max().to_datetime64()
        begin, end = (
            ((own[c] - pd.Timestamp("2023-12-31")).dt.total_seconds()).astype(int)
            for c in ("start_timestamp", "timestamp")
        )
        assert load["service_time"] == pytest.approx((end - begin).sum())
        busy = {s for a, b in zip(begin, end, strict=True) for s in range(a, b)}
        assert load["busy_time"] == pytest.approx(len(busy))


def test_resource_activity_matrix() -> None:
    table = org.resource_activity_matrix(REQ)
    df = pd.DataFrame(REQ.to_columns())
    expected = pd.crosstab(df["resource"], df["activity"])
    assert table["resource"].tolist() == expected.index.tolist()
    for name in REQ.activities:
        assert table[name].tolist() == expected[name].tolist()
    rows = org.resource_activity_matrix(REQ, normalize="resource")
    np.testing.assert_allclose(sum(rows[a] for a in REQ.activities), 1)
    columns = org.resource_activity_matrix(REQ, normalize="activity")
    assert all(columns[a].sum() == pytest.approx(1) for a in REQ.activities)
    clash = REQ.map_activities({"decide": "resource"})
    with pytest.raises(ia.SchemaError, match="rename the value"):
        org.resource_activity_matrix(clash)


def team_log() -> ia.EventLog:
    """Two clerks (mostly a, b), two reviewers (mostly c) and one all-rounder."""
    work = {"c1": "aaabbb", "c2": "aabbbb", "r1": "cccc", "r2": "ccca", "x": "ddd"}
    rows = [(who, label, who) for who, labels in work.items() for label in labels]
    return ia.EventLog.from_records(rows, columns=["case_id", "activity", "resource"])


def test_roles_groups_similar_profiles() -> None:
    table = org.roles(team_log())
    groups: dict[int, set[str]] = {}
    for row in table.rows():
        groups.setdefault(row["role"], set()).add(row["resource"])
    assert groups == {0: {"c1", "c2"}, 1: {"r1", "r2"}, 2: {"x"}}
    assert table["main_activity"].tolist() == ["b", "b", "c", "c", "d"]


def test_roles_parameters() -> None:
    log = team_log()
    assert set(org.roles(log, similarity=1.0)["role"].tolist()) == {0, 1, 2, 3, 4}
    for k in (1, 2, 3, 5):
        assert len(set(org.roles(log, n_roles=k)["role"].tolist())) == k
    assert len(set(org.roles(log, n_roles=99)["role"].tolist())) == 5
    for bad in ({"similarity": 2}, {"n_roles": 0}):
        with pytest.raises(ia.OptionError):
            org.roles(log, **bad)


def test_average_linkage_matches_scipy() -> None:
    hierarchy = pytest.importorskip("scipy.cluster.hierarchy")
    from intarsia.org._resources import _average_linkage

    counts = np.random.default_rng(3).integers(0, 50, size=(40, 6))
    tree = hierarchy.linkage(counts, method="average", metric="cosine")
    for k in (2, 5, 12, 30):
        expected = hierarchy.fcluster(tree, k, criterion="maxclust")
        got = _average_linkage(counts, 0.0, k)
        pairs = set(zip(got.tolist(), expected.tolist(), strict=True))
        assert len(pairs) == k == len(set(got.tolist()))


ALL = sorted(org.__all__)


@pytest.mark.parametrize("name", ALL)
def test_order_independence_empty_and_missing_role(name: str) -> None:
    func = getattr(org, name)
    order = np.random.default_rng(1).permutation(REQ.n_events)
    data = {k: v[order] for k, v in REQ.to_columns().items()}
    assert_table_equal(func(ia.EventLog.from_columns(data)), func(REQ))
    assert func(REQ.head(0)).n_rows == 0
    assert func(REQ.head(1)).n_rows >= 1
    nobody = REQ.with_column("resource", [None] * REQ.n_events)
    assert func(nobody).n_rows == 0
    with pytest.raises(ia.MissingRoleError, match="resource"):
        func(ia.datasets.simple("L1"))


def test_integer_resources_become_labels() -> None:
    log = ia.EventLog.from_columns({"case_id": [1, 1], "activity": ["a", "b"], "resource": [10, 9]})
    assert org.handover_of_work(log).row(0)["source"] == "10"
