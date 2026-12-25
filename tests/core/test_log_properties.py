"""Property-based tests of EventLog invariants."""

from __future__ import annotations

import itertools
import pickle

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

import intarsia as ia
from intarsia.testing import assert_log_equal
from intarsia.testing import strategies as ist

trace_lists = st.lists(ist.traces(), max_size=10)
logs = ist.event_logs()
rich_logs = ist.event_logs(attributes=True)


def check_invariants(log: ia.EventLog) -> None:
    """The canonical layout, as documented."""
    n, m = log.n_cases, log.n_events
    assert log.offsets.shape == (n + 1,)
    assert log.offsets[0] == 0
    assert log.offsets[-1] == m
    assert (log.case_lengths >= 1).all()  # no empty cases
    assert log.case_lengths.sum() == m
    assert log.case_ids.shape == (n,)
    assert (log.case_ids[1:] > log.case_ids[:-1]).all()  # sorted, unique
    assert log.case_index.shape == log.activity_codes.shape == log.labels.shape == (m,)
    assert (np.diff(log.case_index) >= 0).all()
    assert log.activities == tuple(sorted(set(log.activities)))
    assert set(np.unique(log.activity_codes).tolist()) == set(range(len(log.activities)))  # compact
    assert log.labels.tolist() == [log.activities[c] for c in log.activity_codes.tolist()]
    if log.has_timestamps and m:
        same_case = log.case_index[1:] == log.case_index[:-1]
        assert (np.diff(log.timestamps)[same_case] >= np.timedelta64(0, "ns")).all()
        assert not np.isnat(log.timestamps).any()
    for name in log.columns:
        assert log[name].shape == (m,)
        assert not log[name].flags.writeable
    for name in log.case_columns:
        assert log.case_attr(name).shape == (n,)


@given(trace_lists)
def test_from_traces_to_traces_roundtrip(traces: list[tuple[str, ...]]) -> None:
    log = ia.EventLog.from_traces(traces)
    check_invariants(log)
    assert log.to_traces() == traces
    assert [t.activities for t in log] == traces
    assert ia.EventLog.from_traces(log.to_traces()) == log


@given(trace_lists)
def test_variants_roundtrip_and_counts(traces: list[tuple[str, ...]]) -> None:
    log = ia.EventLog.from_traces(traces)
    variants = log.to_variants()
    assert sum(variants.values()) == len(traces)
    assert set(variants) == set(traces)
    assert all(variants[t] == traces.count(t) for t in variants)
    keys = [(-count, variant) for variant, count in variants.items()]
    assert keys == sorted(keys)  # count descending, then lexicographic
    table = log.variants()
    assert [table["variant"][i] for i in log.variant_index.tolist()] == traces
    rebuilt = ia.EventLog.from_variants(variants)
    assert rebuilt.to_variants() == variants
    assert sorted(rebuilt.to_traces()) == sorted(traces)


@given(rich_logs, st.randoms(use_true_random=False))
def test_canonical_form_ignores_input_row_order(log: ia.EventLog, random: object) -> None:
    check_invariants(log)
    columns = log.to_columns(case_attributes=True)
    order = np.arange(log.n_events)
    if log.has_timestamps:
        random.shuffle(order)  # type: ignore[attr-defined]
        # rows with equal (case, timestamp) keep their relative order: that order is content
        keys = np.stack([log.case_index, log.timestamps.view(np.int64)], axis=1)[order]
        _, group = np.unique(keys, axis=0, return_inverse=True)
        for g in np.unique(group):
            slots = np.flatnonzero(group.ravel() == g)
            order[slots] = np.sort(order[slots])
    else:
        # without timestamps the order inside a case is content: only interleave the cases
        cases = [list(np.flatnonzero(log.case_index == c)) for c in range(log.n_cases)]
        merged = []
        while any(cases):
            pick = random.choice([c for c in cases if c])  # type: ignore[attr-defined]
            merged.append(pick.pop(0))
        order = np.array(merged, dtype=np.intp)
    shuffled = ia.EventLog.from_columns(
        {name: values[order] for name, values in columns.items()},
        **log.roles.as_dict(),  # type: ignore[arg-type]
        case_attributes=log.case_columns,
    )
    assert_log_equal(shuffled, log)
    assert shuffled.fingerprint() == log.fingerprint()
    assert hash(shuffled) == hash(log)


@given(rich_logs)
def test_exports_rebuild_an_equal_log(log: ia.EventLog) -> None:
    roles = log.roles.as_dict()
    full = log.to_columns(case_attributes=True)
    assert_log_equal(ia.EventLog.from_columns(full, **roles, case_attributes=log.case_columns), log)  # type: ignore[arg-type]
    records = log.to_records(raw=True)
    if records:
        assert_log_equal(
            ia.EventLog.from_records(records, **roles, case_attributes=log.case_columns), log
        )  # type: ignore[arg-type]
    clone = pickle.loads(pickle.dumps(log))
    assert_log_equal(clone, log)
    assert clone.fingerprint() == log.fingerprint()


@given(rich_logs, st.data())
def test_filter_laws(log: ia.EventLog, data: st.DataObject) -> None:
    n, m = log.n_cases, log.n_events
    mask_a = np.array(data.draw(st.lists(st.booleans(), min_size=m, max_size=m)), dtype=bool)
    mask_b = np.array(data.draw(st.lists(st.booleans(), min_size=m, max_size=m)), dtype=bool)
    assert log.filter_events(np.ones(m, bool)) == log
    filtered = log.filter_events(mask_a)
    check_invariants(filtered)
    assert filtered.n_events == int(mask_a.sum())
    assert filtered.n_cases == len(set(log.case_index[mask_a].tolist()))
    assert filtered.labels.tolist() == log.labels[mask_a].tolist()
    assert filtered.activities == tuple(sorted(set(log.labels[mask_a].tolist())))
    # filtering twice equals filtering once with the conjunction
    assert filtered.filter_events(mask_b[mask_a]) == log.filter_events(mask_a & mask_b)
    assert filtered.filter_events(np.ones(filtered.n_events, bool)) == filtered  # idempotent

    cases = np.array(data.draw(st.lists(st.booleans(), min_size=n, max_size=n)), dtype=bool)
    by_case = log.filter_cases(cases)
    check_invariants(by_case)
    assert by_case.case_ids.tolist() == log.case_ids[cases].tolist()
    assert by_case.to_traces() == [
        t for t, keep in zip(log.to_traces(), cases, strict=True) if keep
    ]
    assert by_case == log.filter_events(cases[log.case_index])  # a case mask is an event mask
    assert by_case == log.take_cases(np.flatnonzero(cases))
    for name in log.case_columns:
        assert by_case.case_attr(name).tolist() == log.case_attr(name)[cases].tolist()


@given(rich_logs, st.data())
def test_concat_laws(log: ia.EventLog, data: st.DataObject) -> None:
    n = log.n_cases
    cases = np.array(data.draw(st.lists(st.booleans(), min_size=n, max_size=n)), dtype=bool)
    left, right = log.filter_cases(cases), log.filter_cases(~cases)
    # a partition of the cases concatenates back to the log, in any order
    assert_log_equal(ia.concat([left, right]), log)
    assert_log_equal(ia.concat([right, left]), log)
    assert ia.concat([log]) == log
    empty = log.filter_cases(np.zeros(n, bool))
    assert ia.concat([log, empty]) == log
    # associativity
    thirds = np.array(
        data.draw(st.lists(st.integers(0, 2), min_size=n, max_size=n)), dtype=np.int64
    )
    a, b, c = (log.filter_cases(thirds == k) for k in range(3))
    assert (
        ia.concat([ia.concat([a, b]), c])
        == ia.concat([a, ia.concat([b, c])])
        == ia.concat([a, b, c])
    )
    # keys keep colliding logs apart and remember where each case came from
    doubled = ia.concat([log, log], keys=["x", "y"])
    check_invariants(doubled)
    assert (doubled.n_cases, doubled.n_events) == (2 * n, 2 * log.n_events)
    parts = doubled.split_by("source")
    if n:
        assert parts["x"].to_traces() == parts["y"].to_traces()
        assert sorted(parts["x"].to_traces()) == sorted(log.to_traces())
    assert sorted(doubled.to_variants().items()) == sorted(
        (v, 2 * c) for v, c in log.to_variants().items()
    )


@given(logs, st.integers(0, 2**32 - 1))
def test_sampling_laws(log: ia.EventLog, seed: int) -> None:
    n = log.n_cases
    assert log.sample(n, seed=seed) == log
    k = n // 2
    sample = log.sample(k, seed=seed)
    check_invariants(sample)
    assert sample == log.sample(k, seed=seed)
    assert sample.n_cases == k
    assert set(sample.case_ids.tolist()) <= set(log.case_ids.tolist())
    assert all(
        sample.trace(case_id=c).activities == log.trace(case_id=c).activities
        for c in sample.case_ids.tolist()
    )
    if n:
        boot = log.sample(n + 3, seed=seed, replace=True)
        check_invariants(boot)
        assert boot.n_cases == n + 3
        assert set(boot.to_traces()) <= set(log.to_traces())


@given(rich_logs)
def test_fingerprint_follows_equality(log: ia.EventLog) -> None:
    assert log.fingerprint() == log.head(log.n_cases).fingerprint()
    if log.n_cases > 1:
        assert log.fingerprint() != log.head(log.n_cases - 1).fingerprint()
    if log.n_events:
        changed = log.with_column("amount", log["amount"] + 1)
        assert changed != log
        assert changed.fingerprint() != log.fingerprint()
        renamed = log.map_activities({log.activities[0]: "zzz"})
        assert renamed.fingerprint() != log.fingerprint()
    assert log.with_column("amount", log["amount"].copy()).fingerprint() == log.fingerprint()


@given(logs)
def test_split_by_partitions_the_events(log: ia.EventLog) -> None:
    parts = log.split_by("activity")
    assert list(parts) == list(log.activities)
    assert sum(p.n_events for p in parts.values()) == log.n_events
    for label, part in parts.items():
        check_invariants(part)
        assert part.activities == (label,)


@given(logs)
def test_map_activities_laws(log: ia.EventLog) -> None:
    assert log.map_activities(lambda a: a) == log
    upper = log.map_activities(str.upper)
    check_invariants(upper)
    assert upper.to_traces() == [tuple(a.upper() for a in t) for t in log.to_traces()]
    assert upper.map_activities(str.lower) == log
    merged = log.map_activities(lambda a: "x")
    check_invariants(merged)
    assert merged.case_lengths.tolist() == log.case_lengths.tolist()


@given(ist.event_logs(timestamps=True))
def test_durations_match_a_python_reference(log: ia.EventLog) -> None:
    durations = log.case_durations()
    for trace, seconds in zip(log, durations.tolist(), strict=True):
        ts = trace.timestamps
        assert seconds == (ts[-1] - ts[0]) / np.timedelta64(1, "s") >= 0
        assert trace.duration == seconds


@given(logs)
def test_dfg_matches_a_python_reference(log: ia.EventLog) -> None:
    dfg = ia.DFG.from_log(log)
    edges: dict[tuple[str, str], int] = {}
    starts: dict[str, int] = {}
    ends: dict[str, int] = {}
    counts: dict[str, int] = {}
    for trace in log.to_traces():
        starts[trace[0]] = starts.get(trace[0], 0) + 1
        ends[trace[-1]] = ends.get(trace[-1], 0) + 1
        for a in trace:
            counts[a] = counts.get(a, 0) + 1
        for a, b in itertools.pairwise(trace):
            edges[a, b] = edges.get((a, b), 0) + 1
    assert dict(dfg.edges) == edges
    assert dict(dfg.start_activities) == starts
    assert dict(dfg.end_activities) == ends
    assert dict(dfg.activity_counts) == counts
    assert dfg.n_cases == log.n_cases
    assert dfg.activities == log.activities
    probabilities = dfg.probabilities()
    for node in (*dfg.activities, ia.DFG.START):
        out = [p for (a, _), p in probabilities.items() if a == node]
        if out:
            assert abs(sum(out) - 1.0) < 1e-9
