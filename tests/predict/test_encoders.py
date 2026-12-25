"""Encodings: no leakage, equal to pandas, consistent between training and test."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import intarsia as ia
from intarsia import predict as ip
from intarsia.testing import strategies as ist

DAY = 86_400


@st.composite
def rich_logs(draw: Any, activities: str = "abcd") -> list[list[dict[str, Any]]]:
    """Cases as lists of events with overlapping work, costs with gaps, and a resource."""
    event = st.fixed_dictionaries(
        {
            "activity": st.sampled_from(list(activities)),
            "gap": st.integers(0, 2 * DAY),
            "work": st.integers(0, 5 * DAY) | st.none(),
            "cost": st.floats(-1e6, 1e6) | st.none(),
            "who": st.sampled_from(["kim", "lee", None]),
        }
    )
    return draw(st.lists(st.lists(event, min_size=1, max_size=6), min_size=1, max_size=5))


def build(cases: list[list[dict[str, Any]]], tiers: list[str] | None = None) -> ia.EventLog:
    base, rows = np.datetime64("2024-01-01", "ns"), []
    for i, events in enumerate(cases):
        at = i * 1000
        for e in events:
            at += e["gap"]
            begin = None if e["work"] is None else base + np.timedelta64(at - e["work"], "s")
            rows.append(
                (i, e["activity"], base + np.timedelta64(at, "s"), begin, e["cost"], e["who"],
                 tiers[i] if tiers else "t")
            )  # fmt: skip
    names = ["case_id", "activity", "timestamp", "start_timestamp", "cost", "who", "tier"]
    data = {n: [r[j] for r in rows] for j, n in enumerate(names)}
    data["cost"] = np.array([np.nan if c is None else c for c in data["cost"]], dtype=float)
    data["start_timestamp"] = np.array(
        [np.datetime64("NaT", "ns") if s is None else s for s in data["start_timestamp"]],
        dtype="datetime64[ns]",
    )
    return ia.EventLog.from_columns(data, case_attributes=["tier"])


ALL = [
    ip.LastState(k=3, unknown="indicator"),
    ip.Bag(),
    ip.Bag(binary=True, unknown="indicator"),
    ip.NGrams(n=2),
    ip.NGrams(n=3, min_count=2),
    ip.Aggregate(numeric="cost", categorical="who", unknown="indicator"),
    ip.IndexBased(length=4, columns=["cost", "who"]),
    ip.IndexBased(),
    ip.Sequence(time=True, columns=["cost", "who"]),
    ip.Sequence(length=2, pad="right"),
    ip.LastState() + ip.Aggregate(numeric="cost") + ip.CaseAttributes("tier"),
]


@given(rich_logs(), rich_logs(), rich_logs(), st.data())
def test_the_future_never_changes_the_features(
    train: Any, cases: Any, futures: Any, data: Any
) -> None:
    """Replace everything after a cut; the rows of the prefixes up to the cut stay the same."""
    cuts = [data.draw(st.integers(1, len(c))) for c in cases]
    other = [
        c[:k] + futures[i % len(futures)] for i, (c, k) in enumerate(zip(cases, cuts, strict=True))
    ]
    past, log, altered = build(train), build(cases), build(other)
    same_a = log.positions < np.array(cuts)[log.case_index]
    same_b = altered.positions < np.array(cuts)[altered.case_index]
    for encoder in ALL:
        fitted = encoder.fit(past)
        a, b = fitted.transform(log), fitted.transform(altered)
        assert np.array_equal(a.X[same_a], b.X[same_b]), encoder
        assert a.prefix_lengths[same_a].tolist() == b.prefix_lengths[same_b].tolist()
    for model in (ip.Markov(order=2), ip.TransitionSystem(state="set"), ip.Ridge()):
        fitted_model = model.fit(past)
        a, b = fitted_model.predict(log), fitted_model.predict(altered)
        if model.kind == "classification":
            assert a[same_a].tolist() == b[same_b].tolist()
        else:  # a matrix product may round differently when other rows change
            np.testing.assert_allclose(a[same_a], b[same_b], rtol=1e-9, atol=1e-6)


@given(rich_logs(), rich_logs(activities="bcdxyz"))
def test_plain_and_prefix_logs_give_the_same_rows(train: Any, cases: Any) -> None:
    log = build(cases)
    made = ip.prefixes(log)
    for encoder in ALL:
        fitted = encoder.fit(build(train))
        a, b = fitted.transform(log), fitted.transform(made)
        assert np.array_equal(a.X, b.X), encoder
        assert a.case_ids.tolist() == b.case_ids.tolist()
        assert a.names == b.names == fitted.names
        assert a.X.shape[0] == log.n_events == len(a)
        assert a.X.shape[-1] == len(a.names) == len(set(a.names))
        assert np.isfinite(a.X).all()
        assert not a.X.flags.writeable


@given(rich_logs())
def test_aggregate_equals_pandas(cases: Any) -> None:
    pd = pytest.importorskip("pandas")
    log = build(cases)
    features = ip.Aggregate(numeric="cost", categorical="who").fit_transform(log)
    df = pd.DataFrame({c: log[c] for c in log.columns})
    group = df.groupby("case_id")
    expected = {"length": group.cumcount() + 1}
    for a in log.activities:
        expected[f"count({a})"] = (df.activity == a).groupby(df.case_id).cumsum()
    begin = df.start_timestamp.fillna(df.timestamp)
    begin = np.minimum(begin, df.timestamp).groupby(df.case_id).cummin()
    expected["elapsed"] = (df.timestamp - begin).dt.total_seconds()
    expected["since_previous"] = group.timestamp.diff().dt.total_seconds().fillna(0)
    expected["hour"], expected["weekday"] = df.timestamp.dt.hour, df.timestamp.dt.day_of_week
    window = group.cost.expanding()
    for name in ("mean", "min", "max", "sum"):
        expected[f"{name}(cost)"] = getattr(window, name)().fillna(0).to_numpy()
    expected["std(cost)"] = [
        np.nan_to_num(np.std(c[~np.isnan(c)])) if (~np.isnan(c)).any() else 0.0
        for c in (
            df.cost[(df.case_id == i) & (df.index <= j)].to_numpy()
            for j, i in enumerate(df.case_id)
        )
    ]
    expected["cost[-1]"] = df.cost.fillna(0)
    for who in sorted(set(df.who.dropna())):
        expected[f"who[-1]={who}"] = (df.who == who) * 1.0
    assert set(features.names) == set(expected)
    for name in features.names:
        np.testing.assert_allclose(
            features[name],
            np.asarray(expected[name], dtype=float),
            rtol=1e-7,
            atol=1e-3,
            err_msg=name,
        )


@given(ist.event_logs(min_cases=1), st.integers(1, 4))
def test_position_encodings_equal_brute_force(log: ia.EventLog, k: int) -> None:
    seen = [t[:j] for t in log.to_traces() for j in range(1, len(t) + 1)]
    last = ip.LastState(k=k).fit_transform(log)
    index = ip.IndexBased(length=k).fit_transform(log)
    grams = ip.NGrams(n=k).fit_transform(log)
    bag = ip.Bag().fit_transform(log)
    left = ip.Sequence(length=k).fit_transform(log)
    right = ip.Sequence(length=k, pad="right").fit_transform(log)
    for row, prefix in enumerate(seen):
        for j in range(1, k + 1):
            for a in log.activities:
                assert last[f"activity[-{j}]={a}"][row] == (len(prefix) >= j and prefix[-j] == a)
                assert index[f"activity[{j - 1}]={a}"][row] == (
                    len(prefix) >= j and prefix[j - 1] == a
                )
        for a in log.activities:
            assert bag[f"count({a})"][row] == prefix.count(a)
        runs = [prefix[i : i + k] for i in range(len(prefix) - k + 1)]
        assert grams.X[row].sum() == len(runs)
        for run in runs:
            assert grams[f"ngram({' → '.join(run)})"][row] == runs.count(run)
        codes = [log.activities.index(a) + 2 for a in prefix[-k:]]
        padding = [0] * (k - len(codes))
        assert left.X[row, :, 0].tolist() == padding + codes
        assert right.X[row, :, 0].tolist() == codes + padding


def test_unknown_values() -> None:
    train = ia.EventLog.from_traces(["ab"], case_attributes={"tier": ["gold"]})
    test = ia.EventLog.from_traces(["az"], case_attributes={"tier": ["iron"]})
    for make, columns in (
        (lambda u: ip.LastState(unknown=u), 2),
        (lambda u: ip.Bag(unknown=u), 2),
        (lambda u: ip.IndexBased(length=2, unknown=u), 4),
        (lambda u: ip.CaseAttributes("tier", unknown=u), 1),
        (lambda u: ip.Aggregate(unknown=u), 3),
    ):
        ignored = make("ignore").fit(train).transform(test)
        assert ignored.X.shape[1] == columns
        marked = make("indicator").fit(train).transform(test)
        flags = [j for j, n in enumerate(marked.names) if "<unknown>" in n]
        assert flags
        assert marked.X[1, flags].sum() == 1
        assert np.delete(marked.X, flags, axis=1).tolist() == ignored.X.tolist()
        with pytest.raises(ia.SchemaError, match="not in the training log"):
            make("error").fit(train).transform(test)
        make("error").fit(train).transform(train)
    assert ip.Sequence().fit(train).transform(test).X[1, :, 0].tolist() == [2, 1]


def test_encode_and_features() -> None:
    log = ia.datasets.request_handling()
    features = ip.encode(log, method=["last_state", ip.Bag()], case_attributes="tier")
    assert features.encoder == (ip.LastState() + ip.Bag() + ip.CaseAttributes("tier")).fit(log)
    assert (log | ip.encode(method="ngrams", n=3)).names[0].count("→") == 2
    again = ip.encode(log, encoder=features.encoder)
    assert np.array_equal(again.X, features.X)
    table = features.table()
    assert table.columns == ("case_id", "prefix_length", *features.names)
    assert table.units["elapsed" if "elapsed" in table else "count(decide)"] == "count"
    tensor = ip.encode(log, method="sequence", length=3, time=True)
    assert tensor.table().columns == ("case_id", "prefix_length", "step", "activity", "elapsed", "since_previous")  # fmt: skip
    assert len(tensor.table()) == log.n_events * 3
    assert tensor["elapsed"].shape == (log.n_events, 3)
    # Bag and Aggregate share the counts: they appear once
    both = (ip.Bag() + ip.Aggregate()).fit(log)
    assert sorted(both.names) == sorted(ip.Aggregate().fit(log).names)
    assert np.array_equal(
        both.transform(log)["elapsed"], ip.Aggregate().fit_transform(log)["elapsed"]
    )


@pytest.mark.parametrize("library", ["pandas", "polars"])
def test_features_convert_to_dataframes(library: str) -> None:
    pytest.importorskip(library)
    features = ip.encode(ia.datasets.request_handling(), method="last_state")
    assert getattr(features, f"to_{library}")().shape == features.table().shape


def test_features_are_read_only_results_with_units() -> None:
    log = ia.datasets.request_handling()
    for subject in (log, ip.prefixes(log)):
        features = ip.encode(subject, method=["bag", "aggregate"], case_attributes="tier")
        for array in (features.X, features.case_ids, features.prefix_lengths):
            with pytest.raises(ValueError, match="read-only"):
                array[0] = array[1]
    assert isinstance(features, ia.Result)
    assert repr(features).startswith("Features(42 prefixes × 15 features · Bag() + ")
    assert str(features).startswith(repr(features) + "\n")
    assert "<table" in features._repr_html_()
    units = features.table().units
    assert units["elapsed"] == units["since_previous"] == "seconds"
    assert units["length"] == units["count(decide)"] == units["prefix_length"] == "count"
    assert "tier=gold" not in units
    assert "hour" not in units
    # a feature named like a unit-bearing one keeps the meaning of the encoder it comes from
    own = log.with_case_attr("elapsed", np.arange(log.n_cases))
    assert (ip.CaseAttributes("elapsed") + ip.Aggregate()).fit(own).units.get("elapsed") is None
    mine = np.zeros((1, 1))
    ip.Features(mine, ("x",), np.array([1]), np.array([1]), ip.Bag())
    assert mine.flags.writeable


def test_encoder_errors() -> None:
    log = ia.datasets.request_handling()
    with pytest.raises(ia.PieceError, match="not fitted"):
        ip.Bag().transform(log)
    with pytest.raises(ia.PieceError, match="fitted encoder"):
        ip.encode(log, encoder=ip.Bag())
    with pytest.raises(ia.OptionError, match="brings its own"):
        ip.encode(log, encoder=ip.Bag().fit(log), k=2)
    with pytest.raises(ia.OptionError, match="`method` must be"):
        ip.encode(log, method="magic")
    with pytest.raises(ia.PieceError, match="bag"):
        ip.encode(log, method="bag", k=2)
    with pytest.raises(ia.OptionError, match="single method"):
        ip.encode(log, method=["bag"], k=2)
    with pytest.raises(ia.OptionError, match="tensor"):
        ip.Bag() + ip.Sequence()
    with pytest.raises(ia.SchemaError, match="not numeric"):
        ip.encode(log, numeric="resource")
    with pytest.raises(ia.SchemaError, match="holds times"):
        ip.encode(log, numeric="timestamp")
    with pytest.raises(ia.ColumnNotFoundError):
        ip.encode(log, numeric="nope")
    with pytest.raises(ia.ColumnNotFoundError):
        ip.encode(log, case_attributes="nope")
    with pytest.raises(ia.MissingRoleError):
        ip.Aggregate().fit(log).transform(ia.EventLog.from_text("ab"))
    with pytest.raises(ia.MissingRoleError):
        ip.Aggregate(time=True).fit(ia.EventLog.from_text("ab"))
    with pytest.raises(ia.OptionError):
        ip.LastState(k=0)
    with pytest.raises(ia.OptionError):
        ip.Bag(unknown="maybe")


def test_params_repr_pickle() -> None:
    encoder = ip.LastState(k=3) + ip.Aggregate(numeric=["cost"])
    assert repr(encoder) == "LastState(k=3) + Aggregate(numeric='cost')"
    assert repr(ip.CaseAttributes("tier")) == "CaseAttributes('tier')"
    assert ip.CaseAttributes(["tier"]) == ip.CaseAttributes("tier")
    assert ip.LastState(k=3).get_params() == {"k": 3}
    assert ip.LastState().get_params(defaults=True) == {"k": 1, "unknown": "ignore"}
    assert ip.LastState().with_params(k=2) == ip.LastState(k=2)
    assert hash(ip.LastState(k=2)) == hash(ip.LastState().with_params(k=2))
    log = ia.datasets.request_handling()
    for each in ALL:
        fitted = each.with_params({}).fit(log.with_column("who", log.resources))
        assert pickle.loads(pickle.dumps(fitted)) == fitted != each
        assert not each.is_fitted
        assert not fitted.with_params({}).is_fitted


@pytest.mark.parametrize(
    "log", [ia.EventLog.from_text("a"), ia.EventLog.from_text("접수 심사 지급, 접수 반려")]
)
def test_single_events_and_hangul(log: ia.EventLog) -> None:
    empty = log.filter_cases(np.zeros(log.n_cases, dtype=bool))
    for method in ("last_state", "bag", "ngrams", "aggregate", "index", "sequence"):
        features = ip.encode(log, method=method)
        assert features.X.shape[0] == log.n_events
        none = features.encoder.transform(empty)
        assert none.X.shape == (0, *features.X.shape[1:])
        assert ip.encode(empty, method=method).X.shape[0] == 0
        assert ip.encode(empty, method=method).encoder.transform(log).X.shape[0] == log.n_events
    if "접수" in log.activities:
        assert ip.encode(log, method="bag")["count(접수)"].tolist() == [1.0] * 5


@pytest.mark.slow
def test_a_million_events_take_seconds() -> None:
    import time

    n = 1_000_000
    index = np.arange(n) // 10
    log = ia.EventLog.from_columns(
        {
            "case_id": index,
            "activity": np.array(list("abcdefghij"))[np.random.default_rng(0).integers(0, 10, n)],
            "timestamp": np.datetime64("2024-01-01", "s") + np.arange(n),
        }
    )
    begin = time.perf_counter()
    made = ip.prefixes(log)
    features = ip.encode(log)
    assert time.perf_counter() - begin < 30
    assert made.n_events == 5_500_000
    assert features.X.shape == (n, 15)
