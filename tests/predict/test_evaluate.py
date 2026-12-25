"""Metrics against independent implementations, and the benchmark."""

from __future__ import annotations

import doctest
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

import intarsia as ia
from intarsia import predict as ip
from intarsia.predict._evaluate import auc
from intarsia.testing import assert_table_equal

END = ia.DFG.END
GUIDE = Path(__file__).resolve().parents[2] / "docs" / "guide" / "prediction.md"


@given(st.data(), st.integers(1, 40))
def test_auc_equals_pair_counting_and_scipy(data: Any, n: int) -> None:
    scores = data.draw(hnp.arrays(float, n, elements=st.integers(0, 5).map(lambda v: v / 5)))
    truth = data.draw(hnp.arrays(bool, n))
    yes, no = scores[truth], scores[~truth]
    if len(yes) == 0 or len(no) == 0:
        assert np.isnan(auc(scores, truth))
        return
    pairs = np.mean([(a > b) + 0.5 * (a == b) for a in yes for b in no])
    assert auc(scores, truth) == pytest.approx(pairs)
    stats = pytest.importorskip("scipy.stats")
    u = stats.mannwhitneyu(yes, no, method="asymptotic").statistic if len(set(scores)) > 1 else None
    assert u is None or auc(scores, truth) == pytest.approx(u / len(yes) / len(no))


def groups_of(log: ia.EventLog, by: str) -> list[Any]:
    rows = [(k, n) for n in log.case_lengths.tolist() for k in range(1, n + 1)]
    if by == "overall":
        return [0] * len(rows)
    if by == "prefix_length":
        return [k for k, _ in rows]
    return [next(b for b in range(1, 11) if k * 10 <= b * n) / 10 for k, n in rows]


@pytest.mark.parametrize("by", ["prefix_length", "earliness", "overall"])
def test_classification_metrics(orders: ia.EventLog, by: Any) -> None:
    train, test = ip.temporal_split(orders)
    model = ip.Markov(order=1).fit(train.map_activities({"cancel": "decide"}))  # a class is unseen
    proba, classes = model.predict_proba(test), model.classes.tolist()
    truth = ip.next_activity(test, end=END).tolist()
    assert set(truth) - set(classes) == {"cancel"}
    rows: dict[Any, list[tuple[float, ...]]] = {}
    for p, t, g in zip(proba.tolist(), truth, groups_of(test, by), strict=True):
        ranked = sorted(classes, key=lambda c: (-p[classes.index(c)], c))
        chance = p[classes.index(t)] if t in classes else 0.0
        brier = sum((q - (c == t)) ** 2 for q, c in zip(p, classes, strict=True)) + (
            t not in classes
        )
        rows.setdefault(g, []).append(
            (ranked[0] == t, t in ranked[:2], -np.log(max(chance, 1e-15)), brier)
        )
    table = ip.evaluate(test, model=model, by=by, top_k=2)
    keys = table[{"earliness": "progress"}.get(by, by)].tolist() if by != "overall" else [0]
    assert keys == sorted(rows)
    assert table["n"].tolist() == [len(rows[k]) for k in keys]
    found = np.stack([table[c] for c in ("accuracy", "top2_accuracy", "log_loss", "brier")], axis=1)
    np.testing.assert_allclose(found, [np.mean(rows[k], axis=0) for k in keys])
    assert (table["accuracy"] * table["n"]).sum() == pytest.approx(
        (model.predict(test) == truth).sum()
    )


def test_binary_metrics(orders: ia.EventLog) -> None:
    train, test = ip.temporal_split(orders)
    target = ip.outcome(reaches="pay", decided="mask")
    model = ip.LogisticRegression(ip.LastState() + ip.CaseAttributes("tier")).fit(train, target)
    table = ip.evaluate(test, model=model)
    y, p = target(test), model.predict_proba(test)[:, 1]
    lengths = test.positions + 1
    for row in table.rows():
        at = (lengths == row["prefix_length"]) & np.array([v is not None for v in y])
        t, q = y[at].astype(float), p[at]
        assert row["n"] == at.sum()
        assert row["accuracy"] == pytest.approx(np.mean((q > 0.5) == t))
        assert row["log_loss"] == pytest.approx(-np.mean(t * np.log(q) + (1 - t) * np.log(1 - q)))
        assert row["brier"] == pytest.approx(np.mean((q - t) ** 2))
        assert row["auc"] == pytest.approx(auc(q, t.astype(bool)), nan_ok=True)


def test_regression_metrics(orders: ia.EventLog) -> None:
    train, test = ip.temporal_split(orders)
    model = ip.TransitionSystem().fit(train)
    error = model.predict(test) - ip.remaining_time(test)
    lengths = test.positions + 1
    table = ip.evaluate(test, model=model, min_length=2, max_length=4)
    assert table["prefix_length"].tolist() == [2, 3, 4]
    for row in table.rows():
        e = error[lengths == row["prefix_length"]]
        assert row["mae"] == pytest.approx(np.abs(e).mean())
        assert row["rmse"] == pytest.approx(np.sqrt((e**2).mean()))
        assert row["nmae"] == pytest.approx(np.abs(e).mean() / test.case_durations().mean())
    events = ip.Ridge().fit(train, ip.remaining_events())
    assert "nmae" not in ip.evaluate(test, model=events).columns
    assert "nmae" in ip.evaluate(test, model=events, normalize_by=5.0).columns
    # an explicit prefix log with an array of labels gives the same numbers
    made = ip.prefixes(test)
    y = ip.remaining_time(test, prefixes=made)
    assert_table_equal(
        ip.evaluate(made, model=model, target=y, normalize_by=test.case_durations().mean()),
        ip.evaluate(test, model=model),
    )


def test_empty_test_log_and_errors(orders: ia.EventLog) -> None:
    empty = orders.filter_cases(np.zeros(orders.n_cases, dtype=bool))
    for model in (
        ip.Markov().fit(orders),
        ip.Ridge().fit(orders),
        ip.BaseRate().fit(orders, ip.outcome(reaches="pay")),
    ):
        assert ip.evaluate(empty, model=model).n_rows == 0
        whole = ip.evaluate(empty, model=model, by="overall")
        assert whole["n"].tolist() == [0]
        assert all(np.isnan(whole[c]).all() for c in whole.columns[1:])
    model = ip.Markov().fit(orders)
    with pytest.raises(ia.PieceError, match="not fitted"):
        ip.evaluate(orders, model=ip.Markov())
    with pytest.raises(ia.PieceError, match="what the truth is"):
        ip.evaluate(orders, model=ip.Markov().fit(orders, ip.next_activity(orders)))
    with pytest.raises(ia.OptionError, match="`by` must be"):
        ip.evaluate(orders, model=model, by="week")  # type: ignore[arg-type]
    with pytest.raises(ia.OptionError, match="`metric` must be one of"):
        ip.score(orders, model=model, metric="mae")
    made = ip.prefixes(orders)
    with pytest.raises(ia.SchemaError, match="earliness"):
        ip.evaluate(
            made, model=model, target=ip.next_activity(orders, prefixes=made), by="earliness"
        )


def test_benchmark(orders: ia.EventLog) -> None:
    table = ip.benchmark(orders)
    assert table["model"].tolist()[:2] == ["BaseRate()", "BaseRate(by_length=True)"]
    assert table["accuracy"].argmax() >= 2
    assert_table_equal(table, ip.benchmark(orders))
    time = ip.benchmark(orders, task="remaining_time")
    assert (time["mae"][2:] < time["mae"][0]).all()
    won = ip.benchmark(orders, task=ip.outcome(reaches="pay"), case_attributes="tier", max_length=3)
    assert won["auc"][-1] > 0.9 > won["auc"][:2].max()
    longer = ip.benchmark(
        orders, task="remaining_events", by="prefix_length", models=[ip.Ridge("bag")]
    )
    assert longer.columns[:3] == ("model", "encoding", "prefix_length")
    assert set(longer["encoding"]) == {"", "Bag()"}
    train, test = ip.temporal_split(orders)
    assert table["accuracy"][2] == ip.score(test, model=ip.Markov().fit(train))


def test_benchmark_leaves_out_decided_prefixes(orders: ia.EventLog) -> None:
    masked = ip.benchmark(orders, task=ip.outcome(reaches="pay"), models=[])
    kept = ip.benchmark(orders, task=ip.outcome(reaches="pay", decided="keep"), models=[])
    assert masked["n"][0] < kept["n"][0]


def test_benchmark_errors(orders: ia.EventLog) -> None:
    with pytest.raises(ia.OptionError, match="say which outcome"):
        ip.benchmark(orders, task="outcome")
    with pytest.raises(ia.OptionError, match="task must be"):
        ip.benchmark(orders, task="weather")
    with pytest.raises(ia.OptionError, match="does not fit"):
        ip.benchmark(orders, models=[ip.Ridge()])
    with pytest.raises(ia.MissingRoleError):
        ip.benchmark(ia.EventLog.from_text("ab*5"))


def test_evaluate_is_a_piece_of_the_log(orders: ia.EventLog) -> None:
    model = ip.Markov().fit(orders)
    table = ip.evaluate(orders, model=model)
    assert_table_equal(orders | ip.evaluate(model=model), table)
    with pytest.raises(ia.PieceError):
        ip.evaluate(model, model=model)  # type: ignore[arg-type]


def test_units_of_evaluations(orders: ia.EventLog) -> None:
    time = ip.benchmark(orders, task="remaining_time", by="prefix_length", models=[])
    assert time.units == {
        "prefix_length": "count",
        "n": "count",
        "mae": "seconds",
        "rmse": "seconds",
    }
    assert "h" in str(time.select("mae")).splitlines()[1]
    events = ip.benchmark(orders, task="remaining_events", by="earliness", models=[])
    assert events.units == {"progress": "share", "n": "count", "mae": "events", "rmse": "events"}
    classes = ip.benchmark(orders, models=[])
    assert classes.units == {"n": "count", "accuracy": "share", "top3_accuracy": "share"}
    array = ip.evaluate(orders, model=ip.Ridge().fit(orders), target=np.ones(orders.n_events))
    assert "mae" not in array.units


def test_benchmark_samples_the_training_prefixes(
    orders: ia.EventLog, caplog: pytest.LogCaptureFixture
) -> None:
    whole = ip.benchmark(orders, max_train_prefixes=None)
    assert "note" not in whole.meta
    assert whole.meta["train_prefixes"] == whole.meta["encoded_train_prefixes"]
    assert whole.meta["train_cases"] + whole.meta["test_cases"] == orders.n_cases
    assert_table_equal(ip.benchmark(orders), whole)  # small logs are not sampled

    with caplog.at_level("INFO", logger="intarsia.predict"):
        some = ip.benchmark(orders, max_train_prefixes=300)
    assert some.meta["encoded_train_prefixes"] == 300
    assert f"300 of {whole.meta['train_prefixes']:,}" in some.meta["note"]
    assert "300 of" in caplog.text
    assert "6 of 6: fitting LogisticRegression() on Aggregate()" in caplog.text
    assert_table_equal(some, ip.benchmark(orders, max_train_prefixes=300))
    counting = [e == "" for e in some["encoding"].tolist()]
    assert_table_equal(some.filter(np.array(counting)), whole.filter(np.array(counting)))
    other = ip.benchmark(orders, max_train_prefixes=300, seed=1)
    assert some["log_loss"][-1] != other["log_loss"][-1] != whole["log_loss"][-1]
    with pytest.raises(ia.OptionError):
        ip.benchmark(orders, max_train_prefixes=0)


@pytest.mark.parametrize("task", ["remaining_time", ip.outcome(reaches="pay")], ids=repr)
def test_the_sample_has_exactly_the_requested_size(orders: ia.EventLog, task: Any) -> None:
    sizes = []

    class Counter:
        def fit(self, X: Any, y: Any) -> None:
            sizes.append(len(y))
            self.classes_ = np.array([False, True])

        def predict(self, X: Any) -> Any:
            return np.zeros(len(X))

        if not isinstance(task, str):

            def predict_proba(self, X: Any) -> Any:
                return np.full((len(X), 2), 0.5)

    ip.benchmark(orders, task=task, models=[ip.Estimator(Counter())], max_train_prefixes=123)
    assert sizes == [123, 123]


def test_a_misspelled_activity_is_noticed_once(orders: ia.EventLog) -> None:
    with pytest.warns(ia.MissingActivityWarning, match="Did you mean 'pay'") as caught:
        ip.benchmark(orders, task=ip.outcome(reaches="payy"), models=[])
    assert len(caught) == 1
    with pytest.warns(ia.MissingActivityWarning, match="payy"):
        model = ip.BaseRate().fit(orders, ip.outcome(ends_with="payy"))
    ip.evaluate(orders, model=model)  # said when fitting; pytest turns a warning into an error
    # an activity that only the training part has is no misspelling
    late = ip.temporal_split(orders)[1].case_ids
    rare = orders.filter_events(
        ~((orders.labels == "pay") & np.isin(orders.case_ids[orders.case_index], late))
    )
    ip.benchmark(rare, task=ip.outcome(reaches="pay"), models=[])


def test_guide_examples() -> None:
    text = GUIDE.read_text(encoding="utf-8")
    test = doctest.DocTestParser().get_doctest(text, {}, "prediction", str(GUIDE), 0)
    assert len(test.examples) > 15
    output: list[str] = []
    result = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE).run(
        test, out=output.append
    )
    assert result.failed == 0, "".join(output)
