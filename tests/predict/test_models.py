"""Baselines against hand computations, closed forms, scipy and planted signals."""

from __future__ import annotations

import pickle
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import intarsia as ia
from intarsia import predict as ip
from intarsia.testing import strategies as ist

END = ia.DFG.END


def prefixes_of(log: ia.EventLog) -> list[tuple[str, ...]]:
    return [t[:k] for t in log.to_traces() for k in range(1, len(t) + 1)]


# ---------------------------------------------------------------------- Markov


def test_markov_by_hand() -> None:
    # after a: b b b c; after b: end x3; after c: end
    log = ia.EventLog.from_text("ab*3, ac")
    plain = ip.Markov(smoothing=0).fit(log)
    assert plain.classes.tolist() == ["b", "c", END]
    assert plain.predict_proba(ia.EventLog.from_text("ab")).tolist() == [
        [3 / 4, 1 / 4, 0],
        [0, 0, 1],
    ]
    # smoothing 1: P0 = (count + 1/3) / 9, P1 = (count + P0) / (n + 1)
    p0 = np.array([3 + 1 / 3, 1 + 1 / 3, 4 + 1 / 3]) / 9
    smooth = ip.Markov().fit(log).predict_proba(ia.EventLog.from_text("ab, z"))
    np.testing.assert_allclose(smooth[0], (np.array([3, 1, 0]) + p0) / 5)
    np.testing.assert_allclose(smooth[1], (np.array([0, 0, 3]) + p0) / 4)
    np.testing.assert_allclose(smooth[2], p0)  # an unknown activity backs off to P0


@given(
    ist.event_logs(min_cases=1, activities="abc"),
    ist.event_logs(min_cases=1, activities="abcd"),
    st.integers(0, 3),
    st.sampled_from([0.0, 0.5, 2.0]),
)
def test_markov_equals_a_dictionary_implementation(
    train: ia.EventLog, test: ia.EventLog, order: int, s: float
) -> None:
    def context(prefix: tuple[str, ...], j: int) -> tuple[str, ...]:
        return (("^",) * j + prefix)[-j:] if j else ()

    y = ip.next_activity(train, end=END).tolist()
    classes = sorted(set(y))
    counts: dict[Any, Counter[str]] = defaultdict(Counter)
    for prefix, label in zip(prefixes_of(train), y, strict=True):
        for j in range(order + 1):
            counts[j, context(prefix, j)][label] += 1
    expected = []
    for prefix in prefixes_of(test):
        p = {c: 1 / len(classes) for c in classes}
        for j in range(order + 1):
            found = counts.get((j, context(prefix, j)))
            if found:
                p = {c: (found[c] + s * p[c]) / (found.total() + s) for c in classes}
        expected.append([p[c] for c in classes])
    model = ip.Markov(order=order, smoothing=s).fit(train)
    proba = model.predict_proba(test)
    np.testing.assert_allclose(proba, expected, atol=1e-12)
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    assert model.predict(test).tolist() == [classes[int(np.argmax(p))] for p in proba]


# ---------------------------------------------------------------------- numbers


@pytest.mark.parametrize("state", ["sequence", "multiset", "set"])
def test_transition_system_is_exact_on_a_deterministic_log(state: Any) -> None:
    log = ia.EventLog.from_text("abcd*5, xyz*3", start="2024-01-01", step="7min")
    model = ip.TransitionSystem(state=state, horizon=None).fit(log)
    assert model.predict(log).tolist() == ip.remaining_time(log).tolist()


@given(
    ist.event_logs(min_cases=1, activities="abc", timestamps=True),
    ist.event_logs(min_cases=1, activities="abcd"),
    st.sampled_from(["sequence", "multiset", "set"]),
    st.sampled_from([1, 2, 4, None]),
    st.sampled_from(["mean", "median"]),
    st.integers(1, 3),
)
def test_transition_system_equals_a_dictionary_implementation(
    train: ia.EventLog, test: ia.EventLog, state: Any, horizon: Any, statistic: Any, least: int
) -> None:
    def key(prefix: tuple[str, ...], j: int) -> Any:
        part = prefix[-j:]
        if state == "sequence":  # whether the case started inside the window counts
            return j, ("^",) * (j - len(part)) + part
        return j, tuple(sorted(part if state == "multiset" else set(part)))

    average = np.mean if statistic == "mean" else np.median
    y = ip.remaining_time(train).tolist()
    top = min(horizon or 99, max(train.case_lengths.tolist()))
    groups = defaultdict(list)
    for prefix, label in zip(prefixes_of(train), y, strict=True):
        for j in range(1, top + 1):
            groups[key(prefix, j)].append(label)
    expected = []
    for prefix in prefixes_of(test):
        usable = [
            groups[k]
            for j in range(top, 0, -1)
            if len(groups.get(k := key(prefix, j), ())) >= least
        ]
        expected.append(average(usable[0] if usable else y))
    model = ip.TransitionSystem(state=state, horizon=horizon, statistic=statistic, min_count=least)
    np.testing.assert_allclose(model.fit(train).predict(test), expected, rtol=1e-9, atol=1e-6)


def test_constant_baselines(orders: ia.EventLog) -> None:
    y, lengths = ip.remaining_time(orders), orders.positions + 1
    assert np.unique(ip.MeanBaseline().fit(orders).predict(orders)) == pytest.approx([y.mean()])
    by_length = ip.MeanBaseline(by_length=True).fit(orders).predict(orders)
    rate = ip.BaseRate(by_length=True).fit(orders, ip.outcome(reaches="pay"))
    paid = ip.outcome(orders, reaches="pay")
    for k in np.unique(lengths):
        assert by_length[lengths == k] == pytest.approx(y[lengths == k].mean())
        assert rate.predict_proba(orders)[lengths == k, 1] == pytest.approx(
            paid[lengths == k].mean()
        )
    # lengths beyond the training data use the longest known one
    short = orders.filter_events(orders.positions < 2)
    late = ip.MeanBaseline(by_length=True).fit(short, y[orders.positions < 2]).predict(orders)
    assert late[lengths == 5] == pytest.approx(y[lengths == 2].mean())


def test_ridge_is_the_closed_form(orders: ia.EventLog) -> None:
    X, y = ip.Aggregate().fit_transform(orders).X, ip.remaining_time(orders)
    for alpha in (0.0, 5.0, 1e4):
        spread = np.where(X.std(axis=0) > 0, X.std(axis=0), 1)
        Z = (X - X.mean(axis=0)) / spread
        # the same problem as least squares with extra rows
        rows = np.vstack((np.c_[np.ones(len(Z)), Z], np.c_[np.zeros(Z.shape[1]), np.sqrt(alpha) * np.eye(Z.shape[1])]))  # fmt: skip
        theta = np.linalg.lstsq(rows, np.r_[y, np.zeros(Z.shape[1])], rcond=None)[0]
        model = ip.Ridge(alpha=alpha).fit(orders)
        np.testing.assert_allclose(model.predict(orders), theta[0] + Z @ theta[1:], rtol=1e-6)
        found = np.array(list(model.coefficients.values()))
        np.testing.assert_allclose(
            (X - X.mean(axis=0)) @ found + y.mean(), model.predict(orders), rtol=1e-6
        )
    assert ip.Ridge(nonnegative=True).fit(orders).predict(orders).min() == 0


# ---------------------------------------------------------------------- logistic regression


@pytest.mark.parametrize("alpha", [0.1, 1.0, 50.0])
@pytest.mark.parametrize("task", ["binary", "multiclass"])
def test_logistic_regression_finds_the_scipy_optimum(
    orders: ia.EventLog, alpha: float, task: str
) -> None:
    optimize = pytest.importorskip("scipy.optimize")
    special = pytest.importorskip("scipy.special")
    log = orders.head(120)
    target = (
        ip.outcome(predicate=lambda t: t.case_id % 3 == 0)
        if task == "binary"
        else ip.next_activity(end=END)
    )
    X = (ip.Aggregate() + ip.CaseAttributes("tier")).fit_transform(log).X
    Z = (X - X.mean(axis=0)) / np.where(X.std(axis=0) > 0, X.std(axis=0), 1)
    classes, y = np.unique(target(log).astype(str), return_inverse=True)
    n, p = Z.shape
    c = 1 if task == "binary" else len(classes)

    def loss(theta: Any) -> Any:
        w, b = theta[: p * c].reshape(p, c), theta[p * c :]
        scores = Z @ w + b
        if c == 1:
            scores = np.c_[np.zeros(n), scores]
        log_p = special.log_softmax(scores, axis=1)
        gap = np.exp(log_p) - np.eye(len(classes))[y]
        gap = gap[:, 1:] if c == 1 else gap
        gradient = np.r_[(Z.T @ gap + alpha * w).ravel(), gap.sum(axis=0)]
        return -log_p[np.arange(n), y].sum() + alpha / 2 * (w**2).sum(), gradient

    best = optimize.minimize(loss, np.zeros((p + 1) * c), jac=True, method="BFGS", options={"gtol": 1e-6, "maxiter": 5000})  # fmt: skip
    model = ip.LogisticRegression(ip.Aggregate() + ip.CaseAttributes("tier"), alpha=alpha, tol=1e-8)
    fitted = model.fit(log, target)
    state = fitted._state
    assert state is not None
    ours, gradient = loss(np.r_[state["weights"].ravel(), state["intercepts"]])
    assert ours <= best.fun * (1 + 1e-9)
    assert np.abs(gradient).max() < 1e-4
    w, b = best.x[: p * c].reshape(p, c), best.x[p * c :]
    scores = np.c_[np.zeros(n), Z @ w + b] if c == 1 else Z @ w + b
    np.testing.assert_allclose(
        fitted.predict_proba(log), special.softmax(scores, axis=1), atol=1e-4
    )


def test_logistic_regression_survives_separable_and_huge_features() -> None:
    log = ia.EventLog.from_text("ax*20, by*20").with_column("size", np.arange(80) * 1e12)
    model = ip.LogisticRegression(ip.Aggregate(numeric="size"), alpha=0, max_iter=50)
    fitted = model.fit(log, ip.outcome(reaches="x"))
    assert np.isfinite(fitted.predict_proba(log)).all()
    assert (fitted.predict(log) == ip.outcome(log, reaches="x")).all()


# ---------------------------------------------------------------------- signal and noise


@pytest.mark.parametrize(
    "model",
    [ip.LogisticRegression(ip.LastState() + ip.CaseAttributes("tier")),
     ip.NearestPrefixes(k=15, encoder=ip.Bag() + ip.CaseAttributes("tier"))],
    ids=["logistic", "nearest"],
)  # fmt: skip
def test_planted_signal_is_found_and_noise_is_not(
    orders: ia.EventLog, noise: ia.EventLog, model: ip.Classifier
) -> None:
    target = ip.outcome(ends_with="pay")
    train, test = ip.temporal_split(orders)
    assert ip.score(test, model=model.fit(train, target), metric="auc", max_length=3) > 0.9
    train, test = ip.temporal_split(noise, test=0.4)
    fitted, base = model.fit(train, target), ip.BaseRate().fit(train, target)
    assert abs(ip.score(test, model=fitted, metric="auc", max_length=3) - 0.5) < 0.07
    gain = ip.score(test, model=base, metric="log_loss", max_length=3) - ip.score(
        test, model=fitted, metric="log_loss", max_length=3
    )
    assert gain < 0.01


def test_nearest_prefixes_equal_brute_force(orders: ia.EventLog) -> None:
    train, test = orders.head(40), orders.take_cases(np.arange(40, 60))
    target = ip.outcome(ends_with="pay")
    encoder = ip.Aggregate().fit(train)
    A, B, y = encoder.transform(train).X, encoder.transform(test).X, target(train)
    spread = np.where(A.std(axis=0) > 0, A.std(axis=0), 1)
    distance = np.sqrt((((A[None] - B[:, None]) / spread) ** 2).sum(axis=2))
    limit = np.sort(distance, axis=1)[:, [6]]
    expected = [y[row <= edge + 1e-9].mean() for row, edge in zip(distance, limit, strict=True)]
    found = ip.NearestPrefixes(k=7).fit(train, target).predict_proba(test)[:, 1]
    np.testing.assert_allclose(found, expected)


# ---------------------------------------------------------------------- protocol


CLASSIFIERS = [
    ip.BaseRate(),
    ip.Markov(order=2),
    ip.LogisticRegression("bag"),
    ip.NearestPrefixes(k=3),
]
REGRESSORS = [
    ip.MeanBaseline(by_length=True),
    ip.TransitionSystem(state="multiset"),
    ip.Ridge(["bag", "last_state"], alpha=2.0),
]


@pytest.mark.parametrize("model", CLASSIFIERS + REGRESSORS, ids=repr)
def test_models_are_deterministic_picklable_values(model: ip.Model, orders: ia.EventLog) -> None:
    log = orders.head(50)
    target = ip.next_activity(end=END) if model.kind == "classification" else ip.remaining_events()
    fitted = model.fit(log, target)
    assert fitted == model.fit(log, target) != model
    copy = pickle.loads(pickle.dumps(fitted))
    assert copy == fitted
    assert copy.predict(log).tolist() == fitted.predict(log).tolist()
    assert not model.is_fitted
    with pytest.raises(ia.PieceError, match="not fitted"):
        model.predict(log)
    assert eval(repr(model), vars(ip)) == model
    # a prefix log with explicit labels gives the same model behavior
    made = ip.prefixes(log)
    again = model.fit(made, target.with_params(prefixes=made)(log))
    if model.kind == "regression":
        np.testing.assert_allclose(again.predict(made), fitted.predict(log), rtol=1e-9, atol=1e-9)
    else:
        assert again.predict(made).tolist() == fitted.predict(log).tolist()
    empty = log.filter_cases(np.zeros(log.n_cases, dtype=bool))
    assert fitted.predict(empty).shape == (0,)


def test_nested_parameters() -> None:
    model = ip.LogisticRegression(ip.LastState(k=2))
    assert model.get_params() == {"encoder": ip.LastState(k=2), "encoder.k": 2}
    assert (
        repr(model.with_params({"encoder.k": 4, "alpha": 3}))
        == "LogisticRegression(encoder=LastState(k=4), alpha=3)"
    )
    with pytest.raises(ia.PieceError, match="no parameters of its own"):
        ip.Ridge().with_params({"encoder.k": 4})
    with pytest.raises(ia.PieceError, match="no parameter 'depth'"):
        ip.Ridge().with_params(depth=4)


def test_fit_errors() -> None:
    log = ia.EventLog.from_text("ab, ac", start="2024-01-01")
    with pytest.raises(ia.PieceError, match="predicts classes"):
        ip.Markov().fit(log, ip.remaining_time())
    with pytest.raises(ia.PieceError, match="predicts numbers"):
        ip.Ridge().fit(log, ip.next_activity())
    with pytest.raises(ia.PieceError, match="no default target"):
        ip.LogisticRegression().fit(log)
    with pytest.raises(ia.PieceError, match="labels must be given"):
        ip.Markov().fit(ip.prefixes(log))
    with pytest.raises(ia.SchemaError, match="one label per prefix"):
        ip.Markov().fit(log, ["x"])
    with pytest.raises(ia.EmptyLogError, match="no prefix has a label"):
        ip.Markov().fit(log.filter_cases([False, False]))
    with pytest.raises(ia.MissingRoleError):
        ip.Ridge().fit(ia.EventLog.from_text("ab"))
    with pytest.raises(ia.OptionError, match="tensor"):
        ip.Ridge("sequence").fit(log)
    with pytest.raises(ia.PieceError, match="Estimator"):
        ip.fit(log, model="markov")  # type: ignore[arg-type]
    for make in (
        lambda: ip.Markov(order=-1),
        lambda: ip.Markov(smoothing=-1),
        lambda: ip.TransitionSystem(state="tree"),
        lambda: ip.TransitionSystem(statistic="mode"),
        lambda: ip.Ridge(alpha=-1),
        lambda: ip.Estimator(object()),
    ):
        with pytest.raises((ia.OptionError, ia.PieceError)):
            make()


@pytest.mark.parametrize(
    "log", [ia.EventLog.from_text("a, a"), ia.EventLog.from_text("접수 심사 지급, 접수 반려")]
)
def test_one_class_single_events_and_hangul(log: ia.EventLog) -> None:
    for model in CLASSIFIERS:
        for target in (ip.next_activity(end=END), ip.outcome(predicate=lambda trace: False)):
            fitted = model.fit(log, target)
            proba = fitted.predict_proba(log)
            np.testing.assert_allclose(proba.sum(axis=1), 1)
            assert ip.evaluate(log, model=fitted)["n"].sum() == log.n_events
        assert fitted.classes.tolist() == [False, True]
        assert not fitted.predict(log).any()
    for model in REGRESSORS:
        assert np.isfinite(model.fit(log, ip.remaining_events()).predict(log)).all()


class Centroids:
    """A stand-in for a classifier of another library."""

    def fit(self, X: Any, y: Any) -> None:
        self.classes_ = np.unique(y)
        self.centers = np.stack([X[y == c].mean(axis=0) for c in self.classes_])

    def predict_proba(self, X: Any) -> Any:
        weight = np.exp(-((X[:, None] - self.centers) ** 2).sum(axis=2))
        return weight / weight.sum(axis=1, keepdims=True)

    def predict(self, X: Any) -> Any:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def test_estimators_must_fit_the_target(orders: ia.EventLog) -> None:
    class Plain:
        def fit(self, X: Any, y: Any) -> None: ...

        def predict(self, X: Any) -> Any: ...

        def __repr__(self) -> str:
            return "Plain(a=1,\n      b=2)"

    model = ip.Estimator(Plain())
    assert repr(model) == "Estimator(Plain(a=1, b=2))"
    with pytest.raises(ia.PieceError, match="no predict_proba"):
        model.fit(orders, ip.next_activity())
    with pytest.raises(ia.PieceError, match="is a classifier"):
        ip.Estimator(Centroids()).fit(orders, ip.remaining_time())
    fitted = ip.Estimator(Centroids()).fit(orders, ip.outcome(reaches="pay"))
    assert not fitted.classes.flags.writeable


def test_estimators_of_other_libraries(orders: ia.EventLog) -> None:
    inner = Centroids()
    model = ip.Estimator(inner, ip.LastState())
    fitted = model.fit(orders, ip.next_activity(end=END))
    assert not hasattr(inner, "classes_")
    assert ip.score(orders, model=fitted) > 0.6
    table = ip.benchmark(orders, models=[ip.Estimator(inner)], encodings=["last_state", "bag"])
    assert table["encoding"].tolist() == ["", "", "LastState()", "Bag()"]
    empty = orders.filter_cases(np.zeros(orders.n_cases, dtype=bool))
    assert ip.evaluate(empty, model=fitted).n_rows == 0
