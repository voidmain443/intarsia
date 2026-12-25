"""The fit / predict protocol and the baselines that need only counting."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Self, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from intarsia.core import (
    EmptyLogError,
    EventLog,
    Piece,
    PieceError,
    SchemaError,
    check_choice,
    check_range,
    is_missing,
    piece,
)
from intarsia.models import DFG
from intarsia.predict._contexts import Abstraction, find_contexts, learn_contexts
from intarsia.predict._labels import next_activity, remaining_time
from intarsia.predict._params import Configured, check_int
from intarsia.predict._prefixes import View, is_prefix_log, view_of

__all__ = [
    "BaseRate",
    "Classifier",
    "Markov",
    "MeanBaseline",
    "Model",
    "Regressor",
    "Target",
    "TransitionSystem",
    "fit",
    "known_labels",
    "resolve_target",
]

Ints: TypeAlias = NDArray[np.int64]
Floats: TypeAlias = NDArray[np.float64]
Target: TypeAlias = Piece[EventLog, Any] | ArrayLike
"""What to predict: a label function without its log, or an array with one label per prefix."""

NEXT_ACTIVITY: Piece[EventLog, Any] = next_activity(end=DFG.END)
REMAINING_TIME: Piece[EventLog, Any] = remaining_time()


def resolve_target(log: EventLog, target: Target, n: int) -> NDArray[Any]:
    """The labels of all ``n`` prefixes of a log."""
    values = target(log) if isinstance(target, Piece) else target
    out = np.asarray(values)
    if out.ndim != 1 or out.shape[0] != n:
        raise SchemaError(
            f"the target needs one label per prefix ({n}), got shape {out.shape}. Targets that "
            "give one label per case need per='prefix'"
        )
    return out


def known_labels(y: NDArray[Any]) -> tuple[NDArray[np.bool_], NDArray[Any]]:
    """Which prefixes have a label (not ``None`` or ``nan``), and those labels."""
    if y.dtype.kind == "f":
        known = ~np.isnan(y)
        return known, y[known]
    if y.dtype.kind != "O":
        return np.ones(y.shape[0], dtype=bool), y
    cells = y.tolist()
    known = np.fromiter((not is_missing(v) for v in cells), dtype=bool, count=len(cells))
    return known, np.array([v for v in cells if not is_missing(v)])


# ---------------------------------------------------------------------- protocol


@dataclass(frozen=True, eq=False, repr=False)
class Model(Configured):
    """Base class of the predictors.

    A model is an immutable value. ``fit(log, y)`` returns a fitted copy; ``predict(log)``
    returns one prediction per prefix: per event of a plain log, per case of a prefix log.

    To add your own, subclass :class:`Classifier` or :class:`Regressor`, or wrap an object
    with ``fit`` and ``predict`` in :class:`Estimator`.

    Examples
    --------
    >>> import intarsia as ia
    >>> model = ia.predict.Markov(order=2)
    >>> isinstance(model, ia.predict.Model), model.kind, model.get_params()
    (True, 'classification', {'order': 2})
    >>> fitted = model.with_params(order=1).fit(ia.EventLog.from_text("ab*3"))
    >>> fitted.is_fitted, model.is_fitted, fitted.target
    (True, False, next_activity(end='■'))
    """

    @property
    def kind(self) -> Literal["classification", "regression"]:
        """What the model predicts: classes or numbers."""
        raise NotImplementedError

    def _default_target(self) -> Piece[EventLog, Any] | None:
        return None

    @property
    def target(self) -> Piece[EventLog, Any] | None:
        """The label function the model was fitted with; ``None`` if it got an array."""
        target: Piece[EventLog, Any] | None = self._need()["target"]
        return target

    def fit(self, log: EventLog, y: Target | None = None, /) -> Self:
        """Return a copy fitted to the prefixes of a log.

        Parameters
        ----------
        log
            A plain log (every event ends a prefix) or a prefix log.
        y
            A label function without its log, such as ``remaining_time()`` or
            ``outcome(reaches="pay")``, or an array with one label per prefix. Prefixes
            whose label is ``None`` or ``nan`` are skipped. By default regression models
            predict the remaining time and :class:`Markov` and :class:`BaseRate` the next
            activity.
        """
        view = view_of(log)
        target: Target | None = self._default_target() if y is None else y
        if target is None:
            raise PieceError(
                f"{type(self).__name__} has no default target. Say what to predict, e.g. "
                "model.fit(log, ia.predict.outcome(reaches='pay'))"
            )
        if y is None and is_prefix_log(log):
            raise PieceError(
                "a prefix log does not contain what comes next, so the labels must be given: "
                "model.fit(prefix_log, ia.predict.remaining_time(log, prefixes=prefix_log))"
            )
        labels = resolve_target(log, target, view.n)
        known, values = known_labels(labels)
        if values.shape[0] == 0:
            raise EmptyLogError(f"{self!r} cannot be fitted: no prefix has a label")
        state = self._learn(view, np.flatnonzero(known), values)
        return self._fitted(**state, target=target if isinstance(target, Piece) else None)

    def predict(self, log: EventLog, /) -> NDArray[Any]:
        """Return the prediction for every prefix of a log."""
        raise NotImplementedError

    def _learn(self, view: View, rows: Ints, y: NDArray[Any]) -> Mapping[str, Any]:
        """Learn from the prefixes ``rows`` of a view and their labels."""
        raise NotImplementedError


@dataclass(frozen=True, eq=False, repr=False)
class Regressor(Model):
    """Base class of models that predict a number.

    A subclass implements ``_learn_numbers(view, rows, y)``, which returns what it learned as
    a dictionary, and ``_predict(view, state)``. A view describes the prefixes of a log;
    ``rows`` are the prefixes that have a label and ``y`` their labels.

    Examples
    --------
    >>> import intarsia as ia
    >>> class Largest(ia.predict.Regressor):
    ...     def _learn_numbers(self, view, rows, y):
    ...         return {"largest": y.max()}
    ...
    ...     def _predict(self, view, state):
    ...         return np.full(view.n, state["largest"])
    >>> log = ia.EventLog.from_text("abc, ab", start="2024-01-01", step="1min")
    >>> Largest().fit(log).predict(log).tolist()
    [120.0, 120.0, 120.0, 120.0, 120.0]
    """

    @property
    def kind(self) -> Literal["classification", "regression"]:
        return "regression"

    def _default_target(self) -> Piece[EventLog, Any] | None:
        return REMAINING_TIME

    def predict(self, log: EventLog, /) -> Floats:
        """Return the predicted number for every prefix of a log."""
        state = self._need()
        return self._predict(view_of(log), state)

    def _predict(self, view: View, state: Mapping[str, Any]) -> Floats:
        raise NotImplementedError

    def _learn(self, view: View, rows: Ints, y: NDArray[Any]) -> Mapping[str, Any]:
        if y.dtype.kind not in "iuf":
            raise PieceError(
                f"{type(self).__name__} predicts numbers, but the target has labels such as "
                f"{y[0]!r}. Use a classifier: Markov, BaseRate, LogisticRegression, ..."
            )
        return self._learn_numbers(view, rows, y.astype(np.float64))

    def _learn_numbers(self, view: View, rows: Ints, y: Floats) -> Mapping[str, Any]:
        raise NotImplementedError


@dataclass(frozen=True, eq=False, repr=False)
class Classifier(Model):
    """Base class of models that predict a class and its probability.

    A subclass implements ``_learn_codes(view, rows, y, n)``, where ``y`` holds the classes as
    numbers ``0 .. n - 1``, and ``_proba(view, state)``; see :class:`Regressor`.

    Examples
    --------
    >>> import intarsia as ia
    >>> class Uniform(ia.predict.Classifier):
    ...     def _learn_codes(self, view, rows, y, n):
    ...         return {"n": n}
    ...
    ...     def _proba(self, view, state):
    ...         return np.full((view.n, state["n"]), 1 / state["n"])
    >>> log = ia.EventLog.from_text("ab")
    >>> model = Uniform().fit(log, ia.predict.next_activity(end="END"))
    >>> model.classes.tolist(), model.predict_proba(log).tolist()
    (['END', 'b'], [[0.5, 0.5], [0.5, 0.5]])
    """

    @property
    def kind(self) -> Literal["classification", "regression"]:
        return "classification"

    @property
    def classes(self) -> NDArray[Any]:
        """The classes, sorted; the columns of :meth:`predict_proba`."""
        classes: NDArray[Any] = self._need()["classes"]
        return classes

    def predict_proba(self, log: EventLog, /) -> Floats:
        """Return class probabilities, shape ``(n_prefixes, n_classes)``."""
        state = self._need()
        return self._proba(view_of(log), state)

    def predict(self, log: EventLog, /) -> NDArray[Any]:
        """Return the most probable class of every prefix; the first one among equals."""
        out: NDArray[Any] = self.classes[np.argmax(self.predict_proba(log), axis=1)]
        return out

    def _learn(self, view: View, rows: Ints, y: NDArray[Any]) -> Mapping[str, Any]:
        if y.dtype.kind not in "biuU":
            raise PieceError(
                f"{type(self).__name__} predicts classes, but the target has numbers such as "
                f"{y[0]!r}. Use a regressor: MeanBaseline, TransitionSystem, Ridge, ..."
            )
        if y.dtype.kind == "b":  # both answers exist even if the log shows only one
            classes, codes = np.array([False, True]), y.astype(np.int64)
        else:
            classes, codes = np.unique(y, return_inverse=True)
        return {**self._learn_codes(view, rows, codes, len(classes)), "classes": classes}

    def _learn_codes(self, view: View, rows: Ints, y: Ints, n: int) -> Mapping[str, Any]:
        raise NotImplementedError

    def _proba(self, view: View, state: Mapping[str, Any]) -> Floats:
        raise NotImplementedError


@piece
def fit(log: EventLog, /, *, model: Model, target: Target | None = None) -> Model:
    """Fit a model as a pipeline step; the piece form of ``model.fit(log, target)``.

    Parameters
    ----------
    model
        The model to fit.
    target
        As the second argument of :meth:`Model.fit`.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc*3, axc")
    >>> flow = ia.filters.top_variants(k=1) | ia.predict.fit(model=ia.predict.Markov())
    >>> (log | flow).classes
    array(['b', 'c', '■'], dtype='<U1')
    """
    if not isinstance(model, Model):
        raise PieceError(
            f"model must be an intarsia.predict model, got {model!r}. Wrap other estimators with "
            "Estimator(...)"
        )
    return model.fit(log, target)


# ---------------------------------------------------------------------- constants


def _by_length(lengths: Ints, table: NDArray[Any]) -> Ints:
    """Row of the longest known prefix length that is not longer; ``-1`` if there is none."""
    return np.searchsorted(table, lengths, side="right").astype(np.int64) - 1


@dataclass(frozen=True, eq=False, repr=False)
class MeanBaseline(Regressor):
    """Predict the mean of the training targets.

    Parameters
    ----------
    by_length
        Use the mean over training prefixes of the same length. A length that did not occur
        in training uses the next shorter one that did.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc", start="2024-01-01", step="1min")
    >>> ia.predict.MeanBaseline().fit(log).predict(log)
    array([60., 60., 60.])
    >>> ia.predict.MeanBaseline(by_length=True).fit(log).predict(log)
    array([120.,  60.,   0.])
    """

    by_length: bool = False

    def _learn_numbers(self, view: View, rows: Ints, y: Floats) -> Mapping[str, Any]:
        lengths, group = np.unique(view.lengths[rows], return_inverse=True)
        means = np.bincount(group, weights=y) / np.bincount(group)
        return {"mean": float(y.mean()), "lengths": lengths, "means": means}

    def _predict(self, view: View, state: Mapping[str, Any]) -> Floats:
        if not self.by_length:
            return np.full(view.n, state["mean"])
        row = _by_length(view.lengths, state["lengths"])
        return np.append(state["means"], state["mean"])[row]


@dataclass(frozen=True, eq=False, repr=False)
class BaseRate(Classifier):
    """Predict the class frequencies of the training data, whatever the prefix.

    Parameters
    ----------
    by_length
        Use the frequencies among training prefixes of the same length, as in
        :class:`MeanBaseline`.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("ab, ac, ac, ac")
    >>> won = ia.predict.BaseRate().fit(log, ia.predict.outcome(reaches="c"))
    >>> won.predict_proba(log)[0], won.classes
    (array([0.25, 0.75]), array([False,  True]))
    """

    by_length: bool = False

    def _default_target(self) -> Piece[EventLog, Any] | None:
        return NEXT_ACTIVITY

    def _learn_codes(self, view: View, rows: Ints, y: Ints, n: int) -> Mapping[str, Any]:
        lengths, group = np.unique(view.lengths[rows], return_inverse=True)
        counts = _count_table(group, y, len(lengths), n)
        return {
            "shares": np.bincount(y, minlength=n) / y.shape[0],
            "lengths": lengths,
            "by_length": counts / counts.sum(axis=1, keepdims=True),
        }

    def _proba(self, view: View, state: Mapping[str, Any]) -> Floats:
        if not self.by_length:
            return np.tile(state["shares"], (view.n, 1))
        row = _by_length(view.lengths, state["lengths"])
        return np.vstack((state["by_length"], state["shares"]))[row]


def _count_table(rows: Ints, columns: Ints, n_rows: int, n_columns: int) -> Floats:
    flat = np.bincount(rows * n_columns + columns, minlength=n_rows * n_columns)
    return flat.reshape(n_rows, n_columns).astype(np.float64)


# ---------------------------------------------------------------------- Markov


@dataclass(frozen=True, eq=False, repr=False)
class Markov(Classifier):
    """Predict from the last ``order`` activities, backing off to fewer when unsure.

    For a context of the last ``j`` activities the probability of class ``y`` is

    ``P_j(y) = (count_j(y) + smoothing * P_{j-1}(y)) / (count_j + smoothing)``

    where ``P_0`` smooths the overall class frequencies with the uniform distribution. A
    context never seen in training has ``count_j = 0`` and so passes on the shorter one. A
    context that reaches back beyond the first event includes the fact that the case
    started there.

    The target defaults to the next activity, with ``"■"`` for the end of the case, but
    any classes work: ``Markov(order=2).fit(log, outcome(reaches="pay"))``.

    Parameters
    ----------
    order
        Number of activities to look at; 0 uses class frequencies only.
    smoothing
        How many observations the shorter context counts for. 0 gives plain relative
        frequencies of the longest context seen in training.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("ab*3, ac")
    >>> model = ia.predict.Markov(order=1, smoothing=0).fit(log)
    >>> model.classes, model.predict_proba(ia.EventLog.from_text("ab"))
    (array(['b', 'c', '■'], dtype='<U1'), array([[0.75, 0.25, 0.  ],
           [0.  , 0.  , 1.  ]]))
    """

    order: int = 1
    smoothing: float = 1.0

    def __post_init__(self) -> None:
        check_int(self.order, "order", minimum=0)
        check_range(self.smoothing, "smoothing", low=0)

    def _default_target(self) -> Piece[EventLog, Any] | None:
        return NEXT_ACTIVITY

    def _learn_codes(self, view: View, rows: Ints, y: Ints, n: int) -> Mapping[str, Any]:
        activities = view.log.activities
        tables, states = learn_contexts(view, activities, self.order, "sequence")
        counts = [
            _count_table(ids[rows], y, table[0].shape[0], n)
            for table, ids in zip(tables, states, strict=True)
        ]
        total = np.bincount(y, minlength=n).astype(np.float64)
        return {"activities": activities, "tables": tables, "counts": counts, "total": total}

    def _proba(self, view: View, state: Mapping[str, Any]) -> Floats:
        total, s = state["total"], float(self.smoothing)
        proba = np.tile((total + s / total.shape[0]) / (total.sum() + s), (view.n, 1))
        states = find_contexts(view, state["activities"], "sequence", state["tables"])
        for ids, counts in zip(states, state["counts"], strict=True):
            size = counts.sum(axis=1)
            seen = np.flatnonzero(ids >= 0)
            seen = seen[size[ids[seen]] > 0]  # a state may have occurred without a label
            context = ids[seen]
            proba[seen] = (counts[context] + s * proba[seen]) / (size[context] + s)[:, None]
        return proba


# ---------------------------------------------------------------------- transition system


@dataclass(frozen=True, eq=False, repr=False)
class TransitionSystem(Regressor):
    """Annotated transition system: the average target of training prefixes in the same state.

    The state of a prefix is an abstraction of its last ``horizon`` activities. If a state
    was not seen in training often enough, the state of the last ``horizon - 1`` activities
    is used, and so on down to the overall average.

    Parameters
    ----------
    state
        ``"sequence"`` (order and repetitions count), ``"multiset"`` (repetitions count) or
        ``"set"``.
    horizon
        Number of activities to look at; ``None`` for the whole prefix, which takes long
        for logs with long cases unless ``state="sequence"``.
    statistic
        ``"mean"``, or ``"median"``, which minimizes the absolute error.
    min_count
        Training prefixes a state needs to be trusted.

    References
    ----------
    W.M.P. van der Aalst, M.H. Schonenberg, M. Song: Time prediction based on process
    mining. Information Systems 36(2), 2011.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abcd, ab", start="2024-01-01", step="1min")
    >>> model = ia.predict.TransitionSystem(state="set").fit(log)
    >>> model.predict(ia.EventLog.from_text("ba, axc"))
    array([ 60.,  60., 120.,  70.,  60.])
    """

    state: Abstraction = "sequence"
    horizon: int | None = 3
    statistic: Literal["mean", "median"] = "mean"
    min_count: int = 1

    def __post_init__(self) -> None:
        check_choice(self.state, ("sequence", "multiset", "set"), "state")
        check_choice(self.statistic, ("mean", "median"), "statistic")
        check_int(self.horizon, "horizon", optional=True)
        check_int(self.min_count, "min_count")

    def _learn_numbers(self, view: View, rows: Ints, y: Floats) -> Mapping[str, Any]:
        longest = int(np.max(view.lengths))
        horizon = longest if self.horizon is None else min(self.horizon, longest)
        activities = view.log.activities
        tables, states = learn_contexts(view, activities, horizon, self.state)
        annotations = [self._annotate(ids[rows], y, int(np.max(ids)) + 1) for ids in states]
        overall = np.median(y) if self.statistic == "median" else y.mean()
        return {
            "activities": activities,
            "tables": tables,
            "annotations": annotations,
            "overall": float(overall),
        }

    def _annotate(self, ids: Ints, y: Floats, n: int) -> Floats:
        """Average per state; ``nan`` for states with too few observations."""
        counts = np.bincount(ids, minlength=n)
        if self.statistic == "median":
            values = y[np.lexsort((y, ids))]
            first = np.cumsum(counts) - counts
            low = np.minimum(first + np.maximum(counts - 1, 0) // 2, y.shape[0] - 1)
            high = np.minimum(first + counts // 2, y.shape[0] - 1)
            out = (values[low] + values[high]) / 2
        else:
            out = np.bincount(ids, weights=y, minlength=n) / np.maximum(counts, 1)
        out[counts < self.min_count] = np.nan
        return np.asarray(out, dtype=np.float64)

    def _predict(self, view: View, state: Mapping[str, Any]) -> Floats:
        out = np.full(view.n, state["overall"])
        states = find_contexts(view, state["activities"], self.state, state["tables"])
        for ids, averages in zip(states, state["annotations"], strict=True):
            found = np.append(averages, np.nan)[ids]  # -1, an unseen state, picks the nan
            out = np.where(np.isnan(found), out, found)
        return out
