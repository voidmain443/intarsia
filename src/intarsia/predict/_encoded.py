"""Models on top of an encoding: ridge, logistic regression, nearest prefixes, adapters."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from intarsia.core import EventLog, OptionError, Piece, PieceError, check_range
from intarsia.predict._encoders import Aggregate, Encoder, EncoderLike, as_encoder
from intarsia.predict._linear import center_and_scale, logistic_fit, ridge_fit, softmax
from intarsia.predict._models import Classifier, Model, Regressor
from intarsia.predict._params import check_int
from intarsia.predict._prefixes import View, view_of

__all__ = ["Estimator", "LogisticRegression", "NearestPrefixes", "Ridge"]

Ints: TypeAlias = NDArray[np.int64]
Floats: TypeAlias = NDArray[np.float64]


def _normalize_encoder(model: Any) -> None:
    if model.encoder is not None:
        object.__setattr__(model, "encoder", as_encoder(model.encoder))


def _one_line(value: Any) -> str:
    """``repr`` without the line breaks other libraries put into long ones."""
    return " ".join((value if isinstance(value, str) else repr(value)).split())


def _check_alpha(alpha: float) -> None:
    check_range(alpha, "alpha", low=0, high=float("inf"), high_open=True)


def _encoder_of(model: Any, view: View) -> Encoder:
    chosen: Encoder = Aggregate() if model.encoder is None else model.encoder
    return chosen.fit(view.log)


def _matrix(encoder: Encoder, view: View) -> Floats:
    X = encoder._apply(view)
    if X.ndim != 2:
        raise OptionError(f"{encoder!r} makes a tensor; this model needs a matrix")
    return X.astype(np.float64, copy=False)


@dataclass(frozen=True, eq=False, repr=False)
class Ridge(Regressor):
    """Linear regression with an L2 penalty on any encoding.

    Minimizes ``|y - b - Z w|² + alpha |w|²``, where ``Z`` holds the features scaled to mean
    0 and standard deviation 1 on the training data.

    Parameters
    ----------
    encoder
        An encoder, a method name of :func:`encode`, or a list of them. ``None`` means
        ``Aggregate()``.
    alpha
        Strength of the penalty; 0 is least squares.
    nonnegative
        Replace negative predictions by 0, as fits a remaining time.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abcd*5", start="2024-01-01", step="1min")
    >>> model = ia.predict.Ridge(alpha=0).fit(log)
    >>> model.predict(log)[:4].round(6) + 0
    array([180., 120.,  60.,   0.])
    """

    encoder: EncoderLike | None = None
    alpha: float = 1.0
    nonnegative: bool = False

    def __post_init__(self) -> None:
        _normalize_encoder(self)
        _check_alpha(self.alpha)

    @property
    def coefficients(self) -> dict[str, float]:
        """Weight of each feature, in target units per unit of the feature."""
        state = self._need()
        weights = state["weights"] / state["scale"]
        return dict(zip(state["encoder"].names, weights.tolist(), strict=True))

    def _learn_numbers(self, view: View, rows: Ints, y: Floats) -> Mapping[str, Any]:
        encoder = _encoder_of(self, view)
        X = _matrix(encoder, view)[rows]
        center, scale = center_and_scale(X)
        weights, intercept = ridge_fit((X - center) / scale, y, float(self.alpha))
        return {
            "encoder": encoder,
            "center": center,
            "scale": scale,
            "weights": weights,
            "intercept": intercept,
        }

    def _predict(self, view: View, state: Mapping[str, Any]) -> Floats:
        Z = (_matrix(state["encoder"], view) - state["center"]) / state["scale"]
        out: Floats = Z @ state["weights"] + state["intercept"]
        return np.maximum(out, 0.0) if self.nonnegative else out


@dataclass(frozen=True, eq=False, repr=False)
class LogisticRegression(Classifier):
    """Logistic regression with an L2 penalty on any encoding, for two or more classes.

    Minimizes the summed log loss plus ``alpha / 2 * |w|²`` on features scaled as in
    :class:`Ridge`, with a deterministic L-BFGS optimizer.

    Parameters
    ----------
    encoder
        As in :class:`Ridge`.
    alpha
        Strength of the penalty. With 0, perfectly separable classes have no finite
        solution and the optimizer stops at ``max_iter``.
    max_iter
        Largest number of optimizer steps.
    tol
        Stop when no component of the gradient of the mean loss exceeds this.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("axc*20, ayd*20")
    >>> wins = ia.predict.outcome(reaches="c", decided="mask")
    >>> model = ia.predict.LogisticRegression("last_state").fit(log, wins)
    >>> model.predict_proba(ia.EventLog.from_text("ax, ay"))[:, 1].round(2)
    array([0.49, 0.97, 0.49, 0.02])
    """

    encoder: EncoderLike | None = None
    alpha: float = 1.0
    max_iter: int = 500
    tol: float = 1e-5

    def __post_init__(self) -> None:
        _normalize_encoder(self)
        _check_alpha(self.alpha)
        check_int(self.max_iter, "max_iter")

    def _learn_codes(self, view: View, rows: Ints, y: Ints, n: int) -> Mapping[str, Any]:
        encoder = _encoder_of(self, view)
        X = _matrix(encoder, view)[rows]
        center, scale = center_and_scale(X)
        state = {"encoder": encoder, "center": center, "scale": scale}
        if n == 1:
            return {**state, "weights": np.zeros((X.shape[1], 1)), "intercepts": np.zeros(1)}
        Z = (X - center) / scale
        weights, intercepts = logistic_fit(Z, y, n, float(self.alpha), self.max_iter, self.tol)
        return {**state, "weights": weights, "intercepts": intercepts}

    def _proba(self, view: View, state: Mapping[str, Any]) -> Floats:
        Z = (_matrix(state["encoder"], view) - state["center"]) / state["scale"]
        scores = Z @ state["weights"] + state["intercepts"]
        if len(state["classes"]) == 2:
            scores = np.concatenate((np.zeros_like(scores), scores), axis=1)
        return softmax(scores)


@dataclass(frozen=True, eq=False, repr=False)
class NearestPrefixes(Classifier):
    """Class shares among the ``k`` most similar training prefixes.

    Similarity is the Euclidean distance between encodings, scaled as in :class:`Ridge`.
    Training prefixes as close as the ``k``-th one all count, so the order of the cases does
    not matter. Every prediction compares with every training prefix: use it for thousands
    of prefixes, not for millions.

    Parameters
    ----------
    k
        Number of neighbours.
    encoder
        As in :class:`Ridge`.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("axc*5, ayd*5")
    >>> model = ia.predict.NearestPrefixes(k=3).fit(log, ia.predict.outcome(ends_with="c"))
    >>> model.predict_proba(ia.EventLog.from_text("ax"))
    array([[0.5, 0.5],
           [0. , 1. ]])
    """

    k: int = 10
    encoder: EncoderLike | None = None

    def __post_init__(self) -> None:
        check_int(self.k, "k")
        _normalize_encoder(self)

    def _learn_codes(self, view: View, rows: Ints, y: Ints, n: int) -> Mapping[str, Any]:
        encoder = _encoder_of(self, view)
        X = _matrix(encoder, view)[rows]
        center, scale = center_and_scale(X)
        return {
            "encoder": encoder,
            "center": center,
            "scale": scale,
            "points": (X - center) / scale,
            "votes": np.eye(n)[y],
        }

    def _proba(self, view: View, state: Mapping[str, Any]) -> Floats:
        points, votes = state["points"], state["votes"]
        Z = (_matrix(state["encoder"], view) - state["center"]) / state["scale"]
        k = min(self.k, points.shape[0])
        norms = np.sum(points**2, axis=1)
        out = np.empty((Z.shape[0], votes.shape[1]))
        for lo in range(0, Z.shape[0], 512):
            part = Z[lo : lo + 512]
            size = np.sum(part**2, axis=1)[:, None] + norms
            distance = size - 2 * part @ points.T
            kth = np.partition(distance, k - 1, axis=1)[:, k - 1 : k]
            near = (distance <= kth + 1e-9 * (1 + size)).astype(np.float64)
            out[lo : lo + 512] = near @ votes / near.sum(axis=1, keepdims=True)
        return out


@dataclass(frozen=True, eq=False, repr=False)
class Estimator(Model):
    """Use a model of another library, such as scikit-learn, on an encoding.

    Works with any object that has ``fit(X, y)`` and ``predict(X)``. It counts as a
    classifier if it also has ``predict_proba(X)`` and, once fitted, ``classes_``.

    Parameters
    ----------
    estimator
        The unfitted object. ``fit`` works on a deep copy.
    encoder
        As in :class:`Ridge`; :class:`Sequence` gives the estimator the 3-D tensor.

    Examples
    --------
    >>> import intarsia as ia
    >>> class Largest:  # stands for e.g. sklearn.ensemble.RandomForestRegressor()
    ...     def fit(self, X, y):
    ...         self.value = y.max()
    ...
    ...     def predict(self, X):
    ...         return np.full(len(X), self.value)
    >>> log = ia.EventLog.from_text("abc", start="2024-01-01", step="1min")
    >>> ia.predict.Estimator(Largest(), "bag").fit(log).predict(log)
    array([120., 120., 120.])
    """

    estimator: Any
    encoder: EncoderLike | None = None

    def __post_init__(self) -> None:
        _normalize_encoder(self)
        if not callable(getattr(self.estimator, "fit", None)) or not callable(
            getattr(self.estimator, "predict", None)
        ):
            raise PieceError(f"an estimator needs fit() and predict(), got {self.estimator!r}")

    @property
    def kind(self) -> Literal["classification", "regression"]:
        return "classification" if hasattr(self.estimator, "predict_proba") else "regression"

    def _default_target(self) -> Piece[EventLog, Any] | None:
        return Regressor()._default_target() if self.kind == "regression" else None

    @property
    def classes(self) -> NDArray[Any]:
        """The classes, in the order of the columns of :meth:`predict_proba`."""
        classes = np.array(self._need()["model"].classes_)  # a copy: the original stays writable
        classes.flags.writeable = False
        return classes

    def _learn(self, view: View, rows: Ints, y: NDArray[Any]) -> Mapping[str, Any]:
        if self.kind == "regression" and y.dtype.kind not in "iuf":
            raise PieceError(
                f"{_one_line(self.estimator)} has no predict_proba(), so it counts as a "
                f"regressor, but the target has labels such as {y[0]}. Use a classifier with "
                "probabilities; scikit-learn can add them with CalibratedClassifierCV(...)"
            )
        if self.kind == "classification" and y.dtype.kind == "f":
            raise PieceError(
                f"{_one_line(self.estimator)} is a classifier, but the target has numbers such "
                f"as {y[0]}. Use a regressor"
            )
        encoder = _encoder_of(self, view)
        model = copy.deepcopy(self.estimator)
        model.fit(encoder._apply(view)[rows], y)
        return {"encoder": encoder, "model": model}

    def predict(self, log: EventLog, /) -> NDArray[Any]:
        """Return the prediction of the estimator for every prefix of a log."""
        return self._call("predict", log)

    def predict_proba(self, log: EventLog, /) -> Floats:
        """Return class probabilities, if the estimator offers them."""
        if self.kind != "classification":
            raise PieceError(f"{self.estimator!r} has no predict_proba()")
        return self._call("predict_proba", log)

    def __repr__(self) -> str:
        return _one_line(super().__repr__())

    def _call(self, method: str, log: EventLog) -> NDArray[Any]:
        state = self._need()
        X = state["encoder"]._apply(view_of(log))
        if X.shape[0] == 0:  # most libraries refuse an empty matrix
            return np.empty((0, len(self.classes)) if method == "predict_proba" else 0)
        return np.asarray(getattr(state["model"], method)(X))
