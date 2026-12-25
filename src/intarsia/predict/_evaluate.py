"""How good predictions are, how early, and compared with what."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from contextlib import nullcontext
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    COUNT,
    SECONDS,
    SHARE,
    EmptyLogError,
    EventLog,
    OptionError,
    Piece,
    PieceError,
    SchemaError,
    Seed,
    Table,
    as_rng,
    check_choice,
    ignore_missing_activities,
    piece,
)
from intarsia.models import DFG
from intarsia.predict._encoded import LogisticRegression, Ridge
from intarsia.predict._encoders import CaseAttributes, EncoderLike, _as_names, as_encoder
from intarsia.predict._labels import (
    next_activity,
    remaining_events,
    remaining_time,
    time_to_next_event,
    warn_unknown_outcome,
)
from intarsia.predict._models import (
    BaseRate,
    Markov,
    MeanBaseline,
    Model,
    Target,
    TransitionSystem,
    known_labels,
    resolve_target,
)
from intarsia.predict._params import check_int
from intarsia.predict._prefixes import Overlap, is_prefix_log, temporal_split, view_of

__all__ = ["benchmark", "evaluate", "score"]

Ints: TypeAlias = NDArray[np.int64]
Floats: TypeAlias = NDArray[np.float64]
By: TypeAlias = Literal["prefix_length", "earliness", "overall"]

_LOG = logging.getLogger("intarsia.predict")
MAX_TRAIN_PREFIXES = 50_000
_DURATIONS = ("remaining_time", "time_to_next_event")
_EPS = 1e-15


# ---------------------------------------------------------------------- metrics


def _mean_by(values: Floats, group: Ints, n: int) -> Floats:
    with np.errstate(invalid="ignore"):
        out: Floats = np.bincount(group, weights=values, minlength=n) / np.bincount(
            group, minlength=n
        )
    return out


def auc(scores: Floats, positive: NDArray[np.bool_]) -> float:
    """Area under the ROC curve: P(score of a positive > score of a negative), ties half."""
    n_positive = int(np.count_nonzero(positive))
    n_negative = int(positive.shape[0]) - n_positive
    if n_positive == 0 or n_negative == 0:
        return float("nan")
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    rank_sum: float = ranks[positive].sum().item()
    return (rank_sum - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative)


def _classification(
    proba: Floats, classes: NDArray[Any], y: NDArray[Any], group: Ints, n: int, top_k: int
) -> dict[str, Any]:
    index = {c: i for i, c in enumerate(classes.tolist())}
    truth = np.fromiter((index.get(v, -1) for v in y.tolist()), dtype=np.int64, count=len(y))
    known, rows = truth >= 0, np.arange(truth.shape[0])
    p_true = np.where(known, proba[rows, truth], 0.0)
    if y.dtype.kind == "b":
        p_yes = proba[:, index[True]] if True in index else np.zeros(proba.shape[0])
        out = {
            "accuracy": _mean_by((np.argmax(proba, axis=1) == truth) * 1.0, group, n),
            "log_loss": _mean_by(-np.log(np.maximum(p_true, _EPS)), group, n),
            "brier": _mean_by((p_yes - y) ** 2, group, n),
        }
        order = np.argsort(group, kind="stable")
        parts = np.split(order, np.cumsum(np.bincount(group, minlength=n))[:-1])[:n]
        out["auc"] = np.array([auc(p_yes[part], y[part]) for part in parts], dtype=np.float64)
        return out
    # Rank of the true class; among equally probable classes the first one wins.
    earlier = np.arange(proba.shape[1]) < truth[:, None]
    ahead = (proba > p_true[:, None]) | ((proba == p_true[:, None]) & earlier)
    rank = np.where(known, ahead.sum(axis=1), proba.shape[1] + top_k)
    return {
        "accuracy": _mean_by((rank == 0) * 1.0, group, n),
        f"top{top_k}_accuracy": _mean_by((rank < top_k) * 1.0, group, n),
        "log_loss": _mean_by(-np.log(np.maximum(p_true, _EPS)), group, n),
        "brier": _mean_by((proba**2).sum(axis=1) - 2 * p_true + 1, group, n),
    }


def _regression(
    predicted: Floats, y: Floats, group: Ints, n: int, scale: float | None
) -> dict[str, Any]:
    error = predicted - y
    out = {
        "mae": _mean_by(np.abs(error), group, n),
        "rmse": np.sqrt(_mean_by(error**2, group, n)),
    }
    if scale is not None:
        out["nmae"] = out["mae"] / scale if scale > 0 else np.full(n, np.nan)
    return out


# ---------------------------------------------------------------------- evaluate


@piece
def evaluate(
    log: EventLog,
    /,
    *,
    model: Model,
    target: Target | None = None,
    by: By = "prefix_length",
    min_length: int = 1,
    max_length: int | None = None,
    bins: int = 10,
    top_k: int = 3,
    normalize_by: float | None = None,
) -> Table:
    """Measure the predictions of a fitted model on a test log.

    Parameters
    ----------
    log
        The test log: complete cases, or a prefix log with ``target`` given as an array.
    model
        A fitted model.
    target
        What was to be predicted, as in :meth:`Model.fit`; by default what the model was
        fitted with. Prefixes without a label are left out.
    by
        ``"prefix_length"``: one row per number of events seen. ``"earliness"``: one row per
        share of the case that has happened, in ``bins`` steps, which compares short and
        long cases at the same stage; ``progress`` is the upper end of the step.
        ``"overall"``: a single row.
    min_length, max_length
        Consider only prefixes of these lengths.
    bins
        Number of steps for ``by="earliness"``.
    top_k
        ``k`` of the top-k accuracy.
    normalize_by
        Denominator of ``nmae``. The default for durations is the mean case duration of the
        test log; other targets have no default and no ``nmae`` column.

    Returns
    -------
    Table
        ``n``, the number of prefixes, and

        * for classes ``accuracy``, ``top3_accuracy``, ``log_loss`` and ``brier`` (squared
          distance between the probabilities and the truth, summed over the classes);
        * for yes/no targets ``accuracy``, ``log_loss``, ``brier`` (squared error of the
          probability of yes) and ``auc`` (``nan`` where only one answer occurs);
        * for numbers ``mae``, ``rmse`` and ``nmae``. The errors of a duration are in seconds
          and print as durations.

    Notes
    -----
    Long prefixes exist only for long cases, so rows for different lengths describe
    different cases. A class that never occurred in training has probability 0, which
    counts as 1e-15 in the log loss.

    Examples
    --------
    >>> import intarsia as ia
    >>> train = ia.EventLog.from_text("abc*3, axc", start="2024-01-01", step="1min")
    >>> test = ia.EventLog.from_text("abc, axc", start="2024-02-01", step="2min")
    >>> model = ia.predict.MeanBaseline(by_length=True).fit(train)
    >>> ia.predict.evaluate(test, model=model)
    prefix_length  n  mae  rmse  nmae
                1  2   2m    2m   0.5
                2  2   1m    1m  0.25
                3  2   0s    0s     0
    [3 rows × 5 columns]
    """
    if not isinstance(model, Model):
        raise PieceError(
            f"evaluate() needs an intarsia.predict model, got {model!r}; "
            "wrap others in Estimator(...)"
        )
    _check_grouping(by, min_length, max_length, bins, top_k)
    known_target = model.target
    wanted = known_target if target is None else target
    if wanted is None:
        raise PieceError(
            "the model was fitted with an array of labels, so say what the truth is: "
            "evaluate(test, model=model, target=...)"
        )
    # The names in the model's own target were checked when it was fitted; that the test log
    # happens to lack one of them is no mistake of the caller.
    with ignore_missing_activities() if target is None else nullcontext():
        y = resolve_target(log, wanted, view_of(log).n)
    return _measure(log, model, y, wanted, by, min_length, max_length, bins, top_k, normalize_by)


def _check_grouping(
    by: str, min_length: int, max_length: int | None, bins: int = 10, top_k: int = 3
) -> None:
    check_choice(by, ("prefix_length", "earliness", "overall"), "by")
    check_int(min_length, "min_length")
    check_int(max_length, "max_length", optional=True)
    check_int(bins, "bins")
    check_int(top_k, "top_k")


def _measure(
    log: EventLog,
    model: Model,
    y: NDArray[Any],
    target: Target,
    by: By,
    min_length: int = 1,
    max_length: int | None = None,
    bins: int = 10,
    top_k: int = 3,
    normalize_by: float | None = None,
) -> Table:
    """Compare the predictions of a fitted model with the labels ``y`` of all prefixes."""
    lengths = view_of(log).lengths
    known, _ = known_labels(y)
    known = known & (lengths >= min_length)
    if max_length is not None:
        known &= lengths <= max_length
    rows = np.flatnonzero(known)
    _, truth = known_labels(y[rows])

    keys: dict[str, Any]
    if by == "overall":
        keys, group = {}, np.zeros(rows.shape[0], dtype=np.int64)
        n = 1
    else:
        if by == "earliness":
            if is_prefix_log(log):
                raise SchemaError(
                    "a prefix log does not say how long its cases become; pass the original log "
                    "for by='earliness'"
                )
            total = log.case_lengths[log.case_index]
            stage = -(-lengths * bins // total)  # rounded up, in exact integer arithmetic
        else:
            stage = lengths
        found, group = np.unique(stage[rows], return_inverse=True)
        n = found.shape[0]
        keys = {"progress": found / bins} if by == "earliness" else {by: found}

    if model.kind == "classification":
        proba = np.asarray(model.predict_proba(log))[rows]  # type: ignore[attr-defined]
        if truth.shape[0] == 0:
            truth = truth.astype(model.classes.dtype)  # type: ignore[attr-defined]
        classes = model.classes  # type: ignore[attr-defined]
        metrics = _classification(proba, classes, truth, group, n, top_k)
    else:
        if truth.dtype.kind not in "biuf":
            raise PieceError(f"{model!r} predicts numbers, but the target has other labels")
        scale = normalize_by
        if scale is None and isinstance(target, Piece) and target.name in _DURATIONS:
            scale = float(log.case_durations().mean()) if log.n_cases else float("nan")
        predicted = np.asarray(model.predict(log), dtype=np.float64)[rows]
        metrics = _regression(predicted, truth.astype(np.float64), group, n, scale)
    table = Table({**keys, "n": np.bincount(group, minlength=n), **metrics})
    return table.with_units(_units(table.columns, target.name if isinstance(target, Piece) else ""))


def _units(columns: Iterable[str], target: str) -> dict[str, str]:
    """Units of the columns of an evaluation."""
    error = SECONDS if target in _DURATIONS else "events" if target == "remaining_events" else None
    units = {"n": COUNT, "prefix_length": COUNT, "progress": SHARE}
    for column in columns:
        if column.endswith("accuracy"):
            units[column] = SHARE
        elif column in ("mae", "rmse") and error is not None:
            units[column] = error
    return {column: unit for column, unit in units.items() if column in columns}


@piece
def score(
    log: EventLog,
    /,
    *,
    model: Model,
    metric: str | None = None,
    target: Target | None = None,
    min_length: int = 1,
    max_length: int | None = None,
) -> float:
    """Return one overall metric of a fitted model on a test log.

    Parameters
    ----------
    model
        A fitted model.
    metric
        A column of :func:`evaluate`; by default ``"accuracy"`` for classes and ``"mae"``
        for numbers.
    target, min_length, max_length
        As in :func:`evaluate`.

    Examples
    --------
    Compare settings with the experiment runner:

    >>> import intarsia as ia
    >>> train = ia.EventLog.from_text("abab*5, abba*5")
    >>> test = ia.EventLog.from_text("abab, abba, abab")
    >>> experiment = ia.experiment.Experiment(
    ...     ia.predict.fit(model=ia.predict.Markov()),
    ...     logs=train,
    ...     params={"fit.model": [ia.predict.Markov(order=k) for k in (0, 1, 3)]},
    ...     metrics={"accuracy": lambda model: ia.predict.score(test, model=model)},
    ... )
    >>> experiment.run().table()["accuracy"].round(2)
    array([0.5 , 0.67, 0.92])
    """
    table = evaluate(
        log, model=model, target=target, by="overall", min_length=min_length, max_length=max_length
    )
    chosen = metric or ("accuracy" if model.kind == "classification" else "mae")
    check_choice(chosen, table.columns[1:], "metric", where="score()")
    return float(table[chosen][0])


# ---------------------------------------------------------------------- benchmark

_TASKS: dict[str, Piece[EventLog, Any]] = {
    "next_activity": next_activity(end=DFG.END),
    "remaining_time": remaining_time(),
    "remaining_events": remaining_events(),
    "time_to_next_event": time_to_next_event(),
}


def _task(task: str | Piece[EventLog, Any]) -> Piece[EventLog, Any]:
    if isinstance(task, Piece):
        if task.name == "outcome" and "decided" not in task.params:
            return task.with_params(decided="mask")
        return task
    if task == "outcome":
        raise OptionError(
            "say which outcome to predict, e.g. task=ia.predict.outcome(reaches='pay') or "
            "task=ia.predict.outcome(longer_than='7d')"
        )
    if task not in _TASKS:
        raise OptionError(
            f"task must be one of {list(_TASKS)} or a label function such as "
            f"outcome(reaches='pay'), got {task!r}"
        )
    return _TASKS[task]


@piece
def benchmark(
    log: EventLog,
    /,
    *,
    task: str | Piece[EventLog, Any] = "next_activity",
    models: Iterable[Model] | None = None,
    encodings: Iterable[EncoderLike] = ("last_state", "aggregate"),
    case_attributes: str | Iterable[str] = (),
    test: float = 0.2,
    overlap: Overlap = "cut",
    by: By = "overall",
    min_length: int = 1,
    max_length: int | None = None,
    max_train_prefixes: int | None = MAX_TRAIN_PREFIXES,
    seed: Seed = 0,
) -> Table:
    """Compare models on one task, trained on the past and tested on later cases.

    Splits the log with :func:`temporal_split`, fits every model to the first part and
    evaluates it on the second. The trivial baselines are always included: a model that
    does not beat them has learned nothing useful.

    Parameters
    ----------
    task
        ``"next_activity"`` (including the end of the case), ``"remaining_time"``,
        ``"remaining_events"``, ``"time_to_next_event"``, or a label function without its
        log. The outcome needs to be spelled out: ``outcome(reaches="pay")``. Prefixes that
        already give the outcome away are left out unless you pass ``decided="keep"``.
    models
        Unfitted models. By default counting models (:class:`Markov` or
        :class:`TransitionSystem`) and a linear model.
    encodings
        Encodings for the models whose ``encoder`` is ``None``; each such model runs once
        per encoding.
    case_attributes
        Case attributes to add to each of these encodings. Only use what is known when a
        case starts.
    test, overlap
        As in :func:`temporal_split`.
    by, min_length, max_length
        As in :func:`evaluate`; ``by="prefix_length"`` gives one row per model and length.
    max_train_prefixes
        Models with an encoding, whose training is the slow part, see at most this many
        training prefixes, drawn at random and the same for all of them; ``None`` uses all.
        Counting models always use every prefix, and so does the evaluation.
    seed
        Random seed of that sample.

    Returns
    -------
    Table
        ``model``, ``encoding`` (empty for models without one) and the columns of
        :func:`evaluate`, baselines first. ``table.meta`` holds the number of cases and
        prefixes behind it, and a ``note`` if the training prefixes were sampled.

    Raises
    ------
    MissingRoleError
        If the log is order-only: a split by time needs timestamps.

    Notes
    -----
    To follow a long run, turn on the log messages of the standard library:
    ``logging.basicConfig()`` and ``logging.getLogger("intarsia.predict").setLevel("INFO")``.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abcd, axyd, " * 20, start="2024-01-01", case_step="3h")
    >>> table = ia.predict.benchmark(log, encodings=["last_state"])
    >>> table.select("model", "encoding", "accuracy")
    model                     encoding     accuracy
    BaseRate()                                25.0%
    BaseRate(by_length=True)                 75.0%
    Markov()                                  87.5%
    Markov(order=3)                           87.5%
    LogisticRegression()      LastState()     87.5%
    [5 rows × 3 columns]
    """
    target = _task(task)
    _check_grouping(by, min_length, max_length)
    check_int(max_train_prefixes, "max_train_prefixes", optional=True)
    encoders = [as_encoder(e) for e in encodings]
    extra = _as_names(case_attributes, "case_attributes")
    if extra:
        encoders = [e + CaseAttributes(extra) for e in encoders]
    train, held_out = temporal_split(log, test=test, overlap=overlap)
    if train.n_cases == 0:
        raise EmptyLogError("no training case ended before the test period; use overlap='cut'")
    # Check the names a target mentions on the whole log, then look at its parts in peace.
    if target.name == "outcome":
        warn_unknown_outcome(log, target.params)
    elif target.name not in _TASKS:
        target(log)
    with ignore_missing_activities():
        y = resolve_target(train, target, train.n_events)
        truth = resolve_target(held_out, target, held_out.n_events)
    known, values = known_labels(y)
    if values.shape[0] == 0:
        raise EmptyLogError(f"no training prefix has a label for {target!r}")
    regression = values.dtype.kind in "iuf"
    baselines: Sequence[Model]
    if regression:
        baselines = (MeanBaseline(), MeanBaseline(by_length=True))
    else:
        baselines = (BaseRate(), BaseRate(by_length=True))
    chosen = _defaults(target, regression) if models is None else list(models)
    for model in chosen:
        if not isinstance(model, Model):
            raise PieceError(
                f"models must be intarsia.predict models, got {model!r}; "
                "wrap others in Estimator(...)"
            )
        if (model.kind == "regression") != regression:
            wanted = "a number" if regression else "a class"
            raise OptionError(
                f"{model!r} does not fit the task {target!r}, which predicts {wanted}"
            )

    runs: list[tuple[str, str, Model]] = []
    for model in [*baselines, *(m for m in chosen if m not in baselines)]:
        params = model.get_params(defaults=True)
        if "encoder" not in params:
            runs.append((repr(model), "", model))
        elif params["encoder"] is not None:
            runs.append((repr(model.with_params(encoder=None)), repr(params["encoder"]), model))
        else:
            runs += [(repr(model), repr(e), model.with_params(encoder=e)) for e in encoders]

    available, sampled = int(np.count_nonzero(known)), y
    capped = max_train_prefixes is not None and available > max_train_prefixes
    if capped:
        sampled = _sample_labels(y, known, max_train_prefixes or 0, seed)
        _LOG.info(
            "models with an encoding train on %s of %s prefixes",
            f"{max_train_prefixes:,}",
            f"{available:,}",
        )

    tables = []
    for i, (name, encoding, model) in enumerate(runs, start=1):
        label = f"{name} on {encoding}" if encoding else name
        _LOG.info("%d of %d: fitting %s", i, len(runs), label)
        encoded = "encoder" in model.get_params(defaults=True)
        fitted = model.fit(train, sampled if encoded else y)
        _LOG.info("%d of %d: evaluating %s", i, len(runs), label)
        found = _measure(held_out, fitted, truth, target, by, min_length, max_length)
        tables.append(
            Table(
                {"model": [name] * len(found), "encoding": [encoding] * len(found)}
                | {column: found[column] for column in found.columns}
            )
        )
    table = Table({c: np.concatenate([t[c] for t in tables]) for c in tables[0].columns})
    used = max_train_prefixes if capped else available
    facts: dict[str, Any] = {
        "task": repr(target),
        "train_cases": train.n_cases,
        "test_cases": held_out.n_cases,
        "train_prefixes": available,
        "encoded_train_prefixes": used,
    }
    if capped:
        facts["note"] = (
            f"Models with an encoding were trained on a random sample of {used:,} of "
            f"{available:,} training prefixes (max_train_prefixes={max_train_prefixes}); "
            "all other models on every prefix."
        )
    units = _units(table.columns, target.name)
    return table.with_units(units).with_meta(facts)


def _sample_labels(
    y: NDArray[Any], known: NDArray[np.bool_], size: int, seed: Seed
) -> NDArray[Any]:
    """The labels with all but a random ``size`` of the known ones removed."""
    hidden = np.ones(y.shape[0], dtype=bool)
    hidden[as_rng(seed).choice(np.flatnonzero(known), size, replace=False)] = False
    out = y.astype(np.float64 if y.dtype.kind in "iuf" else object)  # a copy
    out[hidden] = np.nan if out.dtype.kind == "f" else None
    return out


def _defaults(target: Piece[EventLog, Any], regression: bool) -> list[Model]:
    if regression:
        ours = target.name in _TASKS  # all of these are nonnegative
        return [
            TransitionSystem(state="set"),
            TransitionSystem(state="multiset"),
            TransitionSystem(state="sequence"),
            Ridge(nonnegative=ours),
        ]
    if target.name == "outcome":
        return [Markov(), LogisticRegression()]
    return [Markov(), Markov(order=3), LogisticRegression()]
