"""Run a pipeline over a grid of parameters, logs and repetitions."""

from __future__ import annotations

import inspect
import itertools
import math
import os
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np

from intarsia.core import (
    COUNT,
    SECONDS,
    SHARE,
    EventLog,
    FunctionPiece,
    OptionError,
    Piece,
    PieceError,
    PieceFactory,
    Pipeline,
    Result,
    SchemaError,
    Seed,
    Table,
    as_piece,
    count_noun,
    ignore_missing_activities,
    pipeline,
)
from intarsia.experiment import stats as st
from intarsia.experiment._ab import rng_for, root_seed
from intarsia.experiment._cache import Cache, describe, digest, secrets_of, shown, token
from intarsia.experiment._metrics import Metric, only_filters, warn_unknown
from intarsia.experiment._parallel import run_tasks, worker_count
from intarsia.experiment._special import t_ppf2

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["Experiment", "ExperimentResult"]

Grid: TypeAlias = Mapping[str, Iterable[Any]]
Config: TypeAlias = dict[str, Any]

_FIXED = ("config", "log", "repetition", "runtime", "error")


# ---------------------------------------------------------------------- results


@dataclass(frozen=True, repr=False)
class ExperimentResult(Result):
    """What an :class:`Experiment` measured.

    :meth:`table` has one row per run; :meth:`aggregate`, :meth:`pivot` and :meth:`best`
    summarize it, and :meth:`plot` draws it. In a notebook the result shows its table.

    Attributes
    ----------
    params, metrics
        Names of the parameter and metric columns. A metric that returns several numbers
        has one column for each, such as ``"quality.fitness"``.
    seed
        Seed that reproduces the run.
    outputs
        Pipeline results aligned with the rows, if ``keep_outputs`` was set.
    units
        ``{metric: unit}`` where the unit is known: ``"seconds"`` for ``runtime`` and for
        duration metrics, ``"share"``, ``"events"``, or the unit given to :func:`metric`.

    Examples
    --------
    Made by :meth:`Experiment.run`:

    >>> import intarsia as ia
    >>> from intarsia.experiment import Experiment
    >>> def edges(dfg):
    ...     return dfg.n_edges
    >>> result = Experiment(
    ...     ia.filters.top_variants() | ia.as_piece(ia.DFG.from_log, name="dfg"),
    ...     logs=ia.datasets.simple("L1"),
    ...     params={"top_variants.k": [1, 2]},
    ...     metrics=[edges],
    ... ).run()
    >>> result
    ExperimentResult(2 runs · 1 parameter · 1 metric)
    >>> result.table()["edges"].tolist(), result.best("edges")["top_variants.k"]
    ([3, 6], 2)
    """

    _table: Table
    params: tuple[str, ...]
    metrics: tuple[str, ...]
    seed: int
    outputs: tuple[Any, ...] | None = field(default=None, repr=False)
    units: Mapping[str, str] = field(default_factory=dict, repr=False)

    def __len__(self) -> int:
        return self.table().n_rows

    def table(self) -> Table:
        """Return one row per configuration, log and repetition.

        Columns: ``config`` (index), ``log``, ``repetition``, one per varied parameter, one
        per metric, ``runtime`` (seconds to compute the pipeline, counting the original
        time of cached steps) and ``error`` (empty if all went well). Failed values are
        ``nan``. Values of options that hold a secret appear as a short hash: those a piece
        declares ``sensitive``, and those called ``salt``, ``secret``, ``password``,
        ``token`` or ``key``.
        """
        return self._table

    def plot(self, **options: Any) -> Axes:
        """Draw a metric over the varied parameters.

        Short for ``intarsia.plot.metric_chart(result, **options)``; needs matplotlib.

        Examples
        --------
        >>> import intarsia as ia
        >>> experiment = ia.experiment.Experiment(
        ...     ia.filters.top_variants() | ia.as_piece(ia.DFG.from_log, name="dfg"),
        ...     logs=ia.datasets.simple("L1"),
        ...     params={"top_variants.k": [1, 2, 3]},
        ...     metrics={"edges": lambda dfg: dfg.n_edges},
        ... )
        >>> ax = experiment.run().plot(metric="edges")  # doctest: +SKIP
        """
        from intarsia.plot import metric_chart

        return metric_chart(self, **options)

    def _units(self, names: Iterable[str]) -> dict[str, str]:
        """Display units of the columns that hold values of metrics."""
        return {n: self.units[n] for n in names if self.units.get(n) in (SECONDS, SHARE)}

    @property
    def errors(self) -> Table:
        """The rows in which something failed."""
        return self._table.filter(np.array([bool(e) for e in self._table["error"].tolist()], bool))

    def _metric(self, name: str) -> np.ndarray[Any, np.dtype[np.float64]]:
        if name not in (*self.metrics, "runtime"):
            raise PieceError(f"no metric {name!r}; metrics are {[*self.metrics, 'runtime']}")
        column = self._table[name]
        if column.dtype.kind not in "biuf":
            raise PieceError(f"metric {name!r} is not numeric")
        return column.astype(np.float64)

    def aggregate(self, *, confidence: float = 0.95) -> Table:
        """Summarize the repetitions of every configuration and log.

        Returns
        -------
        Table
            ``config``, ``log``, the parameters, ``repetitions``, ``errors``, and for each
            numeric metric ``<metric>`` (mean), ``<metric>_std``, ``<metric>_low`` and
            ``<metric>_high``: a Student t confidence interval of the mean (``nan`` with
            fewer than two values). It covers the randomness that was repeated: of the
            seeds, and of the sample of cases when the experiment bootstraps its logs.
        """
        if not 0 < confidence < 1:
            raise OptionError(f"confidence must be between 0 and 1, got {confidence!r}")
        numeric = [m for m in self.metrics if self._table[m].dtype.kind in "biuf"]
        values = {m: self._metric(m) for m in numeric}
        rows = []
        for members in self._groups():
            first = self._table.row(members[0])
            row = {k: first[k] for k in ("config", "log", *self.params)}
            row["repetitions"] = len(members)
            row["errors"] = sum(bool(self._table["error"][i]) for i in members)
            for name in numeric:
                known = values[name][members]
                known = known[np.isfinite(known)]
                n = known.shape[0]
                mean = float(known.mean()) if n else math.nan
                std = float(known.std(ddof=1)) if n > 1 else math.nan
                half = t_ppf2(1 - confidence, n - 1) * std / math.sqrt(n) if n > 1 else math.nan
                row |= {
                    name: mean,
                    f"{name}_std": std,
                    f"{name}_low": mean - half,
                    f"{name}_high": mean + half,
                }
            rows.append(row)
        units = {"repetitions": COUNT, "errors": COUNT}
        for name, unit in self._units(numeric).items():
            units |= dict.fromkeys((name, *(f"{name}_{x}" for x in ("std", "low", "high"))), unit)
        return Table.from_records(rows, units=units)

    def _groups(self) -> list[list[int]]:
        groups: dict[tuple[Any, Any], list[int]] = {}
        keys = zip(self._table["config"].tolist(), self._table["log"].tolist(), strict=True)
        for i, key in enumerate(keys):
            groups.setdefault(key, []).append(i)
        return list(groups.values())

    def best(self, metric: str, /, *, maximize: bool = True, log: str | None = None) -> Config:
        """Return the configuration with the best mean of a metric over its repetitions.

        Parameters
        ----------
        metric
            A metric, or ``"runtime"``.
        maximize
            Whether larger is better.
        log
            Consider one input log only.

        Returns
        -------
        dict
            ``config``, ``log``, the parameters, and the mean of ``metric``. Pass
            ``config`` to :meth:`Experiment.pipeline` to get the pipeline back. The first
            of equally good configurations wins.
        """
        values = self._metric(metric)
        found: Config | None = None
        for members in self._groups():
            row = self._table.row(members[0])
            known = values[members]
            known = known[~np.isnan(known)]
            if (log is not None and row["log"] != log) or not known.shape[0]:
                continue
            mean = float(known.mean())
            if found is None or (mean > found[metric] if maximize else mean < found[metric]):
                found = {k: row[k] for k in ("config", "log", *self.params)} | {metric: mean}
        if found is None:
            raise PieceError(f"no configuration has a value for {metric!r}")
        return found

    def pivot(self, rows: str, columns: str, values: str, /) -> Table:
        """Cross-tabulate the mean of a metric over two parameters.

        Parameters
        ----------
        rows, columns
            Parameters, or ``"log"``, ``"config"`` or ``"repetition"``.
        values
            A metric, or ``"runtime"``. Everything not mentioned is averaged.

        Returns
        -------
        Table
            First column ``rows``; then one column ``"<columns>=<value>"`` per value.
        """
        axes = ("config", "log", "repetition", *self.params)
        for name in (rows, columns):
            if name not in axes:
                raise PieceError(f"no parameter {name!r}; choose from {list(axes)}")
        numbers = self._metric(values)
        down, across = self._table[rows].tolist(), self._table[columns].tolist()
        cells: dict[tuple[Any, Any], list[float]] = {}
        for r, c, v in zip(down, across, numbers.tolist(), strict=True):
            if not math.isnan(v):
                cells.setdefault((r, c), []).append(v)
        order = list(dict.fromkeys(down))
        data: dict[str, Any] = {rows: order}
        unit = self._units([values]).get(values)
        for c in dict.fromkeys(across):
            data[f"{columns}={c}"] = np.array(
                [np.mean(cells[r, c]) if (r, c) in cells else math.nan for r in order]
            )
        return Table(data, units=dict.fromkeys(list(data)[1:], unit) if unit else {})

    def __repr__(self) -> str:
        failed = self.errors.n_rows
        note = f" · {failed} with errors" if failed else ""
        return (
            f"ExperimentResult({count_noun(len(self), 'run')} · "
            f"{count_noun(len(self.params), 'parameter')} · "
            f"{count_noun(len(self.metrics), 'metric')}{note})"
        )


# ---------------------------------------------------------------------- experiment


def _names(function: Any) -> list[inspect.Parameter]:
    try:
        return list(inspect.signature(function).parameters.values())
    except (TypeError, ValueError):
        return []


def _call_style(function: Any, name: str) -> str:
    """How a metric function wants its input: see :class:`Experiment`."""
    if isinstance(function, Metric):
        if function.kind == "distribution":
            raise PieceError(f"metric {name!r} is a distribution, not one number per result")
        return "metric"
    if not callable(function):
        raise PieceError(f"metric {name!r} must be a function, got {type(function).__name__}")
    if isinstance(function, FunctionPiece | PieceFactory):
        target = function.func if isinstance(function, FunctionPiece) else function
        bound = function.params if isinstance(function, FunctionPiece) else {}
        options = [p.name for p in _names(target)[1:]]
        return "model" if "model" in options and "model" not in bound else "result"
    if isinstance(function, Piece):
        return "result"
    params = _names(function)
    kinds = inspect.Parameter
    positional = [
        p
        for p in params
        if p.kind in (kinds.POSITIONAL_ONLY, kinds.POSITIONAL_OR_KEYWORD)
        and (p.default is kinds.empty or p.name == "log")
    ]
    if len(positional) >= 2:
        return "both"
    if any(p.name == "log" and p.kind is kinds.KEYWORD_ONLY for p in params):
        return "keyword"
    return "result"


def _measure(function: Any, style: str, result: Any, log: EventLog) -> Any:
    if style == "metric":
        if not isinstance(result, EventLog):
            raise PieceError(f"needs an EventLog, but the pipeline made a {type(result).__name__}")
        with ignore_missing_activities():
            values, _ = function.measure(result)
        if isinstance(values, float):
            return values
        known = values[~np.isnan(values)]
        return st.evaluate(known, function.stat) if known.shape[0] else math.nan
    if style == "model":
        value = as_piece(function).with_params({"model": result})(log)
    elif style == "both":
        value = function(result, log)
    elif style == "keyword":
        value = function(result, log=log)
    else:
        value = function(result)
    if isinstance(value, Table) and value.n_rows == 1:
        value = value.row(0)
    if isinstance(value, Mapping):
        return {str(k): _scalar(v) for k, v in value.items()}
    return _scalar(value)


def _scalar(value: Any) -> int | float | str | None:
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value[()]
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, int | float | str):
        return value
    if hasattr(value, "__float__") and not isinstance(value, np.ndarray):
        return float(value)  # a result object that stands for a number, such as a precision
    raise PieceError(f"returned {type(value).__name__} instead of one number")


class Experiment:
    """A pipeline to run in many variants: parameters × logs × repetitions.

    Nothing runs until :meth:`run`. Building the experiment checks the parameter names.

    Parameters
    ----------
    flow
        A piece or pipeline. The input log is its subject.
    logs
        One log, or a ``{name: log}`` mapping.
    params
        ``{"step.option": [values]}``, all combinations of which are run; keys are those of
        ``flow.get_params(defaults=True)``, and a bare option name works if only one step
        has it. A list of such mappings runs several grids one after the other.
    metrics
        ``{name: function}``, or a list of named functions. Each gives one number per run,
        or several as a mapping or a table with one row, which become the columns
        ``"<name>.<key>"``. A function is called with the pipeline's result, or with
        ``(result, log)`` if it takes two arguments; ``log`` is the original input log. A
        piece of the log with a ``model`` option is called as ``f(log, model=result)``, so
        the measures of :mod:`intarsia.conform` can be used as they are:
        ``{"fitness": ia.conform.fitness, "precision": ia.conform.precision}``.
        If the pipeline returns an event log, a :class:`Metric` such as ``duration()``
        works too.
    repeats
        Repetitions of every configuration. Repeating needs something random: a step with
        a ``seed`` option left at ``None``, or ``bootstrap=True``.
    bootstrap
        Run every repetition on a bootstrap sample of the cases (all configurations on the
        same samples), to see how much results depend on the cases at hand. Metrics still
        get the original log.
    seed
        Root of all seeds.

    Notes
    -----
    **Seeds.** A step whose ``seed`` is ``None`` gets one derived from the root seed, the
    content of the log, the repetition, and the steps and parameters up to and including
    itself. It does not depend on the order of execution or on ``n_jobs``, and variants
    that differ only in later steps share it, so they are compared on the same random draw.
    A seed you set yourself is left alone.

    **Caching.** Pipeline prefixes that several configurations share are computed once (per
    process, or once in total with a :class:`Cache` on disk).

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import Experiment
    >>> def edges(dfg):
    ...     return dfg.n_edges
    >>> def coverage(dfg, log):
    ...     return dfg.n_cases / log.n_cases
    >>> flow = ia.filters.top_variants() | ia.as_piece(ia.DFG.from_log, name="dfg")
    >>> experiment = Experiment(
    ...     flow,
    ...     logs=ia.datasets.simple("L1"),
    ...     params={"top_variants.k": [1, 2, 3]},
    ...     metrics=[edges, coverage],
    ... )
    >>> experiment
    Experiment(top_variants() | dfg() · 3 configurations × 1 log × 1 repetition)
    >>> result = experiment.run()
    >>> result.table().select("top_variants.k", "edges", "coverage")
    top_variants.k  edges  coverage
                 1      3       0.5
                 2      6  0.833333
                 3      8         1
    [3 rows × 3 columns]
    >>> result.best("coverage")["top_variants.k"]
    3
    """

    def __init__(
        self,
        flow: Piece[Any, Any] | Callable[[Any], Any],
        /,
        *,
        logs: EventLog | Mapping[str, EventLog],
        params: Grid | Sequence[Grid] | None = None,
        metrics: Mapping[str, Any] | Iterable[Any] | None = None,
        repeats: int = 1,
        bootstrap: bool = False,
        seed: Seed = 0,
    ) -> None:
        self._flow = pipeline(flow)
        named = {"log": logs} if isinstance(logs, EventLog) else dict(logs)
        for name, log in named.items():
            if not isinstance(name, str) or not isinstance(log, EventLog):
                raise SchemaError(f"logs must map names to event logs, got {name!r}: {type(log)}")
        if not named:
            raise SchemaError("an experiment needs at least one log")
        self._logs: dict[str, EventLog] = named
        self._configs, self._params = _expand(self._flow, params)
        self._metrics = _named_metrics(metrics)
        clash = sorted({*_FIXED, *self._params} & set(self._metrics))
        if clash:
            raise PieceError(f"metric names {clash} are taken by other columns; rename them")
        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
            raise OptionError(f"repeats must be a positive int, got {repeats!r}")
        self._repeats, self._bootstrap = repeats, bool(bootstrap)
        self._seed = root_seed(seed)
        if repeats > 1 and not bootstrap and not any(map(_open_seeds, self._flows())):
            raise PieceError(
                "all repetitions would be identical: no step has a seed option left at None. "
                "Use bootstrap=True to repeat on resampled cases, or repeats=1"
            )

    @property
    def configs(self) -> tuple[Config, ...]:
        """The parameter combinations, with their real (also secret) values."""
        return tuple(dict(config) for config in self._configs)

    def pipeline(self, config: int | Config, /) -> Pipeline[Any, Any]:
        """Return the pipeline of a configuration, by index or as given by ``best()``."""
        index = config["config"] if isinstance(config, dict) else config
        return self._flow.with_params(self._configs[index])

    def _flows(self) -> Iterable[Pipeline[Any, Any]]:
        return (self.pipeline(i) for i in range(len(self._configs)))

    def __len__(self) -> int:
        return len(self._configs) * len(self._logs) * self._repeats

    def __repr__(self) -> str:
        sizes = " × ".join(
            count_noun(n, word)
            for n, word in (
                (len(self._configs), "configuration"),
                (len(self._logs), "log"),
                (self._repeats, "repetition"),
            )
        )
        return f"Experiment({describe(self._flow)} · {sizes})"

    def run(
        self,
        *,
        n_jobs: int = 1,
        cache: Cache | str | os.PathLike[str] | bool = True,
        keep_outputs: bool = False,
    ) -> ExperimentResult:
        """Run every configuration on every log, in every repetition.

        Parameters
        ----------
        n_jobs
            Worker processes, ``-1`` for all CPUs. Results do not depend on it. Workers
            must be able to import your functions, so define them at the top level of a
            module (a ``.py`` file). For functions defined in a notebook cell, lambdas, or
            in a script without an ``if __name__ == "__main__":`` line, a warning says so
            and the experiment runs in this process.
        cache
            ``True``: a fresh in-memory cache. A :class:`Cache` or a directory: reuse
            results of earlier runs. ``False``: compute everything anew.
        keep_outputs
            Keep the pipeline results in ``result.outputs``.

        Returns
        -------
        ExperimentResult
            An error in a step or metric is recorded in the ``error`` column and does not
            stop the other runs.

        Raises
        ------
        IntarsiaError
            If a worker process dies, for example because memory ran out.
        """
        if all(only_filters(flow.steps) for flow in self._flows()):
            known = dict.fromkeys(a for log in self._logs.values() for a in log.activities)
            named = [f for f, _ in self._metrics.values() if isinstance(f, Metric)]
            warn_unknown(named, tuple(known), "Experiment.run()")
        if isinstance(cache, bool):
            store = Cache() if cache else None
        else:
            store = cache if isinstance(cache, Cache) else Cache(cache)
        tasks = [
            (name, c, r)
            for name in self._logs
            for c in range(len(self._configs))
            for r in range(self._repeats)
        ]
        # Runs that share a prefix go next to each other, hence to the same worker.
        flows = [[digest(s) if s else "" for s in map(token, f.steps)] for f in self._flows()]
        order = sorted(
            range(len(tasks)), key=lambda i: (tasks[i][0], tasks[i][2], flows[tasks[i][1]])
        )
        workers = worker_count(n_jobs, len(tasks))
        size = 1 if workers == 1 else math.ceil(len(tasks) / (4 * workers))
        chunks = [order[i : i + size] for i in range(0, len(order), size)]
        shared = (self, store, keep_outputs)
        done = run_tasks(_run_chunk, shared, [[tasks[i] for i in c] for c in chunks], n_jobs)
        records: list[Any] = [None] * len(tasks)
        for chunk, results in zip(chunks, done, strict=True):
            for i, record in zip(chunk, results, strict=True):
                records[i] = record
        return self._collect(tasks, records, keep_outputs)

    def _collect(
        self, tasks: list[tuple[str, int, int]], records: list[Any], keep: bool
    ) -> ExperimentResult:
        columns: dict[str, Any] = {
            "config": np.array([c for _, c, _ in tasks], np.int64),
            "log": [name for name, _, _ in tasks],
            "repetition": np.array([r for _, _, r in tasks], np.int64),
        }
        secrets = secrets_of(self._flow)
        for key in self._params:
            hide = key in secrets
            visible = [shown(key, config.get(key), secret=hide) for config in self._configs]
            columns[key] = [visible[c] for _, c, _ in tasks]
        names: list[str] = []
        for name in self._metrics:
            parts = dict.fromkeys(k for record in records for k in record[4].get(name, ()))
            names += parts or [name]
        for name in names:
            cells = [record[0].get(name, math.nan) for record in records]
            if all(v is None or isinstance(v, int | float) for v in cells):
                cells = [math.nan if v is None else v for v in cells]
            columns[name] = cells
        columns["runtime"] = np.array([record[1] for record in records], np.float64)
        columns["error"] = [record[2] for record in records]
        outputs = tuple(record[3] for record in records) if keep else None
        units = {
            name: function.unit
            for name, (function, _) in self._metrics.items()
            if isinstance(function, Metric) and function.unit
        }
        units |= {"runtime": SECONDS}
        shown_units = {k: u for k, u in units.items() if k in columns and u in (SECONDS, SHARE)}
        return ExperimentResult(
            Table(columns, units=shown_units),
            self._params,
            tuple(names),
            self._seed,
            outputs,
            units,
        )

    def _run(self, task: tuple[str, int, int], store: Cache | None, keep: bool) -> tuple[Any, ...]:
        name, index, repetition = task
        log = self._logs[name]
        flow = self.pipeline(index)
        source = log.fingerprint()
        subject: Any = log
        if self._bootstrap:
            drawn = _derive(self._seed, source, repetition, "bootstrap")
            source = digest(source, f"bootstrap:{drawn}")
            subject = log.sample(log.n_cases, seed=drawn, replace=True)
        steps, keys = _seeded(flow, source, self._seed, repetition)
        errors: list[str] = []
        seconds, start = 0.0, 0
        if store is not None:
            for i in range(len(steps), 0, -1):  # the longest prefix that is known
                key = keys[i - 1]
                entry: tuple[bool, Any] = store.get(key) if key is not None else (False, None)
                found, value = entry
                if found:
                    subject, seconds = value
                    start = i
                    break
        for step, key in zip(steps[start:], keys[start:], strict=True):
            begin = time.perf_counter()
            try:
                subject = step(subject)
            except Exception as exc:
                message = self._message(f"step {step.name!r}", exc, flow)
                return {}, seconds + time.perf_counter() - begin, message, None, {}
            seconds += time.perf_counter() - begin
            if store is not None and key is not None:
                store.put(key, (subject, seconds))
        values: dict[str, Any] = {}
        parts: dict[str, list[str]] = {}  # the columns of metrics with several numbers
        for label, (function, style) in self._metrics.items():
            try:
                value = _measure(function, style, subject, log)
                if isinstance(value, dict):
                    value = {f"{label}.{key}": v for key, v in value.items()}
                    clash = sorted(value.keys() & {*self._metrics, *self._params})
                    if clash:
                        raise PieceError(f"columns {clash} exist already; rename the metric")
                    parts[label] = list(value)
                    values |= value
                else:
                    values[label] = value
            except Exception as exc:
                errors.append(self._message(f"metric {label!r}", exc, flow))
        return values, seconds, "; ".join(errors), subject if keep else None, parts

    @staticmethod
    def _message(where: str, exc: Exception, flow: Pipeline[Any, Any]) -> str:
        text = " ".join(str(exc).split())
        secrets = secrets_of(flow)
        for key, value in flow.get_params().items():
            if key in secrets and value is not None and str(value):
                text = text.replace(str(value), str(shown(key, value, secret=True)))
        return f"{where}: {type(exc).__name__}: {text}"


def _run_chunk(shared: tuple[Experiment, Cache | None, bool], tasks: list[Any]) -> list[Any]:
    experiment, store, keep = shared
    return [experiment._run(task, store, keep) for task in tasks]


def _derive(root: int, *path: object) -> int:
    return int(rng_for(root, *path).integers(2**62))


def _open_seeds(flow: Pipeline[Any, Any]) -> list[str]:
    """Steps with a ``seed`` option that is still ``None``."""
    params = flow.get_params(defaults=True)
    return [s.name for s in flow.steps if params.get(f"{s.name}.seed", 0) is None]


def _seeded(
    flow: Pipeline[Any, Any], source: str, root: int, repetition: int
) -> tuple[list[Piece[Any, Any]], list[str | None]]:
    """The steps with their derived seeds, and the cache key after each step."""
    unseeded = set(_open_seeds(flow))
    path = [source]
    key: str | None = source
    steps: list[Piece[Any, Any]] = []
    keys: list[str | None] = []
    for step in flow.steps:
        content = token(step)
        path.append(content or step.name)
        if step.name in unseeded:
            step = step.with_params({"seed": _derive(root, repetition, *path)})
            content = token(step)
        key = digest(key, content) if key is not None and content is not None else None
        steps.append(step)
        keys.append(key)
    return steps, keys


def _expand(
    flow: Pipeline[Any, Any], params: Grid | Sequence[Grid] | None
) -> tuple[list[Config], tuple[str, ...]]:
    grids: list[Grid]
    if params is None:
        grids = [{}]
    else:
        grids = [params] if isinstance(params, Mapping) else list(params)
    configs: list[Config] = []
    names: dict[str, None] = {}
    for grid in grids:
        full: dict[str, list[Any]] = {}
        for key, values in grid.items():
            if isinstance(values, str | bytes) or not isinstance(values, Iterable):
                raise PieceError(f"parameter {key!r} needs a list of values, got {values!r}")
            name = _qualified(flow, key)
            if name in full:
                raise PieceError(f"parameter {name!r} is given twice")
            full[name] = list(values)
            if not full[name]:
                raise PieceError(f"parameter {key!r} has no values to try")
        combos = [dict(zip(full, v, strict=True)) for v in itertools.product(*full.values())]
        flow.with_params(combos[0])  # raises for an option that does not exist
        configs += combos
        names |= dict.fromkeys(full)
    if not configs:
        raise PieceError("params is an empty list of grids")
    return configs, tuple(names)


def _qualified(flow: Pipeline[Any, Any], key: str) -> str:
    if key.partition(".")[0] in flow.names and "." in key:
        return key
    known = flow.get_params(defaults=True)
    owners = [s.name for s in flow.steps if f"{s.name}.{key}" in known]
    if len(owners) != 1:
        flow.with_params({key: None})  # raises the pipeline's own explanation
    return f"{owners[0]}.{key}"


def _named_metrics(metrics: Any) -> dict[str, tuple[Any, str]]:
    if metrics is None:
        return {}
    if isinstance(metrics, Mapping):
        named = list(metrics.items())
    else:
        items = [metrics] if callable(metrics) else list(metrics)
        named = []
        for item in items:
            if not callable(item):
                raise PieceError(f"a metric must be a function, got {item!r}")
            named.append((item.name if isinstance(item, Metric) else as_piece(item).name, item))
    names = [name for name, _ in named]
    if len(set(names)) != len(names):
        raise PieceError(f"metric names must differ, got {names}; use a {{name: function}} mapping")
    return {name: (function, _call_style(function, name)) for name, function in named}
