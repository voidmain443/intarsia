"""Where in the process do two logs differ? A directly-follows graph of differences."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    COUNT,
    PVALUE,
    SECONDS,
    SHARE,
    EventLog,
    PieceError,
    SchemaError,
    Seed,
    Table,
    check_choice,
    check_range,
    piece,
    unit_from,
)
from intarsia.experiment import stats as st
from intarsia.experiment._ab import Options, is_skewed, rng_for, root_seed, shuffled_p, split_arms
from intarsia.experiment._metrics import begin_ns
from intarsia.experiment._special import norm_sf, t_sf2
from intarsia.models import DFG

__all__ = ["compare_process", "process_differences"]

Ints: TypeAlias = NDArray[np.int64]
Floats: TypeAlias = NDArray[np.float64]
Edge: TypeAlias = tuple[str, str]

_EDGE_TESTS = ("case_share", "probability", "mean_duration")
_NODE_TESTS = ("case_share", "per_case")
_UNITS = {
    "frequency": COUNT,
    "per_case": COUNT,
    "mean_duration": SECONDS,
    "median_duration": SECONDS,
}  # everything else is a share


def _sum(keys: Ints, values: Any, size: int) -> Floats:
    return np.bincount(keys, weights=np.asarray(values, dtype=np.float64), minlength=size)


@dataclass(frozen=True)
class _Side:
    """Per-edge and per-activity sums of one log over the joint vocabulary.

    ``x`` is how often a case takes an edge and ``y`` how often it visits its source (every
    visit is a departure: to the next activity, or to the end).
    """

    n_cases: int
    x: Floats
    xx: Floats
    xy: Floats
    edge_cases: Floats
    y: Floats
    yy: Floats
    node_cases: Floats
    time: Floats | None
    spread: Floats | None
    rows: tuple[Ints, Floats, Floats] | None
    """Edge, seconds and traversals per case and edge taken, sorted by edge."""

    def of_edge(self, edge: int) -> tuple[Floats, Floats]:
        """Seconds and traversals of the cases that take an edge."""
        assert self.rows is not None
        edges, seconds, x = self.rows
        part = slice(*np.searchsorted(edges, (edge, edge + 1)))
        return seconds[part], x[part]

    @classmethod
    def of(cls, log: EventLog, vocabulary: Sequence[str]) -> _Side:
        n = len(vocabulary)
        index = {a: i for i, a in enumerate(vocabulary)}
        recode = np.array([index[a] for a in log.activities], dtype=np.int64)
        codes, case = recode[log.activity_codes], log.case_index
        visits, y = np.unique(case * n + codes, return_counts=True)
        visited = visits % n
        inside = np.flatnonzero(case[1:] == case[:-1])
        pairs = codes[inside] * n + codes[inside + 1]
        taken, group, x = np.unique(
            case[inside] * (n * n) + pairs, return_inverse=True, return_counts=True
        )
        edge = taken % (n * n)
        source = np.searchsorted(visits, taken // (n * n) * n + edge // n)
        size = n * n
        time = spread = rows = None
        if log.has_timestamps:
            # As DFG.from_log measures an arrow: from completion to the next beginning.
            gap = begin_ns(log)[inside + 1] - log.timestamps.view(np.int64)[inside]
            seconds = np.maximum(gap, 0) / 1e9
            of_case = _sum(np.asarray(group).ravel(), seconds, taken.shape[0])
            time = _sum(edge, of_case, size)
            mean = np.divide(time, _sum(edge, x, size), out=np.zeros(size), where=time != 0)
            spread = _sum(edge, (of_case - mean[edge] * x) ** 2, size)
            order = np.argsort(edge, kind="stable")
            rows = (edge[order], of_case[order], x[order].astype(np.float64))
        return cls(
            log.n_cases,
            _sum(edge, x, size),
            _sum(edge, x.astype(np.float64) ** 2, size),
            _sum(edge, x * y[source], size),
            np.bincount(edge, minlength=size).astype(np.float64),
            _sum(visited, y, n),
            _sum(visited, y.astype(np.float64) ** 2, n),
            np.bincount(visited, minlength=n).astype(np.float64),
            time,
            spread,
            rows,
        )


def _share_p(k_a: float, n_a: float, k_b: float, n_b: float) -> float:
    """Two proportions of cases: z-test, or Fisher's exact test for small counts."""
    if min(n_a, n_b) == 0:
        return math.nan
    share = (k_a + k_b) / (n_a + n_b)
    rare = min(n_a, n_b) * min(share, 1 - share) < 5
    test = st.fisher_exact if rare else st.two_proportions
    return test(int(k_a), int(n_a), int(k_b), int(n_b)).pvalue or 0.0


def _probability_p(a: _Side, b: _Side, edge: int, source: int, min_cases: int) -> float:
    """Score test for a transition probability, a ratio of per-case sums.

    The residual ``x - p y`` of a case has mean zero under the pooled probability ``p``;
    its variance between cases carries the dependence of repeated visits. With one visit
    per case this is exactly the two-proportion z-test.
    """
    visits = (a.node_cases[source], b.node_cases[source])
    if min(visits) < min_cases:
        return math.nan
    taken = a.edge_cases[edge] + b.edge_cases[edge]
    share = taken / sum(visits)
    if min(visits) * share < 5:
        return _share_p(a.edge_cases[edge], visits[0], b.edge_cases[edge], visits[1])
    y_a, y_b = a.y[source], b.y[source]
    p = (a.x[edge] + b.x[edge]) / (y_a + y_b)
    residual = sum(s.xx[edge] - 2 * p * s.xy[edge] + p * p * s.yy[source] for s in (a, b))
    variance = residual / sum(visits) * (visits[0] / y_a**2 + visits[1] / y_b**2)
    gap = b.x[edge] / y_b - a.x[edge] / y_a
    if variance <= 1e-15 * p * p:
        return 1.0
    return min(1.0, 2 * norm_sf(abs(gap) / math.sqrt(variance)))


def _time_p(a: _Side, b: _Side, edge: int, min_cases: int, options: Options) -> float:
    """Test for the mean duration of an edge, with one residual per case.

    Welch's t on linearized residuals. Where skewness makes that doubtful, a permutation
    test on the residuals ``seconds - r * traversals`` around the common mean ``r``: both
    sides have mean zero if and only if their mean durations are equal.
    """
    if a.time is None or b.time is None or a.spread is None or b.spread is None:
        return math.nan
    m_a, m_b = a.edge_cases[edge], b.edge_cases[edge]
    if min(m_a, m_b) < max(min_cases, 2):
        return math.nan
    common = (a.time[edge] + b.time[edge]) / (a.x[edge] + b.x[edge])
    left, right = (seconds - common * x for seconds, x in (a.of_edge(edge), b.of_edge(edge)))
    if is_skewed(left, right):
        if np.ptp(left) == 0 and np.ptp(right) == 0:
            return 1.0 if left[0] == right[0] else math.nan
        return shuffled_p(left, right, options, rng_for(options.seed, edge))
    gap = b.time[edge] / b.x[edge] - a.time[edge] / a.x[edge]
    var_a = a.spread[edge] / a.x[edge] ** 2 * m_a / (m_a - 1)
    var_b = b.spread[edge] / b.x[edge] ** 2 * m_b / (m_b - 1)
    total = var_a + var_b
    df = 1 / ((var_a / total) ** 2 / (m_a - 1) + (var_b / total) ** 2 / (m_b - 1))
    return t_sf2(gap / math.sqrt(total), df)


def _mean_p(a: _Side, b: _Side, node: int) -> float:
    """Welch's t for the number of occurrences per case, zeros included."""
    if min(a.n_cases, b.n_cases) < 2:
        return math.nan
    means = [s.y[node] / s.n_cases for s in (a, b)]
    var_a, var_b = (
        max(0.0, (s.yy[node] / s.n_cases - m * m) / (s.n_cases - 1))
        for s, m in zip((a, b), means, strict=True)
    )
    gap = float(means[1] - means[0])
    total = var_a + var_b
    if total <= 1e-15 * max(means) ** 2:
        return 1.0 if abs(gap) < 1e-12 else math.nan
    return st.welch_from_moments(gap, var_a, var_b, a.n_cases - 1, b.n_cases - 1, 0.95)[2]


def _layers(
    name: str, a: Mapping[Any, float], b: Mapping[Any, float]
) -> dict[str, dict[Any, float]]:
    return {
        f"{name}_a": dict(a),
        f"{name}_b": dict(b),
        f"{name}_delta": {k: b[k] - a[k] for k in a if k in b},
    }


def _judged(
    pvalues: dict[str, dict[Any, float]], alpha: float, correction: st.Correction
) -> dict[str, dict[Any, float]]:
    """P-value layers, adjusted over all tests of one kind of element, and a verdict."""
    keys = [(test, k) for test, layer in pvalues.items() for k in layer]
    raw = [pvalues[test][k] for test, k in keys]
    adjusted = st.adjust(raw, method=correction, alpha=alpha).adjusted.tolist()
    out: dict[str, dict[Any, float]] = {}
    verdict: dict[Any, float] = {}
    for (test, k), p, q in zip(keys, raw, adjusted, strict=True):
        verdict[k] = max(verdict.get(k, 0.0), float(q < alpha))
        if not math.isnan(p):
            out.setdefault(f"{test}_pvalue", {})[k] = p
            out.setdefault(f"{test}_p_adjusted", {})[k] = q
    return out | {"significant": verdict}


@piece
def compare_process(
    logs: EventLog | Sequence[EventLog] | Mapping[str, EventLog],
    /,
    *,
    by: str = "arm",
    control: Any = None,
    alpha: float = 0.05,
    correction: st.Correction = "bh",
    tests: str | Iterable[str] | None = None,
    min_cases: int = 5,
    n_resamples: int = 4000,
    seed: Seed = 0,
) -> DFG:
    """Show where in the process two logs differ, as a directly-follows graph.

    The graph covers the activities and edges of both logs; its frequencies are their
    sums. Metric layers hold the values of each side, their difference and its
    significance, so a plot can color the map by any of them.

    Parameters
    ----------
    logs
        Two logs ``(a, b)``, a ``{name: log}`` mapping of two, or one log with two arms.
    by, control
        See :func:`ab_test`. The control is side ``a``.
    alpha
        Level for the ``significant`` layer.
    correction
        ``"bh"`` (default: controls the share of false findings on the map), ``"holm"``,
        ``"bonferroni"`` or ``"none"``. Edges and activities are corrected separately,
        each over all their tests.
    tests
        Which layers to test: any of ``"case_share"``, ``"probability"``,
        ``"mean_duration"`` (edges) and ``"per_case"`` (activities). All by default. The
        layers of values are always there; only the p-values, the ``significant`` layer and
        the correction depend on this. Durations with a long tail need shuffles, which take
        most of the time on large logs: ``tests="case_share"`` is enough for a map of the
        shares, and ``tests=()`` for one without significance.
    min_cases
        Transition probabilities and durations are tested when at least this many cases
        per side visit the source or take the edge.
    n_resamples, seed
        Shuffles, and their seed, for edges whose durations are too skewed for a t-test.
        Fewer are made where the p-value is clearly large.

    Returns
    -------
    DFG
        Edge layers, each with the suffixes ``_a``, ``_b`` and ``_delta`` (``b - a``):

        * ``frequency``: times the edge was taken,
        * ``case_share``: share of cases that take the edge,
        * ``probability``: share of the visits to the source that continue to the target,
        * ``mean_duration``, ``median_duration``: seconds (logs with timestamps).

        Activity layers with the same suffixes: ``frequency``, ``case_share``,
        ``per_case`` (occurrences per case; above ``case_share`` means rework),
        ``start_share`` and ``end_share``.

        ``case_share``, ``probability``, ``mean_duration`` and ``per_case`` also have
        ``_pvalue`` and ``_p_adjusted`` layers. ``significant`` is 1.0 where any adjusted
        p-value is below ``alpha``.

        ``dfg.meta`` names what was compared: ``"arms"`` is ``[control, treatment]`` (sides
        ``a`` and ``b``), ``"by"`` the attribute that split the log (``None`` for two
        logs), and ``"units"`` maps every layer of values to ``"share"``, ``"seconds"`` or
        ``"count"``.

        A value that does not exist (the probability of leaving
        an activity one side never visits) is absent from its layer.

    See Also
    --------
    process_differences : the same numbers as a table, largest effect first.

    Notes
    -----
    Every test uses one value (or residual) per case, so loops do not feign evidence.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import compare_process
    >>> a = ia.EventLog.from_text("abd*80, acd*20")
    >>> b = ia.EventLog.from_text("abd*50, acd*50")
    >>> diff = compare_process([a, b])
    >>> diff
    DFG(4 activities · 4 edges · 200 cases)
    >>> round(diff.edge_metrics["probability_delta"]["a", "c"], 2)
    0.3
    >>> diff.edge_metrics["significant"]["a", "c"]
    1.0
    >>> list(diff.meta["arms"]), diff.meta["units"]["probability_delta"]
    (['A', 'B'], 'share')
    """
    names, sides = split_arms(logs, by, control)
    if len(names) != 2:
        raise SchemaError(f"compare_process() needs exactly two sides, got {list(names)}")
    check_range(alpha, "alpha", low=0, high=1, low_open=True, high_open=True)
    check_range(min_cases, "min_cases", low=1)
    check_range(n_resamples, "n_resamples", low=100, integer=True)
    wanted = (
        (*_EDGE_TESTS, *_NODE_TESTS)
        if tests is None
        else ((tests,) if isinstance(tests, str) else tuple(tests))
    )
    for name in wanted:
        check_choice(name, dict.fromkeys((*_EDGE_TESTS, *_NODE_TESTS)), "tests")
    options = Options("permutation", 1 - alpha, n_resamples, root_seed(seed))
    graphs = [DFG.from_log(log) for log in sides]
    vocabulary = sorted({*graphs[0].activities, *graphs[1].activities})
    n = len(vocabulary)
    index = {a: i for i, a in enumerate(vocabulary)}
    a, b = (_Side.of(log, vocabulary) for log in sides)
    edges = sorted({*graphs[0].edges, *graphs[1].edges})
    code = {e: index[e[0]] * n + index[e[1]] for e in edges}

    def of_edges(value: Callable[[_Side, int, int], float]) -> list[dict[Any, float]]:
        """One layer per side; ``value(side, edge code, source code)`` may be ``nan``."""
        layers = [{e: float(value(s, c, c // n)) for e, c in code.items()} for s in (a, b)]
        return [{e: v for e, v in layer.items() if not math.isnan(v)} for layer in layers]

    def of_nodes(value: Callable[[_Side, DFG, str], float]) -> list[dict[Any, float]]:
        sides = zip((a, b), graphs, strict=True)
        return [{v: float(value(s, g, v)) for v in vocabulary} for s, g in sides]

    edge_layers = {
        **_layers("frequency", *of_edges(lambda s, c, _: s.x[c])),
        **_layers("case_share", *of_edges(lambda s, c, _: s.edge_cases[c] / s.n_cases)),
        **_layers(
            "probability", *of_edges(lambda s, c, v: s.x[c] / s.y[v] if s.y[v] else math.nan)
        ),
    }
    timed = all(log.has_timestamps for log in sides)
    if timed:
        for name in ("mean_duration", "median_duration"):
            edge_layers |= _layers(name, *(g.edge_metrics.get(name, {}) for g in graphs))
    node_layers = {
        **_layers("frequency", *of_nodes(lambda s, _, v: s.y[index[v]])),
        **_layers("case_share", *of_nodes(lambda s, _, v: s.node_cases[index[v]] / s.n_cases)),
        **_layers("per_case", *of_nodes(lambda s, _, v: s.y[index[v]] / s.n_cases)),
        **_layers(
            "start_share", *of_nodes(lambda s, g, v: g.start_activities.get(v, 0) / s.n_cases)
        ),
        **_layers("end_share", *of_nodes(lambda s, g, v: g.end_activities.get(v, 0) / s.n_cases)),
    }

    units = {
        name: _UNITS.get(name.rpartition("_")[0], SHARE) for name in (*edge_layers, *node_layers)
    }

    edge_tests: dict[str, dict[Any, float]] = {}
    node_tests: dict[str, dict[Any, float]] = {}
    if "case_share" in wanted:
        edge_tests["case_share"] = {
            e: _share_p(a.edge_cases[c], a.n_cases, b.edge_cases[c], b.n_cases)
            for e, c in code.items()
        }
        node_tests["case_share"] = {
            v: _share_p(a.node_cases[i], a.n_cases, b.node_cases[i], b.n_cases)
            for v, i in index.items()
        }
    if "probability" in wanted:
        edge_tests["probability"] = {
            e: _probability_p(a, b, c, index[e[0]], min_cases) for e, c in code.items()
        }
    if "mean_duration" in wanted and timed:
        edge_tests["mean_duration"] = {
            e: _time_p(a, b, c, min_cases, options) for e, c in code.items()
        }
    if "per_case" in wanted:
        node_tests["per_case"] = {v: _mean_p(a, b, i) for v, i in index.items()}
    if edge_tests:
        edge_layers |= _judged(edge_tests, alpha, correction)
    if node_tests:
        node_layers |= _judged(node_tests, alpha, correction)

    def total(field: str) -> dict[Any, int]:
        first, second = (getattr(g, field) for g in graphs)
        return {k: first.get(k, 0) + second.get(k, 0) for k in {**first, **second}}

    return DFG(
        total("edges"),
        activities=vocabulary,
        start_activities=total("start_activities"),
        end_activities=total("end_activities"),
        activity_counts=total("activity_counts"),
        n_cases=a.n_cases + b.n_cases,
        edge_metrics=edge_layers,
        node_metrics=node_layers,
        meta={
            "arms": list(names),
            "by": by if isinstance(logs, EventLog) else None,
            "units": units,
        },
    )


@piece
def process_differences(
    dfg: DFG,
    /,
    *,
    of: Literal["edges", "activities"] = "edges",
    metric: str = "case_share",
    alpha: float = 0.05,
) -> Table:
    """List the differences found by :func:`compare_process`, largest first.

    Parameters
    ----------
    of
        ``"edges"`` or ``"activities"``.
    metric
        A tested layer: ``"case_share"``, ``"probability"`` or ``"mean_duration"`` for
        edges, ``"case_share"`` or ``"per_case"`` for activities.
    alpha
        Level for the ``significant`` column.

    Returns
    -------
    Table
        ``source`` and ``target`` (or ``activity``), ``metric`` and its ``unit``
        (``"seconds"``, ``"share"`` or ``"count"``, the same in every row), ``a``, ``b``,
        ``delta``, ``pvalue``, ``p_adjusted`` and ``significant`` (of this metric alone),
        sorted by the size of ``delta``. ``table.meta["arms"]`` holds the names of the sides
        ``a`` (control) and ``b``. A value that does not exist on one side is ``nan`` and sorts
        last. The values stay numbers and are displayed in ``unit``, which you have to
        keep for that when you select columns.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import compare_process, process_differences
    >>> logs = [ia.EventLog.from_text(t) for t in ("abd*80, acd*20", "abd*50, acd*50")]
    >>> found = process_differences(compare_process(logs), metric="probability")
    >>> found.select("source", "target", "unit", "a", "b", "delta", "significant").head(2)
    source  target  unit       a      b     delta  significant
    a       b       share  80.0%  50.0%  -30.0 pp  True
    a       c       share  20.0%  50.0%  +30.0 pp  True
    [2 rows × 7 columns]
    """
    check_choice(of, ("edges", "activities"), "of")
    layers: Mapping[str, Mapping[Any, float]] = (
        dfg.edge_metrics if of == "edges" else dfg.node_metrics
    )
    known = _EDGE_TESTS if of == "edges" else _NODE_TESTS
    check_choice(metric, known, "metric", where=f"process_differences(of={of!r})")
    if f"{metric}_delta" not in layers:
        raise PieceError(
            f"this graph has no {metric!r} differences; make it with compare_process()"
            + (" from logs with timestamps" if metric == "mean_duration" else "")
        )
    keys: list[Any] = list(dfg.edges if of == "edges" else dfg.activities)

    def column(suffix: str) -> Floats:
        layer = layers.get(f"{metric}_{suffix}", {})
        return np.array([layer.get(k, math.nan) for k in keys], dtype=np.float64)

    unit = _UNITS.get(metric, SHARE)
    delta = column("delta")
    adjusted = column("p_adjusted")
    order = np.argsort(np.where(np.isnan(delta), np.inf, -np.abs(delta)), kind="stable")
    data: dict[str, Any] = (
        {"source": [e[0] for e in keys], "target": [e[1] for e in keys]}
        if of == "edges"
        else {"activity": keys}
    )
    data |= {
        "metric": [metric] * len(keys),
        "unit": [unit] * len(keys),
        "a": column("a"),
        "b": column("b"),
        "delta": delta,
        "pvalue": column("pvalue"),
        "p_adjusted": adjusted,
        "significant": adjusted < alpha,
    }
    arms = dfg.meta.get("arms")
    return Table(
        data,
        units={
            "a": unit_from("unit"),
            "b": unit_from("unit"),
            "delta": unit_from("unit", difference=True),
            "pvalue": PVALUE,
            "p_adjusted": PVALUE,
        },
        meta={} if arms is None else {"arms": list(arms)},
    ).take(order)
