"""Plots: process diagrams drawn by intarsia itself, and statistical charts.

Diagrams need no Graphviz and no matplotlib: they are laid out by ``intarsia.layout``, drawn
by ``intarsia.viz`` and returned as an :class:`intarsia.viz.Diagram` (SVG in a notebook,
``save("map.png")`` elsewhere)::

    import intarsia as ia

    log = ia.datasets.request_handling()
    ia.plot.process_map(log)  # frequencies
    ia.plot.process_map(log, metric="mean_duration", direction="LR")

=========================  ==========================================================
:func:`process_map`        directly-follows graph of a log, a DFG or a heuristics net
:func:`difference_map`     what changed between two logs or DFGs
:func:`petri_net`          Petri net with markings and overlays
:func:`process_tree`       process tree
:func:`bpmn`               BPMN diagram, of a BPMN model or of a tree, DFG or net
:func:`network`            weighted network, such as handover of work
:func:`animate`            a log replayed on its process map, as animated SVG or HTML
:func:`ocdfg`              object-centric directly-follows graph (``intarsia.ocel.plot_ocdfg``)
:func:`save`               write any picture to a file: a diagram, an animation or a chart
=========================  ==========================================================

Every diagram also has an interactive form: ``diagram.to_html()`` or, in a notebook,
``diagram.interactive()``.

The statistical charts (``dotted_chart``, ``variants_chart``, ...) live in
``intarsia.plot.charts`` and are reachable from here as well: ``ia.plot.dotted_chart(log)``.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from intarsia.ocel import plot_ocdfg as _plot_ocdfg
    from intarsia.plot._animate import Animation as Animation
    from intarsia.plot._animate import animate as animate
    from intarsia.plot._bpmn import bpmn as bpmn
    from intarsia.plot._difference import difference_map as difference_map
    from intarsia.plot._map import process_map as process_map
    from intarsia.plot._network import network as network
    from intarsia.plot._petri import petri_net as petri_net
    from intarsia.plot._save import save as save
    from intarsia.plot._tree import process_tree as process_tree
    from intarsia.plot.charts import activity_chart as activity_chart
    from intarsia.plot.charts import activity_colors as activity_colors
    from intarsia.plot.charts import bottleneck_chart as bottleneck_chart
    from intarsia.plot.charts import compare_distributions as compare_distributions
    from intarsia.plot.charts import dotted_chart as dotted_chart
    from intarsia.plot.charts import duration_chart as duration_chart
    from intarsia.plot.charts import forest_chart as forest_chart
    from intarsia.plot.charts import funnel_chart as funnel_chart
    from intarsia.plot.charts import matrix_chart as matrix_chart
    from intarsia.plot.charts import metric_chart as metric_chart
    from intarsia.plot.charts import performance_spectrum as performance_spectrum
    from intarsia.plot.charts import reset_colors as reset_colors
    from intarsia.plot.charts import summary_figure as summary_figure
    from intarsia.plot.charts import timeline_chart as timeline_chart
    from intarsia.plot.charts import timeseries_chart as timeseries_chart
    from intarsia.plot.charts import variants_chart as variants_chart
    from intarsia.plot.charts import weekday_hour_heatmap as weekday_hour_heatmap

    ocdfg = _plot_ocdfg

_DIAGRAMS = {
    "Animation": "intarsia.plot._animate",
    "animate": "intarsia.plot._animate",
    "bpmn": "intarsia.plot._bpmn",
    "difference_map": "intarsia.plot._difference",
    "network": "intarsia.plot._network",
    "petri_net": "intarsia.plot._petri",
    "process_map": "intarsia.plot._map",
    "process_tree": "intarsia.plot._tree",
    "save": "intarsia.plot._save",
}
# Pictures that live with their subject and are offered here under a second name.
_ALIASES = {"ocdfg": ("intarsia.ocel", "plot_ocdfg")}
_CHARTS = "intarsia.plot.charts"


def _charts() -> Any:
    """The charts package, or ``None`` while it is not part of this build."""
    try:
        return importlib.import_module(_CHARTS)
    except ModuleNotFoundError as exc:
        if exc.name != _CHARTS:
            raise  # the package exists but one of its own imports failed
        return None


# Every public name, charts included, written out: a type checker and an editor read
# this list without running the module (a test keeps it equal to what is resolvable).
__all__ = [
    "Animation",
    "activity_chart",
    "activity_colors",
    "animate",
    "bottleneck_chart",
    "bpmn",
    "compare_distributions",
    "difference_map",
    "dotted_chart",
    "duration_chart",
    "forest_chart",
    "funnel_chart",
    "matrix_chart",
    "metric_chart",
    "network",
    "ocdfg",
    "performance_spectrum",
    "petri_net",
    "process_map",
    "process_tree",
    "reset_colors",
    "save",
    "summary_figure",
    "timeline_chart",
    "timeseries_chart",
    "variants_chart",
    "weekday_hour_heatmap",
]


def __getattr__(name: str) -> Any:
    if name in _DIAGRAMS:
        value = getattr(importlib.import_module(_DIAGRAMS[name]), name)
        globals()[name] = value
        return value
    if name in _ALIASES:
        module, attribute = _ALIASES[name]
        value = getattr(importlib.import_module(module), attribute)
        globals()[name] = value
        return value
    if not name.startswith("_"):
        charts = _charts()
        if name == "charts" and charts is not None:
            return charts
        if charts is not None and name in getattr(charts, "__all__", ()):
            value = getattr(charts, name)
            globals()[name] = value
            return value
    raise AttributeError(f"module 'intarsia.plot' has no attribute {name!r}")


def __dir__() -> list[str]:
    return [*__all__, "charts"]  # the public names and the public submodule
