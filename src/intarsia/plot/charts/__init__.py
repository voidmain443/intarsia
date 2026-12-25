"""The statistical charts of process mining, drawn with matplotlib.

Every chart is one call on an event log, or on the table the matching function of
:mod:`intarsia.stats` returns (results of experiments and predictions can be passed as they are)::

    import intarsia as ia

    log = ia.datasets.request_handling()
    ax = ia.plot.variants_chart(log)
    ax.figure.savefig("variants.png", dpi=200)

Charts return the matplotlib ``Axes`` (`summary_figure` the ``Figure``), draw into ``ax=`` when
given, follow the themes of :mod:`intarsia.viz`, and use the same color for the same activity all
through a session. They need matplotlib: ``pip install "intarsia[plot]"``.
"""

from intarsia.plot.charts._bars import activity_chart, bottleneck_chart, funnel_chart
from intarsia.plot.charts._colors import activity_colors, reset_colors
from intarsia.plot.charts._distributions import compare_distributions, duration_chart
from intarsia.plot.charts._effects import forest_chart
from intarsia.plot.charts._events import dotted_chart, performance_spectrum, timeline_chart
from intarsia.plot.charts._matrix import matrix_chart
from intarsia.plot.charts._metrics import metric_chart
from intarsia.plot.charts._summary import summary_figure
from intarsia.plot.charts._time import timeseries_chart, weekday_hour_heatmap
from intarsia.plot.charts._variants import variants_chart

__all__ = [
    "activity_chart",
    "activity_colors",
    "bottleneck_chart",
    "compare_distributions",
    "dotted_chart",
    "duration_chart",
    "forest_chart",
    "funnel_chart",
    "matrix_chart",
    "metric_chart",
    "performance_spectrum",
    "reset_colors",
    "summary_figure",
    "timeline_chart",
    "timeseries_chart",
    "variants_chart",
    "weekday_hour_heatmap",
]
