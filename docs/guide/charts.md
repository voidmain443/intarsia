# Charts

`intarsia.plot` has the statistical charts of process mining: one call on a log, a finished picture.
They are drawn with matplotlib: `pip install "intarsia[plot]"`.

```python
import intarsia as ia

log = ia.datasets.order_to_cash()
ax = ia.plot.variants_chart(log)
ax
```

![Variant explorer](../assets/charts/variants.png)

| Question | Chart |
|---|---|
| What does the whole log look like? | `summary_figure`, `dotted_chart` |
| Which paths do cases take? | `variants_chart` |
| How long do cases take? | `duration_chart` |
| What happens how often? | `activity_chart`, `matrix_chart` |
| Where is time lost? | `bottleneck_chart`, `performance_spectrum` |
| How does the load develop? | `timeseries_chart`, `weekday_hour_heatmap` |
| Who gets how far? | `funnel_chart` |
| What happened in these cases? | `timeline_chart` |
| Did the change help? | `forest_chart`, `compare_distributions` |
| Which setting or model is best? | `metric_chart`, `matrix_chart` |

The pictures on this page are drawn by the code above them, from logs that ship with intarsia.

## What all charts have in common

- **Input**: an `EventLog`, or the table the matching function of `intarsia.stats` returns. Charts
  are pieces, so `log | ia.filters.top_variants(k=5) | ia.plot.dotted_chart()` works.
- **Output**: the matplotlib `Axes` (`summary_figure` returns the `Figure`). A notebook shows it;
  [`ia.plot.save`](#saving) writes it to a file. Your matplotlib settings stay as they are.
- **`ax=`** draws into your own axes. The chart stays inside the place these axes have in your
  figure, titles, legend and labels included; see [below](#several-charts-in-one-figure).
- **`title=`, `subtitle=`** replace the automatic texts, which state what the data says. `""`
  removes them.
- **`metric=`** chooses what is measured, **`color_by=`** the activity or the column that gives the
  colors. `color=` and `colors=` take colors.
- **Units** come from the table: seconds are written as durations and shares as percentages. For a
  table of your own, set them with `ia.Table(..., units={"wait": "seconds"})`.
- **`figsize=`** in inches. Without it, charts made of rows grow with the number of rows.
- **`theme=`**: `"light"`, `"dark"`, `"paper"` or your own; see [Rendering](rendering.md).

### Saving

```python
ia.plot.save(ia.plot.variants_chart(log), path="variants.png")
```

The suffix chooses the format, for example `.png`, `.svg` or `.pdf`. `save` closes the figure
afterwards, so it is safe in a loop.

A chart that you draw without `ax=` opens a pyplot figure, as `plt.subplots()` does, and pyplot
keeps it until it is closed. When you draw many charts and do not save them with `ia.plot.save`,
close them yourself:

```python
import matplotlib.pyplot as plt

for region, part in log.split_by("region").items():
    ax = ia.plot.duration_chart(part, title=f"Orders from {region}")
    ax.figure.savefig(f"{region}.svg")
    plt.close(ax.figure)
```

### Several charts in one figure

```python
figure, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
figure.suptitle("Order to cash")
ia.plot.variants_chart(log, ax=axes[0, 0])
ia.plot.dotted_chart(log, ax=axes[0, 1])
ia.plot.bottleneck_chart(log, ax=axes[1, 0])
ia.plot.duration_chart(log, ax=axes[1, 1], title="How long orders take")
figure
```

![Four charts in one figure](../assets/charts/shared.png)

A chart changes nothing in the figure but its own axes. It moves their edges inward to make room
for its header and labels, also after `tight_layout()` or a new figure size. In a small place it
writes less: first the automatic subtitle goes, then the legend shrinks to one row ("+3 more"),
and long names are cut. `layout="constrained"` uses the space best. Set the figure size and grid
before drawing: line breaks and the choice of what to leave out are made then.

For the dark theme, create the figure inside `with ia.viz.mpl_style("dark"):` so that the figure is
dark as well. With `sharex` or `sharey`, matplotlib applies the limits of one chart to the others.

### Colors

An activity gets its color when a chart first shows it and keeps it for the rest of the session,
also in a filtered log. The palette is never recycled: when a log has more activities than the
palette has colors (8, or 5 in the paper theme), the most frequent ones get them and the others
are gray and appear as "other" in the legend.

```python
ia.plot.activity_colors(log)  # {"check credit": "#257de0", ...}
ia.plot.variants_chart(log, colors={"reject order": "crimson"})
ia.plot.reset_colors()  # start again, for example for an unrelated log
```

## Overview

```python
ia.plot.summary_figure(log, title="Order to cash")
```

![Summary](../assets/charts/summary.png)

A panel for which the log has no data stays empty and says why.

## Dotted chart

Every event is a dot, every case a row. Look for vertical bands (batches, outages), gaps
(weekends) and the slope of the left edge (arrival rate).

```python
ia.plot.dotted_chart(log)
```

![Dotted chart](../assets/charts/dotted.png)

Other arrangements answer other questions:

```python
ia.plot.dotted_chart(log, x="index", color_by="region")  # needs no timestamps
ia.plot.dotted_chart(log, y="resource")  # one lane per person
ia.plot.dotted_chart(log, x="elapsed", y="duration")  # all cases start at zero
```

![Dotted chart, elapsed time](../assets/charts/dotted_elapsed.png)

A million events take about a second. If the picture is too dense, `sample=2000` draws that many
random cases and says so in the subtitle.

## Variants

Rows are variants, chevrons are events. The solid part of the coverage bar is the variant itself,
the pale part everything above it. Names stand inside the chevrons. A name that is too long is cut
("compe…") or, in a narrow place, replaced by its initials ("PC"), and the legend spells it out.

```python
orders = ia.EventLog.from_variants(
    {
        ("주문 접수", "재고 확인", "결제 승인", "포장", "배송"): 320,
        ("주문 접수", "재고 확인", "입고 대기", "결제 승인", "포장", "배송"): 85,
        ("주문 접수", "재고 확인", "주문 취소"): 40,
    }
)
ia.plot.variants_chart(orders, k=5)
```

![Variants with Korean labels](../assets/charts/variants_ko.png)

## Durations

```python
ia.plot.duration_chart(log)
```

![Case duration](../assets/charts/duration.png)

```python
ia.plot.duration_chart(log, log_scale=True)
ia.plot.duration_chart(log, value="length")  # any number per case
ia.plot.duration_chart(log, by="region", kind="violin")  # also "box", "ecdf", "histogram"
```

![Case duration by region](../assets/charts/duration_violin.png)

Plain numbers work as well, in seconds or as time spans: `duration_chart(log.case_durations())`.

Boxes show the middle half of the cases, their whiskers reach from the 5th to the 95th percentile.

## Activities and bottlenecks

```python
ia.plot.activity_chart(log, metric="case_share")
ia.plot.bottleneck_chart(log, by="activity", metric="sojourn", rank="median")
ia.plot.bottleneck_chart(log)  # total waiting time per transition
```

![Bottlenecks](../assets/charts/bottleneck.png)

Without start timestamps, waiting includes the work itself; `ia.stats.waiting_times` explains
this.

## Load over time

```python
ia.plot.timeseries_chart(log, every="1h", smooth=24)
ia.plot.timeseries_chart(log, metric="active", every="1d")
ia.plot.timeseries_chart(log, metric=["arrivals", "throughput"])
```

![Arrivals and throughput per day](../assets/charts/timeseries.png)

```python
ia.plot.weekday_hour_heatmap(log)  # utc_offset="9h" shows the hours in Seoul
```

![Weekday and hour](../assets/charts/weekday_hour.png)

## Performance spectrum

One line per transition, from the time a case leaves the upper activity to the time it reaches
the lower one (Denisov, Fahland and van der Aalst, 2018). Parallel lines are first in, first out;
crossing lines are overtaking; lines that meet in a point are a batch. Below, orders leave in batches,
and then the customers pay in any order.

```python
ia.plot.performance_spectrum(log, steps=["pack items", "ship order", "receive payment"])
```

![Performance spectrum](../assets/charts/spectrum.png)

Only direct successions count. Remove activities in between first if you want to skip them.

## Funnels

```python
visits = ia.datasets.web_shop()
steps = ["visit", "add to cart", "start checkout", "purchase"]
ia.plot.funnel_chart(visits, steps=steps)
```

![Funnel](../assets/charts/funnel.png)

```python
ia.plot.funnel_chart(visits, steps=steps, by="device")
```

![Funnel by device](../assets/charts/funnel_by.png)

With `by`, columns show the share of the cases that enter the funnel, so groups of different size
compare fairly.

## Matrices

```python
ia.plot.matrix_chart(log)  # what follows what, in process order
```

![Transition matrix](../assets/charts/matrix.png)

```python
ia.plot.matrix_chart(log, metric="median_duration")
ia.plot.matrix_chart(ia.org.resource_activity_matrix(log))
ia.plot.matrix_chart([[1, 2], [3, 4]], rows=["a", "b"], columns=["x", "y"])
ia.plot.matrix_chart(ia.discover.footprints(log))
```

![Footprint](../assets/charts/footprint.png)

## Timelines

```python
loans = ia.datasets.loan_application()
ia.plot.timeline_chart(loans, cases=[0, 1, 2, 3], x="elapsed")
```

![Timelines of four loan applications](../assets/charts/timeline.png)

With start timestamps, as in this log, work is a bar and waiting a line; work that overlaps
is stacked. Without them, events are dots.

## A/B tests

Pass the result of a test as it is.

```python
from intarsia.experiment import reach

visits = ia.datasets.ab_test_example()
result = ia.experiment.ab_test(visits, metrics=[reach(step) for step in steps[1:]], seed=1)
ia.plot.forest_chart(result["reach(purchase)"])  # one metric
ia.plot.forest_chart(result)
```

![Result of an A/B test](../assets/charts/forest_ab.png)

- Blue means significant **after** the correction for multiple comparisons. The intervals are not
  corrected, so an interval beside zero can still be gray.
- Metrics with the same unit share an axis in that unit. Otherwise the rows are placed by the
  change relative to the control, and the texts give the absolute difference. Relative intervals
  are the absolute ones divided by the control value.
- When the arm sizes contradict the planned split, the title says so instead of the result.
- `compare_funnel`, `compare_logs` and `segment_test` return the same kind of result.

`compare_process` returns a graph. Its differences are a matrix or a ranking:

```python
graph = ia.experiment.compare_process(visits)
differences = ia.experiment.process_differences(graph)
ia.plot.matrix_chart(differences)
ia.plot.forest_chart(differences.head(10), sort=True)
```

![The steps that changed most](../assets/charts/differences.png)

## Experiments and predictions

`metric_chart` draws a metric over what was varied.

```python
flow = ia.filters.top_variants() | ia.as_piece(ia.DFG.from_log, name="dfg")
grid = ia.experiment.Experiment(
    flow,
    logs=log,
    params={"top_variants.k": [1, 2, 3, 4, 5, 6]},
    metrics={"coverage": lambda dfg, log: dfg.n_cases / log.n_cases},
    repeats=5,
    bootstrap=True,
).run()
ia.plot.metric_chart(grid, metric="runtime")
ia.plot.metric_chart(grid)
```

![Coverage by number of variants](../assets/charts/metric_grid.png)

The line is the mean of the repetitions, the band reaches from the lowest to the highest; it is
not a confidence interval. A second parameter becomes several lines. Choose with `x=` and `by=`;
the name of the option (`"k"`) is enough. With exactly two varied parameters,
`matrix_chart(grid)` draws the same numbers as a table.

```python
ia.plot.metric_chart(ia.predict.benchmark(loans), metric="log_loss")
ia.plot.metric_chart(ia.predict.benchmark(loans, by="prefix_length"))
```

![Accuracy by prefix length](../assets/charts/metric_prefix.png)

Long prefixes exist only for long cases, so the right end of such a chart rests on fewer cases;
the subtitle says how many. The axis of the metric does not start at zero.

Tables of your own work too: `metric_chart(table, metric="score", x="size", by="method")`.

## Comparing two groups

`compare_distributions` takes two samples of plain numbers, `forest_chart` a table with one effect
per row. Neither needs a log, so results from any source will do.

```python
duration = log.case_durations()
north = log.case_attr("region") == "north"
ia.plot.compare_distributions(
    duration[~north], duration[north], labels=("elsewhere", "north"), unit="duration"
)
```

![Two groups](../assets/charts/compare_hist.png)

```python
effects = ia.Table(
    {
        "label": ["conversion", "return rate"],
        "estimate": [0.031, -0.004],
        "low": [0.012, -0.015],
        "high": [0.050, 0.007],
    }
)
ia.plot.forest_chart(effects, unit="percent")
```

![Forest chart](../assets/charts/forest.png)

`forest_chart` draws the intervals you give it; it does not compute them. For ratios pass
`reference=1`.

## Dark and paper

```python
ia.plot.variants_chart(log, k=4, theme="dark")
```

![Dark theme](../assets/charts/dark_variants.png)

```python
ia.plot.dotted_chart(log, x="elapsed", y="duration", theme="paper")
```

![Paper theme](../assets/charts/paper_dotted_elapsed.png)

## Next

- [Process diagrams](visualization.md): maps, nets and trees.
- [Save figures for papers and slides](../howto/save-figures.md).
- [Gallery](../gallery.md): every picture at a glance.
