# Gallery

Every diagram and chart type, each with the code that drew it. Switch the site to its dark theme (the
button at the top) to see the dark versions.

All pictures use logs that ship with intarsia, so every example runs as it is:

```python
import intarsia as ia

orders = ia.datasets.order_to_cash()
tickets = ia.datasets.support_tickets()
visits = ia.datasets.web_shop()
experiment = ia.datasets.ab_test_example()
```

## Process diagrams

Diagrams need NumPy only. They are SVG, and `.interactive()` adds tooltips, zoom and highlighting
([more](guide/interactive.md)).

### Process map

```python
ia.plot.process_map(tickets)
```

![Process map](assets/gallery/process_map.svg)

### Process map, colored by time

```python
ia.plot.process_map(orders, metric="median_duration")
```

![Process map colored by the median duration](assets/gallery/process_map_duration.svg)

### Process map with one path highlighted

```python
ia.plot.process_map(
    tickets,
    highlight=["open ticket", "assign agent", "investigate", "resolve ticket", "close ticket"],
    legend=False,
)
```

![Process map with a highlighted path](assets/gallery/process_map_highlight.svg)

### Difference map

```python
ia.plot.difference_map(experiment, by="arm")
```

![Difference map](assets/gallery/difference_map.svg)

### Animated process map

```python
ia.plot.animate(ia.datasets.request_handling(), mode="aligned", color_by="channel", duration=12)
```

![Animated process map](assets/gallery/animation.svg)

### Process tree

```python
tree = ia.discover.inductive(orders)
ia.plot.process_tree(tree)
```

![Process tree](assets/gallery/process_tree.svg)

### Petri net

```python
ia.plot.petri_net(ia.discover.alpha(ia.datasets.simple("L1")))
```

![Petri net](assets/gallery/petri_net.svg)

### BPMN

```python
ia.plot.bpmn(ia.convert.to_bpmn(tree))
```

![BPMN diagram](assets/gallery/bpmn.svg)

### Network

```python
requests = ia.datasets.request_handling()
ia.plot.network(ia.org.handover_of_work(requests), weight_title="Handovers")
```

![Handover of work between people](assets/gallery/network.svg)

### Object-centric process map

```python
ia.plot.ocdfg(ia.ocel.datasets.order_management(), min_share=0.05)
```

![Object-centric process map](assets/gallery/ocdfg.svg)

## Overview charts

Charts need matplotlib (`pip install "intarsia[plot]"`) and return its axes.

### Summary

```python
ia.plot.summary_figure(orders)
```

![Summary of a log](assets/gallery/summary.png)

### Dotted chart

```python
ia.plot.dotted_chart(orders, x="elapsed", y="duration")
```

![Dotted chart](assets/gallery/dotted.png)

### Variants

```python
ia.plot.variants_chart(tickets, k=6)
```

![Variants](assets/gallery/variants.png)

### Activities

```python
ia.plot.activity_chart(orders)
```

![Activities](assets/gallery/activity.png)

### Timelines of single cases

```python
loans = ia.datasets.loan_application()
ia.plot.timeline_chart(loans, cases=[0, 1, 2, 3, 4], x="elapsed")
```

![Timelines](assets/gallery/timeline.png)

## Time charts

### Case duration

```python
ia.plot.duration_chart(orders)
```

![Histogram of the case duration](assets/gallery/duration.png)

### Case duration by group

```python
ia.plot.duration_chart(tickets, by="priority", kind="violin", log_scale=True)
```

![Case duration by priority](assets/gallery/duration_by.png)

### Bottlenecks

```python
ia.plot.bottleneck_chart(orders, k=6)
```

![Bottlenecks](assets/gallery/bottleneck.png)

### Performance spectrum

```python
ia.plot.performance_spectrum(orders, steps=["pack items", "ship order", "receive payment"])
```

![Performance spectrum](assets/gallery/spectrum.png)

### Load over time

```python
ia.plot.timeseries_chart(orders, metric="active", every="1d")
```

![Cases in progress](assets/gallery/timeseries.png)

### Weekday and hour

```python
ia.plot.weekday_hour_heatmap(orders)
```

![Weekday and hour](assets/gallery/weekday_hour.png)

## Behavior charts

### Funnel

```python
steps = ["visit", "add to cart", "start checkout", "purchase"]
ia.plot.funnel_chart(visits, steps=steps)
```

![Funnel](assets/gallery/funnel.png)

### Funnel by group

```python
ia.plot.funnel_chart(experiment, steps=steps, by="arm")
```

![Funnel by arm](assets/gallery/funnel_by.png)

### Matrix

```python
ia.plot.matrix_chart(tickets)
```

![Transition matrix](assets/gallery/matrix.png)

### Footprint

```python
ia.plot.matrix_chart(ia.discover.footprints(orders))
```

![Footprint matrix](assets/gallery/footprint.png)

## Experiment charts

### Effects of an experiment

```python
from intarsia.experiment import reach, time_between

result = ia.experiment.ab_test(
    experiment,
    control="control",
    metrics=[
        reach("add to cart"),
        reach("start checkout"),
        reach("purchase"),
        time_between("start checkout", "purchase"),
    ],
    seed=1,
)
ia.plot.forest_chart(result)
```

![Forest chart](assets/gallery/forest.png)

### Two distributions

```python
control, treatment = (
    ia.stats.time_between(part, source="start checkout", target="purchase")
    for part in experiment.split_by("arm").values()
)
ia.plot.compare_distributions(
    control, treatment, labels=("control", "treatment"), kind="histogram", unit="duration"
)
```

![Two distributions](assets/gallery/compare.png)

### A metric over a parameter

```python
from intarsia.experiment import Experiment


def coverage(graph, log):
    return graph.n_cases / log.n_cases


sweep = Experiment(
    ia.filters.top_variants() | ia.discover.dfg(),
    logs={"orders": orders, "tickets": tickets},
    params={"top_variants.k": [1, 2, 4, 8, 16, 32]},
    metrics=[coverage],
).run()
ia.plot.metric_chart(sweep)
```

![Coverage by number of variants](assets/gallery/metric.png)
