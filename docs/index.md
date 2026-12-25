# intarsia

:::::{grid} 1 1 2 2
:gutter: 4
:class-container: ia-hero

::::{grid-item}
:columns: 12 12 7 7
:class: ia-hero-text

**Process mining for Python in small pieces: any event data in, beautiful pictures and experiments out.**

Process mining turns a table of events, such as orders, tickets or clicks, into a picture of how things
really run. *Intarsia* is the craft of fitting small pieces of wood together into a picture, and this
library works the same way: small functions that fit together and end in a diagram.

```sh
pip install "intarsia[plot]"
```

```python
import intarsia as ia

log = ia.datasets.request_handling()
ia.plot.animate(log, mode="aligned", color_by="channel", duration=12)
```

These two lines drew the picture: six requests walk through their process, colored by channel.

```{div} ia-actions
:::{button-ref} getting-started
:ref-type: doc
:color: primary

Get started
:::
:::{button-ref} gallery
:ref-type: doc
:color: primary
:outline:

See the gallery
:::
:::{button-link} https://github.com/voidmain443/intarsia
:color: primary
:outline:

Repository on GitHub
:::
:::{button-ref} ko/index
:ref-type: doc
:color: primary
:outline:

한국어
:::
```

Version 0.1, an alpha: names and options can still change. MIT license, Python 3.11 or later.
::::

::::{grid-item}
:columns: 12 12 5 5
:class: ia-hero-picture

![Six requests walk through a process map, colored by channel](assets/gallery/animation.svg)
::::
:::::

## What it draws

Every picture below was drawn by the code on the page it leads to.

::::{grid} 1 2 3 3
:gutter: 3
:class-container: ia-pictures

:::{grid-item-card} A process map from any table
:link: tutorials/raw-table-to-map
:link-type: doc
:img-top: assets/tutorials/map-time.svg
:img-alt: A process map colored by the median time between steps

Read a downloaded table, keep the main paths and see where the time goes.
:::

:::{grid-item-card} The difference between two groups
:link: tutorials/ab-test
:link-type: doc
:img-top: assets/tutorials/ab-difference.svg
:img-alt: A difference map of the two arms of an A/B test

Simulate an A/B test on virtual data, test it, and draw the steps where the arms differ.
:::

:::{grid-item-card} A model: tree, Petri net or BPMN
:link: tutorials/compare-algorithms
:link-type: doc
:img-top: assets/tutorials/discovery-net.svg
:img-alt: A discovered model as a Petri net

Discover a model with several algorithms and compare how well each one fits the log.
:::

:::{grid-item-card} Charts
:link: guide/charts
:link-type: doc
:img-top: assets/gallery/dotted.png
:img-alt: A dotted chart of a log

Variants, durations, bottlenecks, funnels and more, drawn with matplotlib in the look of the diagrams.
:::

:::{grid-item-card} More than one object per event
:link: tutorials/object-centric
:link-type: doc
:img-top: assets/tutorials/ocel-map.svg
:img-alt: An object-centric process map of orders, items and packages

Follow orders, items and packages through one object-centric graph.
:::

:::{grid-item-card} Maps that move
:link: guide/interactive
:link-type: doc
:img-top: assets/interactive/ab_test.svg
:img-alt: The two arms of an experiment, animated

Animate the cases of a log, or explore a map in the browser with tooltips and zoom.
:::
::::

## Four ideas

:::::{tab-set}
:class: ia-ideas

::::{tab-item} Any data in

Your columns keep their names. You only say which one is the case, the activity and the time. pandas,
polars, Arrow, DuckDB, files and plain lists all go through the same door:
[Data in and out](guide/data-in-out.md).

```python
rows = [
    {"order_no": 1, "step": "order", "at": "2026-03-02 09:00"},
    {"order_no": 1, "step": "pay", "at": "2026-03-02 09:20"},
    {"order_no": 2, "step": "order", "at": "2026-03-02 11:00"},
    {"order_no": 2, "step": "cancel", "at": "2026-03-03 08:30"},
]
ia.as_log(rows, case="order_no", activity="step", timestamp="at")
```

```output
EventLog(2 cases · 4 events · 3 activities · 2026-03-02 → 2026-03-03)
```
::::

::::{tab-item} Pieces

Every function is also a step. Steps chain with `|`, and a chain can be kept, varied and cached:
[Pieces and pipelines](concepts/pieces.md).

```python
orders = ia.datasets.order_to_cash()
simple = ia.filters.top_variants(k=5) | ia.discover.inductive(noise=0.1)
print(orders | simple)
```

```output
->('create order', 'check credit', +(->('pick items', 'pack items'), 'send invoice'), 'ship order', X(tau, 'send reminder'), 'receive payment')
```
::::

::::{tab-item} Experiments on virtual data

Describe a process, decide what a treatment changes, and simulate both arms. You know the truth, so you
see whether your analysis would find it: [Synthetic logs and simulation](guide/simulation.md),
[Experiments](guide/experiments.md).

```python
from intarsia import simulate as sim
from intarsia.experiment import reach, time_between

shop = sim.Process(
    ia.seq("visit", ia.xor(ia.seq("add to cart", ia.xor("pay", ia.tau())), ia.tau())),
    probabilities={"add to cart": 0.35, "pay": 0.40},
    waits={"add to cart": "2min", "pay": sim.lognormal("3min", 0.7)},
    arrivals="1000/day",
)
better_checkout = {"probabilities": {"pay": 0.46}, "scale_waits": {"pay": 0.75}}
visits = sim.ab_test(shop, effects=better_checkout, n_cases=20_000, seed=7)

metrics = [reach("pay"), time_between("add to cart", "pay")]
result = ia.experiment.ab_test(visits, by="arm", control="control", metrics=metrics, seed=1)
print(result.summary())
```

```output
treatment (9,993 cases) compared with control (10,007 cases): 2 comparisons, alpha = 0.05, Holm correction.
Arm sizes fit the planned split (p = 0.92).
Significant differences:
  - reach(pay): 13.7% → 16.3% (+2.6 pp, 95% CI +1.6 pp to +3.6 pp; +18.8% relative), p < 0.0001
  - time add to cart → pay: 3m 54s → 2m 58s (-56s, 95% CI -1m 8s to -44s; -23.8% relative), p < 0.0001
```
::::

::::{tab-item} Pictures

Maps, nets, trees and charts share one look, with a light, a dark and a paper theme. They can be shown as
they are, and they need no Graphviz: [Process diagrams](guide/visualization.md),
[Charts](guide/charts.md). One function saves all of them, and the ending of the file name chooses the
format:

```python
picture = ia.plot.process_map(orders, metric="median_duration", theme="dark")
ia.plot.save(picture, "orders.svg")
```
::::
:::::

## Find what you need

| You | Read |
|---|---|
| know pandas or SQL and are new to process mining | [Getting started](getting-started.md), then [Concepts](concepts/index.md) and the [Glossary](glossary.md) |
| know pm4py | [Coming from pm4py](pm4py.md) |
| want one thing done | [How-to recipes](howto/index.md) |
| want all options | [Guides](guide/index.md) and the [API reference](api/index.md) |
| want to know what an algorithm does exactly | [Algorithms and references](algorithms.md) |
| want to follow one question from the data to an answer | [Tutorials](tutorials/index.md) |
| prefer to read Korean | [한국어](ko/index.md): getting started and two tutorials |

## Where the project stands

intarsia is an alpha, version 0.1: names and options can still change. The [changelog](changelog.md) says
what each version changed. The source, the issues and the license (MIT) are in the
[repository](https://github.com/voidmain443/intarsia).

```{toctree}
:hidden:

getting-started
tutorials/index
guide/index
howto/index
gallery
api/index
concepts/index
pm4py
algorithms
glossary
faq
ko/index
changelog
contributing
dev/architecture
```
