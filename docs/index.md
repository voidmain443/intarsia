# intarsia

**Process mining for Python in small pieces: any event data in, beautiful pictures and experiments out.**

```sh
pip install "intarsia[plot]"
```

```python
import intarsia as ia

log = ia.datasets.order_to_cash()
ia.plot.process_map(log)
```

![Process map of 1,000 orders](assets/start/map.svg)

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Getting started
:link: getting-started
:link-type: doc

From a Python list to a process map, a chart and a first experiment.
:::

:::{grid-item-card} A virtual A/B test
:link: tutorials/ab-test
:link-type: doc

Simulate control and treatment, test the difference, draw where it is.
:::

:::{grid-item-card} Gallery
:link: gallery
:link-type: doc

Every diagram and chart with the code that drew it.
:::

:::{grid-item-card} 한국어
:link: ko/index
:link-type: doc

시작하기와 튜토리얼 두 편을 한국어로 볼 수 있습니다.
:::
::::

## Four ideas

**Any data in.** Your columns keep their names; you say which one is the case, the activity, the time.
pandas, polars, Arrow, DuckDB, files or plain lists: [Data in and out](guide/data-in-out.md).

**Pieces.** Every function is also a step. Steps chain with `|`, and a chain can be varied and cached:
[Pieces and pipelines](concepts/pieces.md).

```python
simple = ia.filters.top_variants(k=5) | ia.discover.inductive(noise=0.1)
print(log | simple)
```

```output
->('create order', 'check credit', +(->('pick items', 'pack items'), 'send invoice'), 'ship order', X(tau, 'send reminder'), 'receive payment')
```

**Experiments on virtual data.** Describe a process, change something, and see whether your analysis finds
it: [Synthetic logs and simulation](guide/simulation.md), [Experiments](guide/experiments.md).

**Pictures.** Maps, nets, trees and charts that can be shown as they are, light, dark or for paper, without
Graphviz: [Process diagrams](guide/visualization.md), [Charts](guide/charts.md).

## Find what you need

| You | Read |
|---|---|
| know pandas or SQL and are new to process mining | [Getting started](getting-started.md), then [Concepts](concepts/index.md) and the [Glossary](glossary.md) |
| know pm4py | [Coming from pm4py](pm4py.md) |
| want one thing done | [How-to recipes](howto/index.md) |
| want all options | [Guides](guide/index.md) and the [API reference](api/index.md) |
| want to know what an algorithm does exactly | [Algorithms and references](algorithms.md) |

intarsia is an alpha, version 0.1: names and options can still change.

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
