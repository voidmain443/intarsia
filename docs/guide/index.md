# Guides

One page per area, each with every option that matters. Read them in any order.

## The log

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} Data in and out
:link: data-in-out
:link-type: doc

Turn tables, files and plain lists into an event log, and write a log back.
:::

:::{grid-item-card} Preparing a log
:link: preparation
:link-type: doc

Sessions, lifecycles and the other steps that need to know what a case is.
:::

:::{grid-item-card} Filtering a log
:link: filtering
:link-type: doc

Keep the cases, events, variants or time ranges that you need.
:::

:::{grid-item-card} Analyzing a log
:link: analysis
:link-type: doc

Counts, durations, variants and the work of the people behind the log.
:::
::::

## Pictures

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} Process diagrams
:link: visualization
:link-type: doc
:img-top: ../assets/diagrams/process_map_service.svg
:img-alt: A process map with waiting and service times

Maps, nets, trees and networks, with every option that matters.
:::

:::{grid-item-card} Interactive and animated diagrams
:link: interactive
:link-type: doc
:img-top: ../assets/interactive/request_handling.svg
:img-alt: An animated process map

A page with tooltips and zoom, or cases that walk through the map.
:::

:::{grid-item-card} Charts
:link: charts
:link-type: doc
:img-top: ../assets/charts/variants.png
:img-alt: A variant chart

The statistical charts of process mining, drawn with matplotlib.
:::
::::

## Models

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} Discovering a process model
:link: discovery
:link-type: doc

From a log to a map, a tree or a Petri net, and from one model to another.
:::

:::{grid-item-card} Checking conformance
:link: conformance
:link-type: doc

Does the log do what the model says, and where does it not?
:::

:::{grid-item-card} BPMN
:link: bpmn
:link-type: doc

Convert, draw and save BPMN 2.0 that modeling tools can open.
:::
::::

## Experiments

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} Synthetic logs and simulation
:link: simulation
:link-type: doc

Describe a process, generate a log, change one thing and generate again.
:::

:::{grid-item-card} Experiments
:link: experiments
:link-type: doc

Compare two groups with tests, and run a pipeline in many variants.
:::

:::{grid-item-card} Predicting what happens next
:link: prediction
:link-type: doc

Features without leaks and baselines for cases that are still running.
:::
::::

## More than one object per event

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} Object-centric process mining
:link: object-centric
:link-type: doc

Logs in which an event belongs to several objects, such as an order and its items.
:::
::::

## Building blocks for your own diagrams

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} Drawing your own diagrams
:link: rendering
:link-type: doc

Scenes, shapes and themes: what the built-in plots are made of.
:::

:::{grid-item-card} Graph layout
:link: layout
:link-type: doc

From boxes and arrows to coordinates, in pure Python and NumPy.
:::
::::

```{toctree}
:hidden:

data-in-out
preparation
filtering
analysis
visualization
interactive
charts
discovery
conformance
bpmn
simulation
experiments
prediction
object-centric
rendering
layout
```
