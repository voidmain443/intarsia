# Process diagrams

`intarsia.plot` draws process models itself. There is no Graphviz to install and matplotlib
is optional: a diagram is laid out by `intarsia.layout`, drawn by `intarsia.viz` and returned as
an `intarsia.viz.Diagram`.

```python
import intarsia as ia

log = ia.datasets.request_handling()
diagram = ia.plot.process_map(log)

diagram  # shows itself in a notebook (SVG)
diagram.to_svg()  # the SVG as a string
diagram.save("map.svg")  # .svg needs nothing; .png and .pdf need matplotlib
```

| function | draws |
| --- | --- |
| `process_map` | the directly-follows graph of a log, a `DFG` or a `HeuristicsNet` |
| `difference_map` | what changed between the arms of an experiment, two logs or two DFGs |
| `petri_net` | a Petri net with its marking and optional overlays |
| `process_tree` | a process tree |
| `network` | a weighted network, such as the handover of work |
| `bpmn` | a BPMN diagram |
| `ocdfg` | an object-centric directly-follows graph (the same function as `ia.ocel.plot_ocdfg`) |
| `save` | writes any of these, and any chart, to a file |

The statistical charts, such as `ia.plot.dotted_chart(log)`, have [their own page](charts.md).

Every one of these functions is a piece: called without its subject it is a step of a
pipeline, and the pipeline returns the picture.

```python
tree_picture = log | ia.discover.inductive() | ia.plot.process_tree(title="Requests")
```

Without `ax=` a drawing function returns a `Diagram`, with `ax=` the matplotlib `Axes`
it drew into; a type checker knows which.

## Process maps

```python
ia.plot.process_map(log)
```

![Process map](../assets/diagrams/process_map.svg)

How to read it:

- A box is an activity; the second line is its value (how often it occurred). The fill
  gets darker with that value.
- An arrow is a directly-follows step. Its **width** is always its frequency, on a
  square-root scale so that rare paths stay visible.
- The green dot and the red double ring are the start and the end of cases; the light
  arrows to and from them carry the number of cases that start or end there.
- The map reads in process order: an activity sits where cases first get to it, and the
  heaviest path runs as one straight line. Arrows that go back against that order (rework)
  are dashed and lighter, however often they are taken, so the main flow stays readable.

### Process order

A generic graph layout breaks cycles by weight alone, which can put a frequently repeated
activity at the very end. A process map knows more. From an event log, activities are
ordered by their *first occurrence* in each case: of two activities in the same case, the
one that appears first comes first, and the position of an activity is the mean share of
cases in which the others precede it. From a bare `DFG` or `HeuristicsNet` the same idea
is estimated from the graph, read as a Markov chain: how likely is it that a case reaches
one activity first and the other later, compared with the opposite. On every cycle, the steps that go against this order are the
rework edges. A step that lies on no cycle is never drawn backward.

### Metrics

```python
ia.plot.process_map(log, metric="median_duration", direction="LR")
```

![Median durations](../assets/diagrams/process_map_duration.svg)

`metric` is one of `"frequency"`, `"case_frequency"`, `"mean_duration"`,
`"median_duration"`, `"min_duration"`, `"max_duration"`, `"dependency"` (heuristics nets)
or the name of any metric layer of the `DFG`. With another metric than frequency the arrow
*color* shows the metric while the width keeps showing frequency: a rare but slow step is
thin and dark. Durations are written like `2h 5m`. A layer with negative values gets a
diverging color scale.

A duration on an arrow is the *time between two activities*: from the completion of one
to the start of the next. When the log has start timestamps, the boxes are colored by
the matching *service time*, the time the activity itself takes, and the two legends say
which is which. Without start timestamps the boxes stay plain, as above.

```python
tickets = ia.datasets.support_tickets()  # has start timestamps
ia.plot.process_map(tickets, metric="mean_duration", activities=0.8, paths=0.5)
```

![Waiting on the arrows, service time in the boxes](../assets/diagrams/process_map_service.svg)

`node_metric=` and `edge_metric=` choose the two separately, and `format=` replaces the
number format:

```python
dfg = ia.DFG.from_log(log).with_edge_metric("cost", {("decide", "pay compensation"): 412.5})
ia.plot.process_map(dfg, edge_metric="cost", format=lambda v: f"€{v:,.0f}")
```

### Simplifying

A map with every activity and every path of a real log is unreadable. For a log,
`activities=` and `paths=` keep that share of the most frequent activities and paths (as
`intarsia.discover.process_map` does; no activity is left dangling):

```python
ia.plot.process_map(log, activities=0.6, paths=0.2)
```

`max_nodes` (60 by default) refuses to draw a hairball and says how to simplify; pass
`max_nodes=None` to draw it anyway.

### Highlighting

```python
ia.plot.process_map(
    log,
    highlight=[
        "register request",
        "examine casually",
        "check ticket",
        "decide",
        "pay compensation",
    ],
)
```

![Highlight](../assets/diagrams/process_map_highlight.svg)

`highlight` takes a variant (a list of activities in order), a set of activities, or a
collection of `(source, target)` edges. The rest is dimmed.

### Other options

| option | effect |
| --- | --- |
| `direction="TB"`, `"LR"`, `"BT"`, `"RL"` | where the flow goes |
| `edge_labels=False` | no numbers on the arrows (more compact) |
| `legend=False` | no legend below the map |
| `title="..."` | a heading |
| `theme="dark"`, `"paper"`, an `intarsia.viz.Theme` | colors and fonts; the current theme by default |
| `ax=ax` | draw into matplotlib axes and return them |

A name that is not among the choices of an option (a metric, a direction, a layout, a
theme) raises `ia.OptionError`, which lists the choices and suggests the nearest one:
`metric="mean_durations"` answers "Did you mean 'mean_duration'?". `RenderError` is for a
figure that cannot be drawn, such as a map with more nodes than `max_nodes`.

Labels are measured before they are drawn: long names wrap into two lines and are then cut
with `…`, and the same holds for Hangul and other wide scripts.

```python
orders = ia.EventLog.from_variants(
    {
        ("주문 접수", "재고 확인", "결제 승인", "포장", "배송"): 640,
        ("주문 접수", "재고 확인", "공급업체 발주 및 입고 대기", "결제 승인", "포장", "배송"): 180,
        ("주문 접수", "재고 확인", "결제 승인", "포장", "배송", "반품 접수"): 60,
        ("주문 접수", "재고 확인", "주문 취소"): 45,
    }
)
ia.plot.process_map(orders)
```

![Hangul labels](../assets/diagrams/process_map_hangul.svg)

Models draw themselves with the same functions: `dfg.plot(direction="LR")`,
`heuristics_net.plot()`, `net.plot()`, `tree.plot()`, and they appear as SVG in a notebook.

## Difference maps

An experiment is one log with a case attribute that says which arm a case is in.
`difference_map` splits it and draws what changed:

```python
visits = ia.datasets.ab_test_example()
ia.plot.difference_map(visits, by="arm")
```

![Difference map of an experiment](../assets/diagrams/difference_map.svg)

The map is the union of both processes. Color tells direction and size of the change, the
label gives the number, and what exists on one side only is dashed and named. The legend
says which way the difference goes (`treatment − control`) with the names found in the
data; `control=` chooses the control arm, as in `ia.experiment.ab_test`. With more than two arms,
`treatment=` names the one to compare with it.

One map compares two arms. When the attribute has more values, name the two; the error
of a call without `treatment=` lists the arms and the call to write.

```python
requests = ia.datasets.request_handling()  # channel: web, email, phone
by_phone = ia.plot.difference_map(requests, by="channel", control="web", treatment="phone")
```

The numbers are those of `ia.experiment.compare_process`, so the map agrees with the
tables of the experiment. Differences that are not significant there are faded, and the
legend says so; `significant=False` draws everything in full.

By default the map compares the *share of cases* that pass through an activity or take a
step. Every case of both arms starts with a visit, so `visit` shows `0 pp` whatever
happens later; the checkout was reached by 3.5 percentage points more cases.

| `metric` | compares | label |
| --- | --- | --- |
| `"case_share"` (default) | the share of cases that pass through an activity or a step | `+3.5 pp` |
| `"probability"` | of the visits to an activity, the share that goes on along the step | `+11 pp` |
| `"mean_duration"`, `"median_duration"` | the time between two activities | `−19s` |
| `"frequency"` | counts | `+12` |
| `"relative"` | relative change of the counts | `−18%` |
| `"per_case"` | how often an activity occurs per case (rework) | `+0.2` |

The unit decides the format: shares are differences in percentage points, durations are
signed durations, counts are signed counts. `format=` replaces it.

Two logs work the same way; the first one is the control. In a pipeline the second side
is given by name.

```python
tickets = ia.datasets.support_tickets().split_by("priority")
ia.plot.difference_map(
    tickets["low"],
    tickets["high"],
    metric="mean_duration",
    labels=("low priority", "high priority"),
)
```

![Where high priority tickets wait less](../assets/diagrams/difference_duration.svg)

```python
same = tickets["low"] | ia.plot.difference_map(other=tickets["high"], metric="mean_duration")
```

A comparison graph can be drawn directly, for example after looking at its numbers:

```python
change = ia.experiment.compare_process(visits, by="arm")
ia.plot.difference_map(change, metric="probability", labels=("control", "treatment"))
```

![Probability of each step](../assets/diagrams/difference_significant.svg)

A graph tells the map about itself through `meta`: `arms` (control first), `by` and
`units` (`"share"`, `"seconds"` or `"count"` per layer). Without them the map reads the
unit from the name of the layer and calls the sides A and B unless `labels=` names them.
Two bare `DFG`s know no cases; for them the default is `"share"`, the share of all events
and of all steps.

## Petri nets

```python
net = ia.discover.alpha(ia.datasets.request_handling())
ia.plot.petri_net(net)
```

![Petri net from the alpha miner](../assets/diagrams/petri_net_alpha.svg)

Places are circles, transitions boxes, silent transitions slim dark bars. Places of the
initial marking have a green outline, places of the final marking a red double ring.
Tokens of `marking=` (the initial marking by default) are dots, or a number above four.
Arc weights above one are written on the arc.

Overlays take nodes, node names or transition labels as keys:

```python
ia.plot.petri_net(
    net,
    node_values={"decide": 9, "check ticket": 9},  # fill color, with a legend (value_title=)
    node_labels={"decide": "9 fired"},  # an extra line of text
    highlight=["check ticket", "decide"],  # emphasize, dim the rest
    direction="TB",
)
```

## Process trees

```python
ia.plot.process_tree(ia.discover.inductive(log))
```

![Process tree](../assets/diagrams/process_tree.svg)

Operators are circles: an arrow for sequence, a cross for exclusive choice, a plus for
parallel, a circular arrow for loop (the first child is the body). Activities are boxes,
silent steps small grey squares. `highlight=["decide"]` emphasizes activities and their
path from the root, `node_values=` colors the leaves.

## Networks

```python
ia.plot.network(ia.org.handover_of_work(log), weight_title="Handovers")
```

![Handover of work](../assets/diagrams/network.svg)

`network` takes an edge table (`source`, `target` and a weight column), a square matrix
table, a mapping `{(source, target): weight}` or an array with `labels=`. Nodes grow and
darken with the total weight of their edges; edges get wider and darker with their own.
`layout` is `"force"` (deterministic for a given `seed`), `"circular"` or `"layered"`;
`directed=False` merges both directions, `min_weight=` hides weak ties and
`edge_labels=True` writes the weights.

A net is laid out in the order of the process: every place and transition sits as far
along as it is from the initial marking, and only the arcs of a loop lead back.

## Saving

`ia.plot.save` writes any picture to a file: a `Diagram`, an `Animation`, or the `Axes`
or `Figure` of a chart. The suffix chooses the format, and the path comes back.

```python
import tempfile
from pathlib import Path

folder = Path(tempfile.mkdtemp())
ia.plot.save(diagram, folder / "map.png")  # 192 dpi; dpi= and scale= change that
written = log | ia.plot.dotted_chart() | ia.plot.save(path=folder / "dotted.png")
```

For a chart `save` uses the background of the theme, crops to the content and then
closes the figure (`close=False` keeps it). Charts register their figure with pyplot, as
every matplotlib function does, so a loop that draws charts without `save` has to close
them itself:

```python
import matplotlib.pyplot as plt

for channel, part in visits.split_by("arm").items():
    ax = ia.plot.dotted_chart(part)
    ax.figure.savefig(folder / f"{channel}.png")
    plt.close(ax.figure)  # or: ia.plot.save(ax, folder / f"{channel}.png")
```

## Inside a matplotlib figure

`ax=` draws a diagram into axes of your own, for example beside a chart. One rule decides
its size: the diagram is drawn at its own size, with the text as large as in a figure of
the diagram alone (12 px, which is 9 pt), whenever the axes have room for it. It shrinks,
as one unit, only when it does not fit, and it never grows or gets cut off. So give the
figure the room the diagram needs: a `Diagram` knows its `width` and `height` in pixels
at 96 per inch.

```python
figure, (left, right) = plt.subplots(1, 2, figsize=(13, 7.5))
ia.plot.process_map(log, ax=left)
ia.plot.dotted_chart(log, ax=right)
figure
```

![A map beside a chart](../assets/diagrams/map_beside_chart.png)

When shrinking makes the smallest text smaller than 5 pt, a warning says so and names a
`figsize` that fits. `diagram.draw(ax, scale=None)` fills the axes instead, whatever
their size.

## Limits

- The picture is static. Tooltips and zoom need the [interactive form](interactive.md).
- Very dense maps stay dense: simplify first. Heavy edges that skip several ranks beside
  the main path still take a lane of their own, and in left-to-right maps wide labels
  crowd the short gaps between ranks.
- Drawn into matplotlib axes (`ax=`) that are too small, a diagram shrinks to fit and
  its text with it; see [Inside a matplotlib figure](#inside-a-matplotlib-figure).

## Next

- [Interactive and animated diagrams](interactive.md)
- [Charts](charts.md)
- [Change themes and fonts](../howto/themes-and-fonts.md)
- [Drawing your own diagrams](rendering.md)
