# intarsia

[![CI](https://github.com/voidmain443/intarsia/actions/workflows/ci.yml/badge.svg)](https://github.com/voidmain443/intarsia/actions/workflows/ci.yml)
[![Documentation](https://img.shields.io/badge/docs-online-blue)](https://voidmain443.github.io/intarsia/)
[![PyPI](https://img.shields.io/pypi/v/intarsia)](https://pypi.org/project/intarsia/)
[![Python](https://img.shields.io/pypi/pyversions/intarsia)](https://pypi.org/project/intarsia/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

**Process mining for Python in small pieces: any event data in, beautiful pictures and experiments
out.**

![Six requests walk through a process map, colored by channel](docs/assets/gallery/animation.svg)

*Intarsia* is the craft of fitting small pieces of wood together into a picture. Process mining turns a
table of events, such as orders, tickets or clicks, into a picture of how things really run.

**Documentation:** [guides, tutorials and API reference](https://voidmain443.github.io/intarsia/) ·
[gallery](https://voidmain443.github.io/intarsia/gallery.html) · [한국어](README.ko.md)

## Install

```sh
pip install intarsia            # needs only NumPy
pip install "intarsia[plot]"    # adds matplotlib for charts, PNG and PDF
pip install "intarsia[all]"     # adds pandas, polars, pyarrow and duckdb as well
```

Python 3.11 or later. Process maps need neither Graphviz nor matplotlib.
[Optional dependencies](https://voidmain443.github.io/intarsia/concepts/optional-dependencies.html) lists the oldest supported versions.

## First example

```python
import intarsia as ia

log = ia.datasets.order_to_cash()
ia.plot.process_map(log, metric="median_duration", paths=0.3)
```

![An order process, colored by median time](docs/assets/readme/map.svg)

Boxes are activities, arrows are steps from one to the next, and dark arrows are slow. `paths=0.3` keeps the
most frequent 30% of the arrows. Here the money arrives late: customers who need a reminder have already
waited two weeks.

## Four ideas

### 1. Any data in

A log keeps your column names. You only say which column plays which role, and pandas, polars, Arrow,
DuckDB, CSV, Parquet, XES and plain Python lists all go through the same door.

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

To try an idea you need no data at all. One line of text is a log, and a log is one step from a model:

```python
log = ia.EventLog.from_text("abcd*3, acbd*2, aed")
print(log)
print(ia.DFG.from_log(log))
ia.plot.petri_net(ia.discover.alpha(log))
```

```output
EventLog(6 cases · 23 events · 5 activities)
DFG(5 activities · 8 edges · 6 cases)
```

![The Petri net of a log that was typed by hand](docs/assets/readme/net.svg)

### 2. Pieces

Every operation is a function of a log. Leave the log out, and it becomes a step that you can chain
with `|`, keep, and vary:

```python
from intarsia.experiment import Experiment

tickets = ia.datasets.support_tickets()
simplify = ia.filters.top_variants(k=5) | ia.discover.inductive(noise=0.1)

sweep = Experiment(
    simplify,
    logs=tickets,
    params={"top_variants.k": [1, 2, 5, 10, 20, 40], "inductive.noise": [0.0, 0.3]},
    metrics=[ia.conform.fitness],
)
ia.plot.metric_chart(sweep.run(cache="results"))
```

![Fitness of the model by number of variants and noise threshold](docs/assets/readme/sweep.png)

Twelve pipelines, one chart. With `cache=`, results are stored in a folder and the next run computes
only what changed. A pipeline can also end in a picture (`log | ia.discover.inductive() |
ia.plot.process_tree()`) or in a file (`log | ia.write_csv("out.csv")`).

### 3. Experiments on virtual data

Describe a process, decide what the treatment changes, and simulate both arms. You know the truth, so
you see whether your analysis would find it, before you spend a month on the real test. Two functions are
called `ab_test`: `sim.ab_test` simulates a test and returns its log, `ia.experiment.ab_test` analyzes a log.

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

```python
ia.plot.difference_map(visits, by="arm")
```

![Where the two arms differ](docs/assets/readme/difference.svg)

The map shows how the share of cases changes at every step. What is not significant fades.

Real data take the place of `visits`, and the rest stays as it is.

### 4. Pictures

Maps, BPMN diagrams, nets, trees and fifteen kinds of charts share one look, with light, dark and paper
themes. They are meant to be shown as they are, and every one takes `theme=`, `title=` and `ax=`. Maps can
be explored in the browser or animated, and
`ia.plot.save(picture, "file.svg")` writes any of them to a file.

```python
orders = ia.datasets.order_to_cash()
warehouse = ia.filters.activities(keep=["send invoice", "pick items", "pack items", "ship order"])
orders | warehouse | ia.discover.inductive() | ia.convert.to_bpmn() | ia.plot.bpmn()
```

![A discovered model as a BPMN diagram](docs/assets/readme/bpmn.svg)

```python
shop_log = ia.datasets.ab_test_example()
ia.plot.variants_chart(shop_log, k=6, figsize=(9, 3))
```

![The most frequent paths of 20,000 visits to a shop](docs/assets/readme/variants.png)

The [gallery](https://voidmain443.github.io/intarsia/gallery.html) shows all of them with their code.

## What is inside

| Subpackage | For |
|---|---|
| `intarsia.interop`, `intarsia.io` | dataframes, databases and files (XES, Parquet, BPMN, PNML), in and out |
| `intarsia.prep`, `intarsia.filters` | sessions, labels, features; keeping the cases that matter |
| `intarsia.stats`, `intarsia.org` | funnels, bottlenecks, rework, variants; people and handovers |
| `intarsia.plot` | process maps, difference maps, BPMN, nets, trees, networks, animations, charts |
| `intarsia.discover`, `intarsia.convert` | directly-follows graph, alpha, heuristics and inductive miner; model conversions |
| `intarsia.conform` | alignments, token replay, precision, soundness, temporal profiles, rules |
| `intarsia.simulate`, `intarsia.datasets` | synthetic logs, what-if scenarios, simulation twins; ready-made logs |
| `intarsia.experiment` | A/B tests, parameter grids, bootstrap, power, caching |
| `intarsia.predict` | next activity, remaining time, outcome; honest baselines |
| `intarsia.ocel` | object-centric event logs (OCEL 2.0) |
| `intarsia.core`, `intarsia.models` | the event log, tables and pieces; the model types |
| `intarsia.viz`, `intarsia.layout` | drawing and graph layout, for diagrams of your own |
| `intarsia.testing` | assertions and Hypothesis strategies for your tests |

## Documentation

Start with [Getting started](https://voidmain443.github.io/intarsia/getting-started.html) or with the tutorial on a
[virtual A/B test](https://voidmain443.github.io/intarsia/tutorials/ab-test.html). The site also has guides, how-to recipes, a glossary and
the API reference; [CONTRIBUTING.md](CONTRIBUTING.md) says how to build the site.
한국어 안내는 [README.ko.md](README.ko.md)에 있습니다.

## intarsia and pm4py

pm4py is the most complete open-source library of the field and has many algorithms that intarsia lacks.
intarsia grew out of a different need: to try things quickly, on data of any shape, with pictures that can
be shown as they are. It is written from scratch from the published papers, shares no code with pm4py
and has the MIT license. [Coming from pm4py](https://voidmain443.github.io/intarsia/pm4py.html) translates task by task and names the
differences.

## Status

Version 0.1, alpha: names and options can still change. What is not there yet:

- the ILP and split miners, POWL, Declare discovery and log skeletons
- object-centric Petri nets and conformance checking on object-centric logs
- BPMN inclusive gateways can be read and drawn but not executed
- streaming, and logs larger than memory
- deep learning models for prediction
- alignments are exact and written in Python. A model with many optional parallel branches can exceed the
  search budget (50,000 states per variant); you then get an error with advice, not an approximation

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) explains the setup, the checks and how to add a piece. One rule comes
first: contributions are written from the literature, never from GPL or AGPL code.

## License and literature

MIT, see [LICENSE](LICENSE). Every algorithm follows a published paper;
[Algorithms and references](https://voidmain443.github.io/intarsia/algorithms.html) lists them with the points where intarsia differs.
