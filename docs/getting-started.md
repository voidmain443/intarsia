# Getting started

An **event log** is a table in which every row says that something happened: which *case* it
belongs to (an order, a ticket, a visit), which *activity* it was, and usually when. Process
mining reads such tables as processes. This page takes you from a plain Python list to a
process map, a chart and a first experiment.

## Install

```sh
pip install intarsia            # needs only NumPy
pip install "intarsia[plot]"    # adds matplotlib: charts, and PNG or PDF files
pip install "intarsia[all]"     # adds pandas, polars, pyarrow and duckdb as well
```

intarsia needs Python 3.11 or later. Process maps and the other diagrams work with the plain
install; the [statistical charts](guide/charts.md) need matplotlib. The oldest supported versions
are NumPy 1.26, matplotlib 3.8, pandas 2.0, polars 1.30, pyarrow 16 and duckdb 1.5.

## A log from a list

The shortest log is a list of sequences. That is enough to try an idea.

```python
import intarsia as ia

log = ia.EventLog.from_traces(
    [
        ["order", "pay", "ship"],
        ["order", "pay", "ship"],
        ["order", "cancel"],
    ]
)
log
```

```output
EventLog(3 cases · 8 events · 4 activities)
```

For letters there is an even shorter form, with counts: `ia.EventLog.from_text("abcd*3, acbd*2")`.

## A log from your data

Real data has one row per event. Pass it to `ia.as_log` and say which column plays which role.
Your columns keep their names, and a pandas or polars dataframe, an Arrow table, a database
cursor or a list of dictionaries all work the same way.

```python
import pandas as pd

events = pd.DataFrame(
    {
        "order_no": [1, 1, 1, 2, 2, 3, 3, 3],
        "step": ["order", "pay", "ship", "order", "cancel", "order", "pay", "ship"],
        "at": pd.to_datetime(
            [
                "2026-03-02 09:00",
                "2026-03-02 09:20",
                "2026-03-04 15:00",
                "2026-03-02 11:00",
                "2026-03-03 08:30",
                "2026-03-03 10:00",
                "2026-03-03 10:02",
                "2026-03-04 15:00",
            ]
        ),
        "country": ["KR", "KR", "KR", "DE", "DE", "KR", "KR", "KR"],
    }
)
orders = ia.as_log(
    events, case="order_no", activity="step", timestamp="at", case_attributes=["country"]
)
orders
```

```output
EventLog(3 cases · 8 events · 4 activities · 2026-03-02 → 2026-03-04)
```

Names such as `case_id`, `activity` and `timestamp` are recognized, and then
`ia.as_log(events)` is all you need. If nothing fits, the error message lists your columns
and shows the call to make.

## A process map

A process map shows which activity directly follows which, and how often. From here on we use
a log that ships with intarsia: 1,000 orders from creation to payment.

```python
log = ia.datasets.order_to_cash()
ia.plot.process_map(log)
```

![Process map of 1,000 orders](assets/start/map.svg)

Read it from the green dot to the red ring. The number in a box is how often the activity
occurred, the number on an arrow how often that step was taken. In a notebook the map appears
by itself; elsewhere save it. `ia.plot.save` takes everything the library draws, maps and charts
alike, and the ending of the file name chooses the format:

```python
ia.plot.save(ia.plot.process_map(log), "orders.svg")
```

The same map can show time instead of counts: on the arrows the time between two activities, in
the boxes the time an activity takes. `paths=0.3` keeps the most frequent 30% of the arrows.
Here the slow steps are the ones you would expect in any company: waiting for the customer to pay.

```python
ia.plot.process_map(log, metric="median_duration", paths=0.3)
```

![The same process colored by median time](assets/start/map-time.svg)

## A chart

Every distinct sequence of activities is a **variant**. The variant explorer is the quickest
way to see how orderly a process really is.

```python
ia.plot.variants_chart(log)
```

![The variants of the order process](assets/start/variants.png)

## Numbers

Functions return a `Table`, which prints itself and converts to pandas, polars or Arrow with
one call.

```python
slow = ia.stats.bottlenecks(log, k=3)
print(slow.select("source", "target", "frequency", "median_duration"))
slow["median_duration"].tolist()
```

```output
source         target           frequency  median_duration
ship order     receive payment        717           4d 16h
ship order     send reminder          209              14d
send reminder  receive payment        209           4d 11h
[3 rows × 4 columns]
[401737.138610562, 1209600.0, 384449.790263871]
```

The table prints durations and shares in readable units; the values themselves stay plain numbers,
and a duration is always in seconds. `slow.to_pandas()` gives a DataFrame.

## Pieces

Leave out the log and a function becomes a step that you can keep, combine and vary. Steps are
joined with `|` and read from left to right.

```python
slowest = ia.filters.variant_coverage(fraction=0.8) | ia.stats.bottlenecks(k=1)

for name in ("order_to_cash", "purchase_to_pay", "support_tickets"):
    worst = getattr(ia.datasets, name)() | slowest
    typical = ia.humanize_duration(worst["median_duration"][0])
    print(f"{name}: {worst['source'][0]} → {worst['target'][0]}, {typical}")
```

```output
order_to_cash: ship order → receive payment, 4d 15h
purchase_to_pay: match invoice → pay invoice, 20d 11h
support_tickets: resolve ticket → close ticket, 2d
```

## A first experiment

Is a difference real or luck? `compare_logs` tests it with the case as the unit of analysis.
New customers against returning ones:

```python
from intarsia.experiment import compare_logs, duration, reach

groups = log.split_by("customer")
result = compare_logs(
    groups["returning"],
    groups["new"],
    names=("returning", "new"),
    metrics=[reach("reject order"), duration()],
    seed=1,
)
print(result.summary())
```

```output
new (317 cases) compared with control returning (683 cases): 2 comparisons, alpha = 0.05, Holm correction.
Significant differences:
  - reach(reject order): 3.4% → 16.1% (+12.7 pp, 95% CI +8.7 pp to +17.3 pp; +377.8% relative), p < 0.0001
No significant difference (which does not prove there is none; look at the intervals):
  - duration: 9d 5h → 10d 5h (+1d, 95% CI -2h 39m to +2d 3h; +11.0% relative), p = 0.077
```

You do not need real data to experiment. The [A/B tutorial](tutorials/ab-test.md) describes a
process in a few lines, simulates both arms and finds the effect that was put in.

## Where to go next

- [From a raw table to a process map](tutorials/raw-table-to-map.md): the same steps on
  messier data.
- [Concepts](concepts/index.md): the few ideas everything else is built on.
- [Coming from pm4py](pm4py.md): a translation table.
