# From a raw table to a process map

*Five minutes, no process mining knowledge needed.*

You receive an export from a purchasing system and the question "where does the time go?". At
the end of this page you have a picture that answers it.

## The table

We take a purchasing log that ships with intarsia and dress it up as such an export: the column
names of the source system, one row per event, and 2% of the rows with a wrong step, as it
happens in real systems.

```python
import intarsia as ia

clean = ia.datasets.purchase_to_pay()
noisy = ia.simulate.relabel_events(clean, rate=0.02, seed=1)
export = noisy.to_pandas(case_attributes=True).rename(
    columns={"case_id": "DOC_NO", "activity": "STEP", "timestamp": "FINISHED_AT"}
)
export = export[["DOC_NO", "STEP", "FINISHED_AT", "category", "amount"]]
export.head(4)
```

```output
   DOC_NO                   STEP  ...  category      amount
0       0     create requisition  ...  services  784.394829
1       0    approve requisition  ...  services  784.394829
2       0  create purchase order  ...  services  784.394829
3       0          receive goods  ...  services  784.394829

[4 rows x 5 columns]
```

## The log

intarsia does not ask you to rename anything. Say which column identifies the **case** (one
purchase), which one the **activity** (the step) and which one the time. Category and amount
are the same in every row of a purchase, so they become attributes of the case.

```python
log = ia.as_log(
    export,
    case="DOC_NO",
    activity="STEP",
    timestamp="FINISHED_AT",
    case_attributes=["category", "amount"],
)
log.describe()
```

```output
metric                value
cases                 1,000
events                6,812
activities            9
variants              99
events per case       min 2 · median 7 · mean 6.81 · max 13
first event           2025-01-06 02:44:48
last event            2025-04-03 10:52:51
median case duration  32d 2h
mean case duration    29d 2h
[9 rows × 2 columns]
```

Look at the first rows before you go on: does the number of cases match what you know about the
business? Does the period? Most mistakes in a process analysis are made here, with a wrong
column or a wrong time format.

## The first map

```python
ia.plot.process_map(log, legend=False, edge_labels=False)
```

![Every path of the raw log](../assets/tutorials/map-raw.svg)

This is what process miners call spaghetti. Every arrow is true, in the sense that it is in the
table, but the few wrong rows produce many rare paths that hide the process.

## A map you can read

A sequence of activities that some case followed is called a **variant**. Here a handful of
variants cover most purchases, and the wrong rows create dozens that occur once. Keep the
frequent variants that together cover 85% of the purchases:

```python
main = log | ia.filters.variant_coverage(fraction=0.85)
print(f"{main.n_cases} purchases follow {main.variants().n_rows} variants")
ia.plot.process_map(main)
```

```output
853 purchases follow 5 variants
```

![The main paths](../assets/tutorials/map-simple.svg)

Now the process is visible. After the purchase order, goods and invoice arrive in either
order; the invoice is matched, and sometimes a mismatch has to be resolved first; then it is
paid. Dashed arrows go back to an earlier step.

A simplified map leaves something out by definition, here 15% of the purchases. Say so when you
show it to somebody. The other way to simplify keeps all cases and hides rare arrows instead:
`ia.plot.process_map(log, activities=0.9, paths=0.2)`.

## Where the time goes

The same map, colored by the median time from one step to the next:

```python
ia.plot.process_map(main, metric="median_duration", title="Median time between steps")
```

![The same map, colored by time](../assets/tutorials/map-time.svg)

And as numbers, ranked by the total time that all purchases, the rare ones included, spent waiting:

```python
ia.plot.bottleneck_chart(log, k=6)
```

![Total waiting time per step](../assets/tutorials/map-bottlenecks.png)

The answer to the question: purchases wait for the payment run, long after the invoice has been
matched, and before that for the goods and the invoice of the supplier. The approval, which
everybody complains about, hardly matters.

## One step further

Is it the same for services, where no goods have to be delivered? Each group is a log of its
own:

```python
for category, part in log.split_by("category").items():
    days = ia.stats.duration_quantiles(part, q=[0.5])["duration"][0] / 86400
    print(f"{category:<10} {part.n_cases:>4} purchases, median {days:.0f} days")
```

```output
equipment   193 purchases, median 33 days
materials   500 purchases, median 33 days
services    307 purchases, median 30 days
```

## What you have seen

- `ia.as_log` takes the table as it is; roles say what the columns mean.
- One filter in front of the map turns spaghetti into a process.
- `metric="median_duration"` turns the process into an answer.

Next: [test whether a difference between two groups is real](ab-test.md), or
[clean and regroup messier data](../guide/preparation.md).
