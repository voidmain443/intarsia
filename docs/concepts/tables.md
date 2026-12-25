# Results as `Table`

Whatever comes out as rows and columns is a `Table`: a small, immutable result that prints
itself, shows as a table in a notebook and converts to the library you like.

```python
import intarsia as ia

log = ia.datasets.order_to_cash()
table = ia.stats.variants(log)
table.head(3)
```

```output
variant                                                       cases  share  cumulative_share  length  median_duration
⟨create order, check credit, send invoice, pick items, pack…    583  58.3%             58.3%       7           5d 17h
⟨create order, check credit, send invoice, pick items, pack…    177  17.7%             76.0%       8          19d 21h
⟨create order, check credit, pick items, pack items, send i…    102  10.2%             86.2%       7           5d 14h
[3 rows × 6 columns]
```

## Units are for reading only

The table above prints `58.3%` and `5d 17h`, but it holds plain numbers: shares between 0 and 1, and
durations in seconds. A column knows its unit, and only printing uses it. Whatever you compute, export
or pass on is the number itself:

```python
float(table["share"][0]), float(table["median_duration"][0])
```

```output
(0.583, 493373.096320094)
```

`to_text(raw=True)` prints the numbers as they are, with the unit in the header:

```python
print(table.head(3).select("cases", "share", "median_duration").to_text(raw=True))
```

```output
cases [count]  share [share]  median_duration [seconds]
          583          0.583                     493373
          177          0.177                1.71696e+06
          102          0.102                     483696
[3 rows × 3 columns]
```

`table.units` lists the units, and `with_units` adds them to a table of your own:

```python
ia.Table({"team": ["a", "b"], "wait": [5400, 93600]}).with_units(wait="seconds")
```

```output
team    wait
a     1h 30m
b      1d 2h
[2 rows × 2 columns]
```

Facts about the whole table, such as the names of the two groups it compares, are in `table.meta`.

## Into your library

```python
frame = table.to_pandas()
type(frame).__name__, table.to_polars().shape, table.to_arrow().num_rows
```

```output
('DataFrame', (7, 6), 7)
```

There is also `to_dict()`, `to_records()`, `to_csv()` and `to_markdown()`.

## Without any library

A column is a NumPy array, so quick questions need no dataframe:

```python
float(table["cases"][:3].sum() / log.n_cases)
```

```output
0.862
```

`select`, `filter`, `sort`, `head`, `with_column` and `rename` cover small rearrangements.
Joins, group-bys and everything else are the business of a dataframe library; a `Table` does
not try to be one.

```python
activities = ia.stats.activity_frequency(log)
activities.filter(activities["cases"] < log.n_cases).sort("cases").select("activity", "cases")
```

```output
activity         cases
reject order        74
send reminder      209
pack items         926
pick items         926
receive payment    926
send invoice       926
ship order         926
[7 rows × 2 columns]
```

## Into a chart

Charts accept the table that the matching function returns, so you can filter or relabel the
numbers before you draw them:

```python
waits = ia.stats.bottlenecks(log, k=None)
ia.plot.bottleneck_chart(waits.filter(waits["frequency"] >= 100))
```

![Waiting time of the frequent transitions](../assets/concepts/bottlenecks.png)
