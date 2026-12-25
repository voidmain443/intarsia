# Export to pandas, polars, Arrow and DuckDB

**The events**, one row each, with your column names:

```python
import intarsia as ia

log = ia.datasets.request_handling()
frame = log.to_pandas()
frame.columns.tolist()
```

```output
['case_id', 'activity', 'timestamp', 'resource', 'cost', 'channel', 'tier']
```

`log.to_polars()` and `log.to_arrow()` do the same. Case attributes are repeated on every event;
`case_attributes=False` leaves them out.

**The cases**, one row each with duration, length and attributes, ready for a regression:

```python
cases = ia.stats.case_table(log).to_polars()
cases.columns
```

```output
['case_id', 'start', 'end', 'duration', 'length', 'variant_index', 'channel', 'tier']
```

**A result**: every `Table` has the same three methods, and `to_csv` and `to_markdown`. Exports hold
plain numbers; `to_markdown` formats them for reading (`raw=True` does not):

```python
print(ia.stats.end_activities(log).to_markdown())
```

```output
| activity         | cases | share |
|:-----------------|------:|------:|
| pay compensation |     3 | 50.0% |
| reject request   |     3 | 50.0% |
```

**A database**: `to_duckdb` writes the log as a table that SQL can query, and a query result goes
back into a log.

```python
import duckdb

connection = duckdb.connect()
ia.interop.to_duckdb(log, connection, "events")
relation = connection.sql("select * from events where tier = 'gold'")
gold = ia.as_log(relation, case_attributes=["channel", "tier"])
gold.n_cases
```

```output
2
```

**Back again**: the frame of `to_pandas` remembers which column is the case, the activity and so on,
so `ia.as_log(frame)` needs no arguments:

```python
ia.as_log(frame) == log
```

```output
True
```

**A file**: `ia.write(log, "log.parquet")` picks the format by the extension. Parquet, XES and JSON
restore an equal log, roles included. A writer can also be a step of a pipeline:
`log | ia.filters.top_variants(k=5) | ia.write_csv("out.csv")`.

```python
ia.write(log, "log.parquet")
ia.read("log.parquet") == log
```

```output
True
```
