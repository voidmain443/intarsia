# Data in and out

Any event data becomes an `EventLog` in one call. You keep your column names, and no
dataframe library is needed. The ones you have installed are recognized when you pass their
objects.

```python
>>> import intarsia as ia
>>> from intarsia import interop, io

```

| My data looks like ... | Use |
|---|---|
| [one row per event](#one-row-per-event), in any dataframe, database or Python structure | `ia.as_log(data)` |
| [a list of traces, or variants with counts](#traces-and-variants) | `ia.as_log(data)` |
| [one row per case, one timestamp column per step](#one-row-per-case-one-column-per-step) | `interop.from_wide` |
| [paths such as `home > search > buy` with counts](#aggregated-paths) | `interop.from_paths` |
| [a status history with valid-from and valid-to](#a-status-history) | `interop.from_intervals` |
| [a table of transitions with counts](#a-table-of-transitions) | `interop.from_edges` |
| [a file](#a-file) | `ia.as_log(path)`, `ia.read_csv`, `ia.read_xes`, ... |

## One row per event

Say which column is what. Names such as `case_id`, `activity` and `timestamp` are recognized
without being told.

```python
>>> rows = [
...     {"order": 7, "step": "create", "at": "2024-01-01 10:00", "country": "KR"},
...     {"order": 7, "step": "pay", "at": "2024-01-01 10:05", "country": "KR"},
...     {"order": 9, "step": "create", "at": "2024-01-02 08:00", "country": "DE"},
... ]
>>> log = ia.as_log(rows, case="order", activity="step", timestamp="at")
>>> log.to_traces()
[('create', 'pay'), ('create',)]

```

The same call reads a pandas, polars or pyarrow table, a polars `LazyFrame`, a DuckDB
relation, any object with the Arrow PyCapsule interface, a dict of columns, a NumPy
structured array, or a database cursor. The same data gives an equal log, whatever it came
in:

```python
>>> import pandas as pd, polars as pl, sqlite3
>>> roles = dict(case="order", activity="step", timestamp="at")
>>> ia.as_log(pd.DataFrame(rows), **roles) == ia.as_log(pl.DataFrame(rows), **roles) == log
True
>>> database = sqlite3.connect(":memory:")
>>> _ = database.execute("create table events (id, what)")
>>> _ = database.executemany("insert into events values (?, ?)", [(1, "a"), (1, "b")])
>>> cursor = database.execute("select * from events")
>>> ia.as_log(cursor, case="id", activity="what").to_traces()
[('a', 'b')]
>>> database.close()

```

A column with one value per case is better kept as a case attribute:

```python
>>> log = ia.as_log(rows, **roles, case_attributes=["country"])
>>> log.case_attr("country")
array(['KR', 'DE'], dtype='<U2')

```

### Timestamps

ISO-8601 text, `datetime` objects and every library's timestamp type are understood. Values
with a time zone are converted to UTC. Epoch numbers need a `unit`, other text a
`timestamp_format`:

```python
>>> events = {"case_id": [1, 1], "activity": ["a", "b"]}
>>> x = ia.as_log({**events, "timestamp": [1706695200, 1706698800]}, unit="s")
>>> y = ia.as_log(
...     {**events, "timestamp": ["31/01/2024 10:00", "31/01/2024 11:00"]},
...     timestamp_format="%d/%m/%Y %H:%M",
... )
>>> x == y
True

```

### Missing values and types

An event without case, activity or timestamp is an error, unless you pass `missing="drop"`.
In all other columns gaps are fine. Integers with gaps become floats with `nan`, text with
gaps holds `None`, decimals become floats, and lists become tuples.

## Traces and variants

```python
>>> ia.as_log([["a", "b", "c"], ["a", "c"]]).n_cases
2
>>> ia.as_log({("a", "b", "c"): 20, ("a", "c"): 5}).n_cases
25
>>> ia.as_log({"order-1": ["a", "b"], "order-2": ["a", "c"]}).case_ids
array(['order-1', 'order-2'], dtype='<U7')

```

Tuples of `(case, activity)` or `(case, activity, timestamp)` are events. A list of text
pairs can mean two things, so intarsia asks instead of guessing:

```python
>>> ia.as_log([("o1", "create"), ("o1", "pay")])
Traceback (most recent call last):
    ...
intarsia.core.errors.SchemaError: a list of pairs such as ('o1', 'create') may hold (case, activity) events or traces of two activities. Say which one you mean:
    as_log(rows, columns=['case_id', 'activity'])
    as_log(rows, shape='traces')
>>> ia.as_log([("o1", "create"), ("o1", "pay")], columns=["case_id", "activity"]).to_traces()
[('create', 'pay')]

```

## One row per case, one column per step

Typical of ERP and CRM exports. A missing timestamp means that the step did not happen, and
the remaining columns become case attributes.

```python
>>> orders = {
...     "order_id": [1, 2],
...     "country": ["KR", "DE"],
...     "created_at": ["2024-01-01", "2024-01-02"],
...     "paid_at": ["2024-01-03", None],
...     "shipped_at": ["2024-01-04", "2024-01-05"],
... }
>>> log = interop.from_wide(
...     orders,
...     case="order_id",
...     milestones={"created_at": "create order", "paid_at": "pay", "shipped_at": "ship"},
... )
>>> log.to_traces()
[('create order', 'pay', 'ship'), ('create order', 'ship')]
>>> log.case_columns
('country',)

```

## Aggregated paths

Product analytics tools export paths with a count. Each counted visit becomes a case.

```python
>>> journeys = {"path": ["home > search > buy", "home > leave"], "users": [120, 480]}
>>> interop.from_paths(journeys, path="path", count="users").to_variants()
{('home', 'leave'): 480, ('home', 'search', 'buy'): 120}

```

`sep=` sets another separator. A plain list of paths or a `{path: count}` mapping works
without column names.

## A status history

Each row says from when to when a state was valid. The start becomes the `start_timestamp`
role, so durations are the time spent in the state.

```python
>>> history = [
...     {"ticket": 1, "status": "open", "since": "2024-01-01", "until": "2024-01-03"},
...     {"ticket": 1, "status": "closed", "since": "2024-01-03", "until": None},
... ]
>>> log = interop.from_intervals(
...     history, case="ticket", state="status", start="since", end="until"
... )
>>> log.to_traces(), log.roles.start_timestamp
([('open', 'closed')], 'since')

```

The current state has no end yet. By default it completes at its own start;
`open_end="latest"`, `open_end="drop"` or `open_end="2024-02-01"` choose otherwise. Without
an `end` column a state lasts until the next one begins.

## A table of transitions

If only the aggregated flow is available there are no cases to rebuild, but there is a graph:

```python
>>> moves = {"from": [None, "cart", "cart"], "to": ["cart", "pay", "leave"], "n": [10, 7, 3]}
>>> interop.from_edges(moves, source="from", target="to", count="n")
DFG(3 activities · 2 edges · 10 cases)

```

A row without source counts cases that start there, and a row without target cases that end.

All four functions also take the path of a CSV, JSON Lines, Parquet or Arrow file.

## A file

`ia.as_log(path)` and `io.read(path)` choose the reader by the extension, and `io.write`
the writer. The options of the readers can be passed along.

```python
>>> import pathlib, tempfile
>>> temporary = tempfile.TemporaryDirectory()
>>> folder = pathlib.Path(temporary.name)
>>> text = "주문;단계;시각\n1;접수;2024-01-01 10:00\n1;결제;2024-01-01 10:05\n"
>>> _ = (folder / "export.csv").write_text(text, encoding="cp949")
>>> log = ia.read_csv(
...     folder / "export.csv", case="주문", activity="단계", timestamp="시각", encoding="cp949"
... )
>>> log.to_traces()
[('접수', '결제')]

```

| Format | Functions | Needs | Restores an equal log |
|---|---|---|---|
| XES `.xes`, `.xes.gz` | `read_xes`, `write_xes` | nothing | yes |
| CSV, TSV | `read_csv`, `write_csv` | nothing | if you name roles and case attributes; types are inferred |
| JSON Lines | `read_jsonl`, `write_jsonl` | nothing | as for CSV |
| Parquet | `read_parquet`, `write_parquet` | pyarrow or polars | yes |
| Arrow IPC | `read_arrow`, `write_arrow` | pyarrow or polars | yes, with pyarrow |
| JSON | `save`, `load` | nothing | yes |
| OCEL 2.0 `.jsonocel`, `.xmlocel`, `.sqlite` | `io.read`, `io.write` | nothing | an equal `OCEL` |

**CSV.** The delimiter is found, `.gz` is unpacked, and columns of numbers, booleans and
ISO-8601 timestamps get their type. Activities stay text, and so do codes like `007`. Large
files are split by polars, pyarrow or pandas if one is installed, with the same result as
the built-in parser.

**XES.** Trace attributes become case attributes named `case:<key>`. A classifier of the
file can define the activity: `ia.read_xes(path, classifier="Activity classifier")`.
`io.xes_header(path)` shows classifiers, extensions and log attributes. Your own column names
survive a round trip, although the file uses the standard keys:

```python
>>> ia.write_xes(log, folder / "log.xes.gz")
>>> ia.read_xes(folder / "log.xes.gz") == log
True

```

**Files from strangers.** A damaged file ends in `ia.ParseError`, and XML entities cannot reach
other files. There is no size limit, though: a small `.gz` file can expand to gigabytes in
memory. Check the unpacked size of files you do not trust before you read them.

**Models.** Petri nets go to PNML, process trees to PTML, BPMN diagrams to `.bpmn`, and every
model, table and log to JSON:

```python
>>> tree = ia.seq("a", ia.loop("b", "c"))
>>> io.write(tree, folder / "tree.ptml")
>>> io.read(folder / "tree.ptml") == tree
True
>>> io.save(ia.DFG.from_log(log), folder / "dfg.json")
>>> io.load(folder / "dfg.json")
DFG(2 activities · 1 edge · 1 case)

```

**Object-centric logs.** `io.write`, `io.save` and `io.read` hand an `OCEL` to
[`intarsia.ocel`](object-centric.md). A `.json` file is standard OCEL 2.0 JSON:

```python
>>> orders = ia.ocel.datasets.order_management(n_orders=5)
>>> io.write(orders, folder / "orders.json")
>>> io.read(folder / "orders.json") == orders
True

```

### Writing inside a pipeline

Every writer has two forms. With a subject it writes at once and returns `None`:
`ia.write_csv(log, "out.csv")`. Without one it is a step that writes whatever reaches it and
passes it on unchanged, so it can end a pipeline or stand in the middle:

```python
>>> steps = (
...     ia.filters.top_variants(k=5)
...     | io.write(folder / "clean.csv")
...     | ia.discover.dfg()
...     | io.save(folder / "clean-dfg.json", indent=2)
... )
>>> log | steps
DFG(2 activities · 1 edge · 1 case)
>>> sorted(path.name for path in folder.glob("clean*"))
['clean-dfg.json', 'clean.csv']
>>> temporary.cleanup()

```

The path is the only option that may be given without its name, in both forms; `path=` works
too. All others are keyword only.

## Out again

`log.to_pandas()`, `log.to_polars()` and `log.to_arrow()` return one row per event with your
column names. Activities are categorical, timestamps are real timestamps, and case attributes
are repeated on every event (`case_attributes=False` leaves them out).

```python
>>> log.to_polars().columns
['주문', '단계', '시각']
>>> ia.as_log(log.to_arrow()) == log
True

```

Arrow tables and pandas frames remember the roles and case attributes, so they need no
arguments on the way back, also after you filtered, sorted or extended a frame. pandas keeps
them in `frame.attrs["intarsia"]`; a column you renamed or dropped is looked up by its name
again, and arguments you pass always win. Some pandas operations, such as `merge`, drop
`attrs`.

```python
>>> frame = log.to_pandas()
>>> ia.as_log(frame[frame["단계"] == "결제"]).to_traces()
[('결제',)]

```

polars frames, DuckDB tables, CSV and JSON Lines files have no place for that. Pass the roles
of a log with the same columns; they include its case attributes:

```python
>>> ia.as_log(log.to_polars(), roles=log.roles) == log
True

```

`roles=log` does the same. `case_attributes=` overrides what the roles say.

`log.to_records()` returns the same rows as dicts with plain Python values.
`interop.to_duckdb(log, connection, "events")` stores the log as a database table.

## Next

- [Preparing a log](preparation.md): sessions, labels, features.
- Recipes: [timestamps](../howto/timestamps.md), [start and end times](../howto/start-and-end-times.md), [exporting](../howto/export.md).
- API: [intarsia.interop](../api/interop.md), [intarsia.io](../api/io.md).
