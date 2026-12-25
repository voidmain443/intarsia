# Object-centric process mining

An ordinary event log gives every event exactly one case. Many processes are not like that:
an order has several items, a package carries items of different orders, and an event such as
"create package" belongs to all of them. `intarsia.ocel` keeps these relations. It follows the
OCEL 2.0 standard: **events**, **objects** of several **object types**, relations between
events and objects, and relations between objects.

## Build a log

The usual starting point is a table with one row per event and one column per object type. A
cell may hold one id, a list of ids, or nothing.

```python
>>> import intarsia as ia
>>> table = {
...     "activity": ["place", "pick", "pick", "pack", "pay"],
...     "timestamp": ["2024-05-01", "2024-05-02", "2024-05-03", "2024-05-04", "2024-05-05"],
...     "order": ["o1", "o1", "o1", None, "o1"],
...     "item": [["i1", "i2"], "i1", "i2", ["i1", "i2"], None],
... }
>>> small = ia.ocel.OCEL.from_event_table(table, objects=["order", "item"])
>>> small
OCEL(5 events · 3 objects · 2 object types · 4 activities · 2024-05-01 → 2024-05-05)

```

* pandas, polars and Arrow tables work as well as dicts of columns.
* Ids in one text cell, such as `"i1, i2"`, are split only if you say so: `sep=","`.
* Object ids are unique across types. If order `1` and customer `1` are different things, pass
  `prefix_ids=True`.
* Ids are kept as text, integers of any size included. A float id of 2^53 or more raises an
  error, because floats of that size cannot tell neighboring integers apart; give such ids as
  text or as integers (pandas: `Int64`).
* `object_attributes={"order": ["status"]}` turns a column into a (possibly changing) attribute
  of the objects.

`OCEL.from_tables` takes separate tables of events, objects and relations, and `OCEL.from_log`
converts an `EventLog`.

## Look at it

The rest of this page uses a generated order process with orders, items and packages.

```python
>>> ocel = ia.ocel.datasets.order_management()
>>> ia.ocel.object_type_stats(ocel).select("object_type", "objects", "events")
object_type  objects  events
item             247     841
order            100     722
package          144     458
[3 rows × 3 columns]

```

`ocel.describe()` shows the log at a glance, like `log.describe()` for an ordinary event log.

| Function | Question |
|---|---|
| `object_type_stats`, `event_type_stats` | How many objects and events of each type? |
| `objects_per_event` | How many objects take part in one event? |
| `object_lifecycles`, `lifecycle_durations` | How long do objects live? |
| `interaction_matrix` | Which types meet in the same events? |
| `object_graph` | Which objects are connected? |

## Flatten, and know what it costs

`flatten` picks one object type as the case and returns an ordinary `EventLog`, so all other
parts of intarsia can be used:

```python
>>> ia.DFG.from_log(small | ia.ocel.flatten(object_type="order"))
DFG(3 activities · 3 edges · 1 case)

```

No single choice is faithful, though:

```python
>>> ia.ocel.flatten(small, object_type="order").to_traces()
[('place', 'pick', 'pick', 'pay')]
>>> ia.ocel.flatten(small, object_type="item").to_traces()
[('place', 'pick', 'pack'), ('place', 'pick', 'pack')]

```

* **Deficiency**: events without an object of the type disappear. "pack" is missing for the
  order, "pay" for the items.
* **Convergence**: an event with several objects is copied into each of their cases. The order
  was placed once, but the item log shows it twice. Never add up counts or costs of such a log.
* **Divergence**: independent events look like a sequence. The order seems to repeat "pick", but
  these are two different items.

`flattening_effects` measures all three before you decide:

```python
>>> ia.ocel.flattening_effects(small).select(
...     "object_type", "lost_events", "duplicated_events", "divergent_events"
... )
object_type  lost_events  duplicated_events  divergent_events
item                   1                  2                 0
order                  1                  0                 2
[2 rows × 4 columns]

```

If object attributes change over time, `flatten(..., attributes="event")` uses the value at the
time of each event. Use it to train predictive models; the default stores the final value, which
an early event could not have known.

## The object-centric directly-follows graph

`discover_ocdfg` follows every object separately and merges the results into one graph. Nothing
is copied and no false loops between objects of different types arise.

```python
>>> graph = ia.ocel.discover_ocdfg(ocel)
>>> graph
OCDFG(3 object types · 12 activities · 26 edges)
>>> graph.project("order") == ia.DFG.from_log(ia.ocel.flatten(ocel, object_type="order"))
True

```

```python
ia.ocel.plot_ocdfg(graph, title="Order management")
```

![Object-centric graph of the order process](../assets/ocel/order-management.svg)

The time on an arrow runs from the completion of one activity to the completion of the next. If
the events have a `start_timestamp` attribute, it runs to the start of the next activity instead,
and the time spent inside the activities is in `graph.activity_table()`.

The number in a box counts events, the number on an arrow how often objects of that color take
the step. Useful options:

* `min_share=0.05` hides rare arrows, measured per object type.
* `object_types=["order", "package"]` draws some types; colors stay the same.
* `metric="median_duration"` labels arrows with waiting times.
* `direction="LR"`, `theme="dark"`, and `ax=` to draw into matplotlib axes.

```python
ia.ocel.plot_ocdfg(graph, metric="median_duration", object_types=["order", "package"])
```

![Median durations of orders and packages](../assets/ocel/order-management-durations.svg)

## Filter

Filters are pieces, so they chain with `|`:

```python
>>> part = (
...     ocel
...     | ia.ocel.filter_time(start="2024-03-04", end="2024-03-18")
...     | ia.ocel.filter_object_types(drop="package")
... )
>>> part.object_types
('item', 'order')

```

A filter on events also removes the objects that are left without events, and a filter on objects
the events left without objects. `orphans="keep"` turns this off. Relations never point to
something that is gone.

A name in `filter_event_types` or `filter_object_types` that does not occur in the log matches
nothing and gives an `ia.MissingActivityWarning` with the closest existing names. Functions that
work on one named object type, such as `flatten`, raise an error instead.

## Process executions

What is "one case" here? A *process execution* is a group of objects that are connected through
events or relations. Because packages combine orders, executions can become large; `ignore=`
names types that should not connect.

```python
>>> ia.ocel.executions(ocel).n_rows
37
>>> ia.ocel.executions(ocel, ignore="package").n_rows
63
>>> sample = ocel | ia.ocel.sample_executions(n=10, seed=1)
>>> ia.ocel.executions(sample).n_rows
10

```

Sample executions, not events: every remaining object then keeps its whole history.

## Read and write files

```python
>>> import pathlib, tempfile
>>> with tempfile.TemporaryDirectory() as folder:
...     path = pathlib.Path(folder) / "orders.sqlite"
...     ia.ocel.write(ocel, path)
...     ia.ocel.read(path) == ocel
True

```

| Format | Extensions |
|---|---|
| JSON | `.json`, `.jsonocel`, also with `.gz`; OCEL 1.0 files can be read |
| XML | `.xml`, `.xmlocel`, also with `.gz` |
| SQLite | `.sqlite`, `.sqlite3`, `.db` |

* All times are stored as UTC.
* A file that is damaged or contradicts itself raises `ia.ParseError`, which names the file and,
  where possible, the place.
* Relations to objects that a file does not define are such an error; `dangling="drop"` skips them.
* Types and attributes that a file declares but never uses are not kept.
* XML cannot hold control characters, and SQLite no attributes that differ only by case. Writing
  such a log raises an error instead of changing it.

## Next

- [From an order table to an object-centric view](../tutorials/object-centric.md), step by step.
- API: [intarsia.ocel](../api/ocel.md).

### Files from an untrusted source

A log is read into memory as a whole, and there is no limit on its size. Reading takes several
times the size of the file, and a compressed file can be a thousand times larger than it looks: a
`.gz` of 1 MB may expand to 1 GB. Check files that you did not produce yourself before you read
them, for example by counting the unpacked bytes and stopping at a limit:

```python
>>> import gzip
>>> def unpacked_size(path, limit=500_000_000):
...     """Size of a .gz file after unpacking; stops with an error at the limit."""
...     size = 0
...     with gzip.open(path) as file:
...         while chunk := file.read(1 << 20):
...             size += len(chunk)
...             if size > limit:
...                 raise ValueError(f"{path} unpacks to more than {limit:,} bytes")
...     return size
>>> with tempfile.TemporaryDirectory() as folder:
...     path = pathlib.Path(folder) / "orders.json.gz"
...     ia.ocel.write(ocel, path)
...     unpacked_size(path) > path.stat().st_size
True

```

For a service that accepts uploads, also read them in a separate process with a memory limit.
