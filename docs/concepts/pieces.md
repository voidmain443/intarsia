# Pieces and pipelines

An intarsia picture is made of small pieces that fit together, and so is an analysis in this library.
Every operation follows one calling convention: the thing it works on comes first, and everything else
is a named option.

```python
import intarsia as ia

log = ia.datasets.support_tickets()
ia.filters.top_variants(log, k=3)
```

```output
EventLog(601 cases · 3,714 events · 7 activities · 2025-01-06 → 2025-01-16)
```

Leave out the log, and you get the operation itself, to be applied later:

```python
step = ia.filters.top_variants(k=3)
step
```

```output
top_variants(k=3)
```

## Joining pieces

`|` applies a piece to a log, or joins two pieces to a pipeline. A pipeline is a piece too, so
it can be stored, passed around and joined again.

```python
busy = ia.filters.attribute(column="channel", keep="chat") | ia.filters.top_variants(k=3)
flow = busy | ia.discover.dfg()
print(flow)
log | flow
```

```output
attribute(column='channel', keep='chat') | top_variants(k=3) | dfg()
DFG(7 activities · 8 edges · 208 cases)
```

This is the same as calling the functions one after the other. There is no hidden state and
nothing is delayed once a log is given.

## Ending in a picture or a file

Drawings and writers are pieces as well. A pipeline can end in any picture:

```python
log | ia.filters.top_variants(k=3) | ia.discover.inductive() | ia.plot.process_tree()
```

![The process tree of three variants](../assets/concepts/pipeline.svg)

or in a file. A writer passes the log on, so a pipeline can go on after it:

```python
log | ia.filters.top_variants(k=3) | ia.write_csv("frequent.csv") | ia.discover.dfg()
```

```output
DFG(7 activities · 8 edges · 601 cases)
```

## Changing the settings

A pipeline knows its options by the names of its steps:

```python
flow.get_params()
```

```output
{'attribute.column': 'channel', 'attribute.keep': 'chat', 'top_variants.k': 3}
```

`with_params` returns a changed copy. That is all that is needed to try variations:

```python
for k in (1, 3, 10):
    print(k, log | flow.with_params({"top_variants.k": k}))
```

```output
1 DFG(6 activities · 5 edges · 110 cases)
3 DFG(7 activities · 8 edges · 208 cases)
10 DFG(9 activities · 12 edges · 272 cases)
```

For more than a handful, an [`Experiment`](../guide/experiments.md#run-many-variants) runs the
whole grid, records failures, runs shared steps only once and returns one table.

## Your own pieces

Any function that takes the log first and options by name can become a piece:

```python
@ia.piece
def only_long(log: ia.EventLog, /, *, at_least: int = 5) -> ia.EventLog:
    """Keep the cases with many events."""
    return log.filter_cases(log.case_lengths >= at_least)


log | only_long(at_least=15) | ia.discover.dfg()
```

```output
DFG(9 activities · 12 edges · 65 cases)
```

An existing function or a lambda needs no decorator when it follows a log or a piece. To start a
pipeline with one, or to give it a name, wrap it in `ia.as_piece`:

```python
first_steps = ia.filters.prefix(n=1) | (lambda part: part.activities)
log | first_steps
```

```output
('open ticket',)
```

## Limits worth knowing

- `log | any_function` calls the function, so `log | len` works. Two plain functions cannot be joined
  without a log or a piece in front.
- Options are always named. `top_variants(3)` raises an error that shows the right call, `top_variants(k=3)`.
- For a dataframe, start with `ia.as_log(frame, ...)`.
- Define pieces at the top level of a module if you want to run them in several processes.
- An option such as a salt can be marked as sensitive; it is then printed as `***`. The
  [architecture notes](../dev/architecture.md) show how.
