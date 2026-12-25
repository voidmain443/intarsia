# Filtering a log

Every piece in `intarsia.filters` takes an event log and returns a smaller one. Filters never
add or change events, and they chain with `|`.

```python
>>> import intarsia as ia
>>> from intarsia import filters as f
>>> log = ia.datasets.request_handling()
>>> log | f.contains(activity="reinitiate request") | f.prefix(n=4) | ia.stats.end_activities()
activity  cases   share
decide        2  100.0%
[1 row × 3 columns]

```

Without a log you get a reusable pipeline whose parameters can be inspected and varied:

```python
>>> focus = f.case_duration(max="4d") | f.top_variants(k=1)
>>> focus.get_params()
{'case_duration.max': '4d', 'top_variants.k': 1}
>>> (log | focus).case_ids
array([1, 6])
>>> (log | focus.with_params(k=2)).n_cases
3

```

## Case level or event level

A *case-level* filter keeps or removes whole cases. An *event-level* filter removes single
events, and with them the cases that become empty. This matters: removing events changes
which activities follow each other.

| Level | Filters |
|---|---|
| case | `top_variants`, `variant_coverage`, `variants`, `case_length`, `case_duration`, `outlier_cases`, `start_activities`, `end_activities`, `contains`, `excludes`, `sample` |
| event | `activities`, `rare_activities`, `prefix`, `suffix`, `until`, `since`, `between` |
| either | `where`, `attribute`, `time_range` |

## Patterns

`contains` and its complement `excludes` look for an activity, for activities that follow
each other `directly`, or for activities that occur `eventually` in the given order:

```python
>>> f.contains(log, directly=["decide", "reinitiate request"]).case_ids
array([3, 5])
>>> f.excludes(log, eventually=["check ticket", "examine casually"]).case_ids
array([1, 4, 6])
>>> f.contains(log, eventually=["register request", "decide"], within="1d 1h").case_ids
array([1])

```

## Attributes and time

`attribute` works at the level where the column is stored; `level="case"` lifts an event
column to whole cases. `time_range` is half-open (`start <= time < end`), so consecutive
periods never overlap.

```python
>>> f.attribute(log, column="tier", keep="gold").n_cases
2
>>> f.attribute(log, column="resource", keep="Teo", level="case").case_ids
array([3, 4, 5])
>>> f.time_range(log, start="2024-03-05", end="2024-03-08", mode="started").case_ids
array([3, 4, 5])

```

## Segments of a case

```python
>>> f.between(log, start="examine thoroughly", end="decide").to_traces()[0]
('examine thoroughly', 'check ticket', 'decide')
>>> f.until(log, activity="decide").case_lengths
array([4, 4, 4, 4, 4, 4])

```

## Anything else

`where` takes any condition. `events=` and `cases=` get the whole log and return a boolean
array, which stays fast on millions of events; `traces=` gets one case at a time.

```python
>>> (log | f.where(events=lambda log: log["cost"] >= 200)).n_events
18
>>> (log | f.where(traces=lambda t: t.attr("channel") == "web" and len(t) > 5)).case_ids
array([3])

```

## Names that do not occur

An activity that does not occur in the log matches nothing. That is usually a misspelling, so
the filter also gives an `ia.MissingActivityWarning` that suggests the closest known name:

```python
>>> import warnings
>>> with warnings.catch_warnings(record=True) as caught:
...     warnings.simplefilter("always")
...     nothing = log | f.contains(activity="decdie")
>>> nothing.n_cases, "Did you mean 'decide'?" in str(caught[0].message)
(0, True)

```

If absence is expected, for example because one pipeline runs on many parts of a log, silence
it with `with ia.ignore_missing_activities():`.

## Next

- [Analyzing a log](analysis.md): what to ask the smaller log.
- [Pieces and pipelines](../concepts/pieces.md): how the `|` works.
- API: [intarsia.filters](../api/filters.md).
