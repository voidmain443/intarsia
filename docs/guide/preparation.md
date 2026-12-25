# Preparing a log

`intarsia.prep` covers the preparation steps that need to know what a case and an activity
are. General cleaning belongs in your dataframe library.

## From events to sessions

Behavior logs usually arrive per user. `sessionize` splits them wherever nothing happens
for longer than `gap`; the user stays available as a case attribute.

```python
>>> import intarsia as ia
>>> clicks = ia.EventLog.from_records(
...     [
...         ("mina", "view", "2024-01-01 09:00"),
...         ("mina", "view", "2024-01-01 09:01"),
...         ("mina", "buy", "2024-01-01 09:10"),
...         ("mina", "view", "2024-01-03 20:00"),
...         ("jun", "view", "2024-01-02 12:00"),
...     ],
...     columns=["user_id", "event", "ts"],
... )
>>> sessions = clicks | ia.prep.sessionize(gap="30min") | ia.prep.collapse_repeats()
>>> dict(zip(sessions.case_ids.tolist(), sessions.to_traces()))
{'jun/1': ('view',), 'mina/1': ('view', 'buy'), 'mina/2': ('view',)}
>>> ia.stats.conversion(sessions, start="view", goal="buy")
0.3333333333333333

```

`recase` regroups the same events by any other columns, for example per person:

```python
>>> log = ia.datasets.request_handling()
>>> (log | ia.prep.recase(by="resource")).case_lengths
array([ 6, 12,  6,  4,  9,  3,  2])

```

## From rows to intervals

Some systems write one row when work starts and one when it completes. `merge_lifecycle`
pairs them, and the statistics can then tell working from waiting.

```python
>>> rows = ia.EventLog.from_records(
...     [
...         (1, "pick", "start", "2024-01-01 09:00"),
...         (1, "pick", "complete", "2024-01-01 09:20"),
...         (1, "pack", "start", "2024-01-01 10:00"),
...         (1, "pack", "complete", "2024-01-01 10:05"),
...     ],
...     columns=["case_id", "activity", "lifecycle", "timestamp"],
... )
>>> intervals = rows | ia.prep.merge_lifecycle()
>>> ia.stats.service_times(intervals).select("activity", "total_duration")
activity  total_duration
pick                 20m
pack                  5m
[2 rows × 2 columns]

```

## Simpler labels

`relabel` renames activities. Mapping several labels to one raises the level of
abstraction; regular expressions tame page addresses.

```python
>>> pages = ia.EventLog.from_text("/item/1 /item/27 /cart, /item/3 /help")
>>> tidy = ia.prep.relabel(pages, mapping={r"^/item/\d+$": "item", "^/cart$": "cart"}, regex=True)
>>> tidy.to_traces()
[('item', 'item', 'cart'), ('item', '/help')]

```

## Columns for plots and statistics

`enrich` adds each event's position, elapsed and remaining time, and neighbours.
`add_start_end` adds one artificial first and last event to every case.

`enrich` describes finished cases in retrospect; its columns are not features for
prediction. `remaining` and `next_activity` look ahead by definition. `elapsed` counts from
the earliest start timestamp of the whole case, which may belong to an event that is only
recorded later. `position`, `since_previous` and `previous_activity` use the past only.
For predictive models use `intarsia.predict`, which computes its own features from what is
known at each event.

```python
>>> rich = ia.prep.enrich(log, features=["elapsed", "next_activity"])
>>> rich.trace(0)["next_activity"].tolist()
['examine casually', 'check ticket', 'decide', 'pay compensation', None]
>>> ia.prep.add_start_end(ia.datasets.simple("L1")).to_traces()[-1]
('START', 'a', 'e', 'd', 'END')

```

## Sharing a customer log

`pseudonymize` replaces case ids, resources or other columns by keyed hashes. Equal values
stay equal, so every analysis still works.

```python
>>> shared = ia.prep.pseudonymize(log, salt="a long random secret", columns=["case_id", "resource"])
>>> shared.n_cases, "Hana" in shared.resources
(6, False)

```

Keep the salt secret. Printed pieces and pipelines show it as `***`, but plain
`get_params()` and pickled pipelines contain the real value; use `get_params(redact=True)`
to log parameters. This is pseudonymization, not anonymization. Timestamps, rare
activity sequences and columns you leave in place can still identify people.

## Next

- [Filtering a log](filtering.md): keep the cases and events that matter.
- API: [intarsia.prep](../api/prep.md).
