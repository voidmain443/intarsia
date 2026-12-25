# Analyzing a log

`intarsia.stats` answers questions about an event log, `intarsia.org` about the people behind it.
Every function is a *piece*: call it on a log, or leave the log out to get a step for a
pipeline. Tables come back as `ia.Table`, which converts with `.to_pandas()`,
`.to_polars()` or `.to_arrow()`. Durations are always numbers of seconds; a printed table
shows them as `3h`, and shares as percentages.

```python
>>> import intarsia as ia
>>> log = ia.datasets.request_handling()
>>> log
EventLog(6 cases · 42 events · 8 activities · 2024-03-04 → 2024-03-14)

```

## Funnels and conversion

In a behavior log the user or session is the case and the event name is the activity. A
funnel counts how many cases get through a list of steps in order; other events may happen
in between.

```python
>>> visits = ia.EventLog.from_text(
...     "view cart pay *30, view cart help pay *10, view cart *25, view *35",
...     start="2024-01-01",
...     step="5min",
... )
>>> ia.stats.funnel(visits, steps=["view", "cart", "pay"]).drop("median_from_start")
step  activity  cases  step_conversion  conversion  drop_off  median_from_previous
   1  view        100           100.0%      100.0%         0                    0s
   2  cart         65            65.0%       65.0%        35                    5m
   3  pay          40            61.5%       40.0%        25                    5m
[3 rows × 7 columns]

```

`strict=True` requires the steps to follow each other directly, `within=` sets a conversion
window counted from the first step, and a tuple stands for alternatives:

```python
>>> ia.stats.funnel(visits, steps=["cart", "pay"], strict=True)["cases"]
array([65, 30])
>>> ia.stats.conversion(visits, start="view", goal="pay", within="10min")
0.3
>>> ia.stats.funnel(visits, steps=["view", ("pay", "help")])["cases"]
array([100,  40])

```

A misspelled activity would make a funnel of zeros. Every function that takes activity names
therefore gives an `ia.MissingActivityWarning` for a name the log does not contain, with the
closest known one:

```python
>>> import warnings
>>> with warnings.catch_warnings(record=True) as caught:
...     warnings.simplefilter("always")
...     zeros = ia.stats.funnel(visits, steps=["view", "crat"])
>>> str(caught[0].message)[:85]
"funnel(): activity 'crat' does not occur in this log and is treated as no match. Did "

```

If an activity is absent on purpose, run the call inside `with ia.ignore_missing_activities():`.

Where do the others stop, and how long do the successful ones take?

```python
>>> ia.stats.drop_off(visits, goal="pay")
activity  cases  share
view         35  58.3%
cart         25  41.7%
[2 rows × 3 columns]
>>> import numpy as np
>>> seconds = ia.stats.time_between(visits, source="view", target="pay")
>>> seconds.shape, float(np.nanmean(seconds))
((100,), 675.0)

```

`time_between` and `reaches` return one value per case, in the order of `log.case_ids`, so
they combine with `log.with_case_attr(...)` and `log.filter_cases(...)`.

## Where the time goes

`bottlenecks` ranks the transitions between activities by the time cases spend on them:

```python
>>> slow = ia.stats.bottlenecks(log, k=3)
>>> slow.select("source", "target", "frequency", "share", "median_duration")
source              target              frequency  share  median_duration
check ticket        decide                      5  16.2%          19h 50m
register request    examine casually            3  14.9%           1h 25m
reinitiate request  examine thoroughly          1  14.7%           2d 20h
[3 rows × 5 columns]
>>> slow["median_duration"]
array([ 71400.,   5100., 245700.])

```

The ranking uses the total by default, so a frequent short wait can outrank a rare long
one. `rank="median"` or `rank="mean"` asks what is slowest each time it happens.

One arrow has one duration, in `bottlenecks`, `directly_follows`, `transition_times`, the DFG
and the process map alike. What it covers depends on the log:

- **With start timestamps** it is the time between the two activities, from the completion of
  the first to the start of the second (zero if they overlap). The work itself is the
  service time of an activity, from its start to its completion: `service_times`, ranked by
  `bottlenecks(by="activity")`.
- **Without them** it runs from completion to completion. Nothing in the data separates
  waiting from working, so the whole time since the previous event is attributed to the next
  activity, and `waiting_times`, `service_times` and `sojourn_times` agree.

Load over time comes in buckets without gaps. Timestamps are UTC, so pass your offset to
get local days and hours:

```python
>>> ia.stats.active_cases_over_time(log, every="1w", utc_offset="9h")
time        cases
2024-03-04      6
2024-03-11      2
[2 rows × 2 columns]
>>> ia.stats.weekday_hour_matrix(log, utc_offset="9h").shape
(7, 24)

```

## Variants, rework and flow

```python
>>> ia.stats.variants(ia.datasets.simple("L1"))
variant       cases  share  cumulative_share  length
⟨a, b, c, d⟩      3  50.0%             50.0%       4
⟨a, c, b, d⟩      2  33.3%             83.3%       4
⟨a, e, d⟩         1  16.7%            100.0%       3
[3 rows × 5 columns]
>>> ia.stats.rework(log).select("activity", "cases", "rework_cases", "repetitions").head(2)
activity          cases  rework_cases  repetitions
check ticket          6             2            3
decide                6             2            3
[2 rows × 4 columns]

```

- `variants(k=10)` lists only the ten most frequent variants.
- `directly_follows` and `eventually_follows` list pairs of activities; `temporal_profile`
  gives the mean and spread of the time between any two of them.
- `case_table` has one row per case with its attributes, ready for a regression.
- `transition_times` lists every single transition, for looking at distributions.

## People

`intarsia.org` needs a resource column.

```python
>>> ia.org.handover_of_work(log).head(2)
source  target  frequency  share  cases
Hana    Dami            6  18.2%      6
Sora    Hana            5  15.2%      4
[2 rows × 5 columns]
>>> roles = ia.org.roles(log)
>>> roles.filter(roles["role"] == 4)
role  resource  events  main_activity
   4  Mina           4  register request
   4  Yuri           2  register request
[2 rows × 4 columns]

```

See also `working_together`, `resource_activity_matrix`, `resource_summary` and
`resource_workload`.

## Your own statistics

`intarsia.stats.toolkit` holds the vectorized building blocks these functions are made of: event
masks, case bounds, waiting times in nanoseconds, matching of ordered steps.

## Next

- [Charts](charts.md) draws most of these tables directly.
- [Experiments](experiments.md) tells you whether a difference is more than chance.
- API: [intarsia.stats](../api/stats.md), [intarsia.org](../api/org.md).
