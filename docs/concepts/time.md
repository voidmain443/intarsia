# Time and durations

Three rules hold everywhere.

**Durations are seconds**, as plain floats. No unit has to be guessed and arrays can be used in
any computation. `humanize_duration` makes them readable:

```python
import intarsia as ia

log = ia.datasets.order_to_cash()
median = ia.stats.duration_quantiles(log, q=[0.5])["duration"][0]
float(median), ia.humanize_duration(median)
```

```output
(579199.414966811, '6d 17h')
```

**Where you give a duration, text works too**, and so do numbers of seconds and `timedelta`
objects:

```python
import datetime as dt

print(
    [ia.parse_duration(value) for value in ("90s", "30min", "2h", "1d 12h", dt.timedelta(hours=1))]
)
log | ia.filters.case_duration(max="7d")
```

```output
[90.0, 1800.0, 7200.0, 129600.0, 3600.0]
EventLog(520 cases · 3,344 events · 8 activities · 2025-01-06 → 2025-02-04)
```

**Timestamps are UTC.** Input with a time zone is converted; input without one is taken as it
is. Functions that depend on the local day or hour take an offset, for example for Seoul:

```python
seoul = ia.stats.weekday_hour_matrix(log, utc_offset="9h")
seoul.shape
```

```output
(7, 24)
```

## Waiting or working?

With one timestamp per event, the time between two events is all there is: it contains the wait
and the work. If your data also says when work *started*, give it the role `start_timestamp`
and the two can be told apart.

```python
log.roles.start_timestamp
```

```output
'start_timestamp'
```

```python
work = ia.stats.service_times(log)
wait = ia.stats.waiting_times(log)
pick = list(work["activity"]).index("pick items")
(
    ia.humanize_duration(work["median_duration"][pick]),
    ia.humanize_duration(wait["median_duration"][list(wait["activity"]).index("pick items")]),
)
```

```output
('23m 3s', '2h 16m')
```

Case duration runs from the first to the last completion timestamp.

## Range

Timestamps have nanosecond precision and cover the years 1677 to 2262. A value outside, almost
always an epoch number with the wrong unit, is an error and not a wrong date:

```python
try:
    ia.to_datetime64([1706695200000], unit="s")
except ia.SchemaError as error:
    print(error)
```

```output
epoch timestamp 1706695200000 (row 0) with unit='s' is outside the range datetime64[ns] can represent (1677-09-21 to 2262-04-11). With unit='ms' the value would mean 2024-01-31T10:00:00; if that is the intended time, the numbers are counted in 'ms': pass unit='ms'.
```
