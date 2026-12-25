# Use start and end times

If your data say when work began and when it was finished, intarsia can tell **working** from
**waiting**.

**Two columns**: give the end the role `timestamp` and the beginning `start_timestamp`.

```python
import intarsia as ia

rows = [
    {"case_id": 1, "activity": "pick", "begin": "2026-03-02 09:00", "end": "2026-03-02 09:20"},
    {"case_id": 1, "activity": "pack", "begin": "2026-03-02 10:00", "end": "2026-03-02 10:05"},
]
log = ia.as_log(rows, timestamp="end", start_timestamp="begin")
service = ia.stats.service_times(log)
waiting = ia.stats.waiting_times(log)
print([ia.humanize_duration(s) for s in service["total_duration"]])
print([ia.humanize_duration(s) for s in waiting["total_duration"]])
```

```output
['20m', '5m']
['40m']
```

**Two rows**, one when work starts and one when it completes: pair them first.

```python
rows = [
    {"case_id": 1, "activity": "pick", "state": "begin", "timestamp": "2026-03-02 09:00"},
    {"case_id": 1, "activity": "pick", "state": "done", "timestamp": "2026-03-02 09:20"},
    {"case_id": 1, "activity": "pack", "state": "begin", "timestamp": "2026-03-02 10:00"},
    {"case_id": 1, "activity": "pack", "state": "done", "timestamp": "2026-03-02 10:05"},
]
paired = ia.as_log(rows) | ia.prep.merge_lifecycle(column="state", start="begin", complete="done")
paired.n_events, paired.has_start_timestamps
```

```output
(2, True)
```

**A status history** with "valid from" and "valid to" is a third form; see
[Data in and out](../guide/data-in-out.md#a-status-history).

**See it**: with start times, the timeline shows work as bars and waiting as lines.

```python
log = ia.datasets.loan_application()
ia.plot.timeline_chart(log, cases=[0, 1, 2, 3], x="elapsed")
```

![Work and waiting of four loan applications](../assets/howto/timeline.png)

If a log has only one timestamp per event, nothing can separate the two, and the whole time since the
previous event counts as waiting.
