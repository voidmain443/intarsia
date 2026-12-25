# Work with logs that have no timestamps

Case and activity are enough. The order of the rows is then the order of the events.

```python
import intarsia as ia

rows = [("o1", "order"), ("o2", "order"), ("o1", "pay"), ("o2", "cancel"), ("o1", "ship")]
log = ia.as_log(rows, columns=["case_id", "activity"])
log.to_traces()
```

```output
[('order', 'pay', 'ship'), ('order', 'cancel')]
```

Maps, variants, discovery, conformance checking and funnels work. Whatever needs time raises
`MissingRoleError` and says what is missing.

**A number for the order** instead of a date? Sort by it before you build the log:

```python
import pandas as pd

frame = pd.DataFrame(
    {"case_id": [1, 1, 1], "activity": ["ship", "order", "pay"], "position": [3, 1, 2]}
)
ia.as_log(frame.sort_values("position"), timestamp=None).to_traces()
```

```output
[('order', 'pay', 'ship')]
```

**Only counts per path**, as product analytics tools export them:

```python
paths = {"home > search > buy": 120, "home > leave": 480}
ia.interop.from_paths(paths).n_cases
```

```output
600
```

**To try something that needs time**, invent it. Here every step takes ten minutes and a case starts
every hour:

```python
timed = ia.EventLog.from_traces(log.to_traces(), start="2026-01-01", step="10min", case_step="1h")
[ia.humanize_duration(seconds) for seconds in timed.case_durations()]
```

```output
['20m', '10m']
```
