# Read timestamps from text or numbers

ISO-8601 text, `datetime` objects and the timestamp types of pandas, polars and Arrow need nothing.
The rest needs one word of explanation.

**Another text format**: give the pattern, as for `strptime`.

```python
import intarsia as ia

events = {
    "case_id": [1, 1, 2],
    "activity": ["order", "pay", "order"],
    "timestamp": ["31.01.2026 10:00", "31.01.2026 10:20", "01.02.2026 09:15"],
}
log = ia.as_log(events, timestamp_format="%d.%m.%Y %H:%M")
print(log.timestamps[0])
```

```output
2026-01-31T10:00:00.000000000
```

**Epoch numbers**: give the unit, `"s"`, `"ms"`, `"us"` or `"ns"`.

```python
events["timestamp"] = [1769853600000, 1769854800000, 1769937300000]
ia.as_log(events, unit="ms") == log
```

```output
True
```

With the wrong unit you get an error that names the right one, not a log from the year 58000.

**Local time**: values without a time zone are kept as they are, values with one are converted to
UTC. If your timestamps are local and you want UTC, attach the zone before you build the log, for
example in pandas:

```python
import pandas as pd

frame = pd.DataFrame(events)
frame["timestamp"] = pd.to_datetime(
    ["2026-01-31 10:00", "2026-01-31 10:20", "2026-02-01 09:15"]
).tz_localize("Asia/Seoul")
print(ia.as_log(frame).timestamps[0])
```

```output
2026-01-31T01:00:00.000000000
```

Charts and statistics by hour or weekday take `utc_offset="9h"` to show such a log in local time.

**Missing values**: an event without a timestamp is an error. `missing="drop"` leaves such events
out.

```python
events["timestamp"] = ["2026-01-31 10:00", None, "2026-02-01 09:15"]
ia.as_log(events, missing="drop").n_events
```

```output
2
```
