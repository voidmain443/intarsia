# Work with large logs

Logs are stored in columns, and the statistics, filters and graphs work on whole columns at once. On
a laptop (Apple M3 Max), a log of 600,000 cases and 5 million events took 1.3 seconds for the
directly-follows graph, 0.2 for the variants and less than 0.1 for a filter. Three habits keep it that
way.

**1. Pass columns, not rows.** A dataframe, an Arrow table or a Parquet file is read without a Python
loop. A list of dictionaries is convenient for examples and slow for millions of rows. Read only the
columns you need:

```python
import intarsia as ia

big = ia.datasets.support_tickets(n_cases=20_000)
big.to_pandas().to_parquet("events.parquet")

import polars as pl

lazy = pl.scan_parquet("events.parquet").select("case_id", "activity", "timestamp")
log = ia.as_log(lazy)
log
```

```output
EventLog(20,000 cases · 165,047 events · 9 activities · 2025-01-06 → 2025-06-27)
```

**2. Use arrays in your own code.** Looping over traces calls Python for every case. The arrays of the
log answer most questions without a loop:

```python
import numpy as np

replies = np.bincount(log.case_index[log.labels == "reply to customer"], minlength=log.n_cases)
float(replies.mean())
```

```output
1.2658
```

`ia.filters.where` accepts both styles: `events=` and `cases=` work on arrays, `traces=` on one trace at
a time.

**3. Simplify before you draw.** A picture with a million dots or a thousand arrows has no message.
`dotted_chart(log, sample=2000)` draws a random sample and says so,
`process_map(log, activities=0.5, paths=0.2)` keeps the main paths, and `max_nodes` refuses to draw a
map that nobody could read.

## What is slow

- `discover.inductive` in its default variant looks at the variants of the log. For very large logs with
  many variants, `variant="imd"` works on the directly-follows graph alone, with weaker guarantees
  ([details](../guide/discovery.md#large-logs)).
- `conform.alignments` is an exact search per variant. Check `conform.dfg_conformance` or
  `conform.token_replay` first, or align a sample of the cases.
- An `Experiment` with many configurations: `run(n_jobs=-1)` uses all CPUs and returns the same numbers,
  and `run(cache="some/dir")` keeps results between sessions.
