# The event log and its roles

An `EventLog` is a table with one row per event, plus the knowledge which column means what.

```python
import intarsia as ia

rows = [
    {"ticket": 8, "status": "opened", "changed": "2026-05-04 09:00", "by": "Hana", "plan": "pro"},
    {"ticket": 8, "status": "solved", "changed": "2026-05-04 11:30", "by": "Jun", "plan": "pro"},
    {"ticket": 5, "status": "opened", "changed": "2026-05-04 10:00", "by": "Hana", "plan": "free"},
]
log = ia.as_log(
    rows,
    case="ticket",
    activity="status",
    timestamp="changed",
    resource="by",
    case_attributes=["plan"],
)
log.roles
```

```output
Roles(case='ticket', activity='status', timestamp='changed', start_timestamp=None, resource='by')
```

## Roles

| Role | Meaning | Needed for |
|---|---|---|
| `case` | which events belong together: an order, a ticket, a session | everything |
| `activity` | what happened | everything |
| `timestamp` | when it happened, or was completed | durations, load over time, most charts |
| `start_timestamp` | when the work began | telling work from waiting |
| `resource` | who did it | `intarsia.org`, workload |

A role points to a column. The column keeps **your** name, so nothing needs renaming before or
after:

```python
log["status"].tolist(), log.columns
```

```output
(['opened', 'opened', 'solved'], ('ticket', 'status', 'changed', 'by'))
```

Only case and activity are required. A log without timestamps is a normal log in which the
order of the rows counts. A function that does need time says so:

```python
try:
    ia.stats.bottlenecks(ia.EventLog.from_text("abc, acb"))
except ia.MissingRoleError as error:
    print(error)
```

```output
bottlenecks() needs the 'timestamp' role, but this log has none. Build the log with `timestamp=<column name>`, or assign it with `log.with_roles(timestamp=<column name>)`.
```

## Events and cases

Values that are constant within a case, such as the plan of the customer, belong to the case.
Keeping them as **case attributes** makes splitting and comparing groups simple. There is one
value per case, in the order of `case_ids`.

```python
log.case_ids, log.case_attr("plan")
```

```output
(array([5, 8]), array(['free', 'pro'], dtype='<U4'))
```

`log.lift_to_case("column")` turns an event column into a case attribute later, and
`log.split_by("plan")` gives one log per value.

## Order

Whatever order the rows come in, the log is kept in one canonical order: cases sorted by id,
events inside a case sorted by time, and ties in the order of the input. Two logs with the
same content are equal, wherever they came from:

```python
same = ia.as_log(
    list(reversed(rows)),
    case="ticket",
    activity="status",
    timestamp="changed",
    resource="by",
    case_attributes=["plan"],
)
same == log
```

```output
True
```

## Logs do not change

Every operation returns a new log and leaves the old one as it was. The arrays of a log are
read-only NumPy arrays, so vectorized code can use them without copying:

```python
lengths = log.case_lengths
longer = log.filter_cases(lengths > 1)
longer.n_cases, log.n_cases
```

```output
(1, 2)
```

One case is a `Trace`. Looping over traces is convenient; for millions of events prefer the
arrays (`activity_codes`, `case_index`, `offsets`, described in the
[architecture notes](../dev/architecture.md)).

```python
for trace in log:
    print(trace.case_id, " → ".join(trace.activities))
```

```output
5 opened
8 opened → solved
```
