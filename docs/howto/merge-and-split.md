# Merge and split logs

**Split by an attribute** of the cases. The result is an ordinary dictionary:

```python
import intarsia as ia

log = ia.datasets.order_to_cash()
regions = log.split_by("region")
{name: part.n_cases for name, part in regions.items()}
```

```output
{'north': 378, 'south': 364, 'west': 258}
```

**Merge** with `concat`. Two systems often use the same case numbers for different things; `keys`
keeps them apart and remembers where each case came from:

```python
first = ia.EventLog.from_text("abc*3")
second = ia.EventLog.from_text("abc*2, ac")
both = ia.concat([first, second], keys=["2025", "2026"], key_name="year")
both.case_ids.tolist(), both.case_attr("year").tolist()
```

```output
(['2025/0', '2025/1', '2025/2', '2026/0', '2026/1', '2026/2'], ['2025', '2025', '2025', '2026', '2026', '2026'])
```

**Split by time**: the filter has a half-open period, so nothing is counted twice. `mode="started"`
keeps cases whole:

```python
january = log | ia.filters.time_range(end="2025-02-01", mode="started")
later = log | ia.filters.time_range(start="2025-02-01", mode="started")
january.n_cases + later.n_cases == log.n_cases
```

```output
True
```

**Split at random**, for training and test or for a dry run:

```python
from intarsia.experiment import train_test_split

train, test = train_test_split(log, test=0.2, seed=1)
train.n_cases, test.n_cases
```

```output
(800, 200)
```

To predict the future, split by time instead: `ia.predict.temporal_split`
([why](../guide/prediction.md#splitting-by-time)).

**Change what a case is**: `ia.prep.recase(by="customer")` regroups the same events, and
`ia.prep.sessionize(gap="30min")` cuts long histories into sessions
([more](../guide/preparation.md)).
