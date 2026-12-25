# Seeds and determinism

The same input gives the same output, today and tomorrow, for tables as well as for pictures.

Functions that use randomness take a `seed`. With one, the result is reproducible; without one,
it differs from run to run.

```python
import intarsia as ia

log = ia.datasets.web_shop()
one = ia.filters.sample(log, n=100, seed=7)
two = ia.filters.sample(log, n=100, seed=7)
one == two
```

```output
True
```

A seed is a whole number or a NumPy `Generator`. No function touches NumPy's global random
state, so intarsia neither disturbs your other code nor is disturbed by it.

## Datasets are generated, and stable

The larger built-in logs are simulated when you ask for them. Their default seed is fixed, so
everybody sees the same data; another `seed` gives a fresh sample of the same process.

```python
ia.datasets.web_shop() == log, ia.datasets.web_shop(seed=1) == log
```

```output
(True, False)
```

## Fingerprints

`log.fingerprint()` is a short hash of the content. Equal logs have equal fingerprints, in every
session, so it can label results or serve as a cache key.

```python
log.fingerprint() == ia.datasets.web_shop().fingerprint()
```

```output
True
```

## Results that state their seed

An [A/B test](../guide/experiments.md) without a seed picks one and writes it down. Repeat the
call with `seed=result.seed` to get the same numbers:

```python
from intarsia.experiment import duration

arms = ia.datasets.ab_test_example(n_cases=2000)
first = ia.experiment.ab_test(arms, metrics=duration(stat="median"))
again = ia.experiment.ab_test(arms, metrics=duration(stat="median"), seed=first.seed)
first.table().equals(again.table())
```

```output
True
```
