# Predicting what happens next

`intarsia.predict` answers questions about cases that are still running: what happens next, how
long will it take, will it end well. It turns a log into the right matrix without leaking the
future, and it ships baselines that need nothing but NumPy.

The examples use orders of which most `gold` customers pay and most `free` customers do not:

```python
>>> import numpy as np
>>> import intarsia as ia
>>> rng = ia.as_rng(7)
>>> traces, tiers = [], []
>>> for _ in range(1000):
...     tier = "gold" if rng.random() < 0.5 else "free"
...     pays = rng.random() < (0.9 if tier == "gold" else 0.2)
...     checks = ["check"] * int(rng.integers(1, 4))
...     traces.append(["create", *checks, "pay" if pays else "cancel"])
...     tiers.append(tier)
>>> log = ia.EventLog.from_traces(
...     traces, start="2024-01-01", step="2h", case_step="1h", case_attributes={"tier": tiers}
... )
>>> log
EventLog(1,000 cases · 4,049 events · 4 activities · 2024-01-01 → 2024-02-11)

```

## Is it worth it? One call

`benchmark` trains on the past, tests on later cases and compares models with trivial
baselines. A model that does not beat `BaseRate()` or `MeanBaseline()` has learned nothing.

```python
>>> won = ia.predict.outcome(reaches="pay")
>>> table = ia.predict.benchmark(log, task=won, case_attributes=["tier"])
>>> table.select("model", "accuracy", "auc").sort("auc", descending=True).head(1)["model"]
array(['LogisticRegression()'], dtype='<U24')
>>> table.columns
('model', 'encoding', 'n', 'accuracy', 'log_loss', 'brier', 'auc')

```

Models with an encoding see at most 50,000 training prefixes, drawn at random; that keeps a log
of a million events in the range of seconds. `max_train_prefixes=None` uses all of them, and the
table says what was done:

```python
>>> table.meta["train_prefixes"], table.meta["encoded_train_prefixes"]
(2763, 2763)
>>> sampled = ia.predict.benchmark(log, task=won, max_train_prefixes=1000)
>>> print(sampled.meta["note"])
Models with an encoding were trained on a random sample of 1,000 of 2,763 training prefixes (max_train_prefixes=1000); all other models on every prefix.

```

Nothing is printed while it runs. To follow a long run, turn on the log messages:
`logging.basicConfig()` and `logging.getLogger("intarsia.predict").setLevel("INFO")`.

The other tasks are `"next_activity"`, `"remaining_time"`, `"remaining_events"` and
`"time_to_next_event"`. A misspelled activity in `outcome` gives an `ia.MissingActivityWarning`.

## Prefixes

A prediction is made at a moment, when only the first events of a case are known: a *prefix*.
Everywhere in this package a plain log stands for all prefixes of its cases. Row `i` of a
matrix, a label array or a prediction belongs to the prefix that ends with event `i`.

`prefixes` builds an explicit prefix log when you want to see or choose them:

```python
>>> small = ia.EventLog.from_text("abc, xy", start="2024-01-01", step="1min")
>>> chosen = ia.predict.prefixes(small, min_length=2)
>>> chosen.to_traces()
[('a', 'b'), ('a', 'b', 'c'), ('x', 'y')]
>>> chosen.case_attr("original_case"), chosen.case_attr("prefix_length")
(array([0, 0, 1]), array([2, 3, 2]))

```

## Targets

A prefix log does not contain the answer, so label functions take the original log. Pass the
prefix log as an option to get labels for exactly its cases.

```python
>>> ia.predict.remaining_time(small)
array([120.,  60.,   0.,  60.,   0.])
>>> ia.predict.remaining_time(small, prefixes=chosen)
array([60.,  0.,  0.])
>>> ia.predict.next_activity(small, end="END")
array(['b', 'c', 'END', 'y', 'END'], dtype=object)

```

`outcome` takes one of `reaches=`, `ends_with=`, `longer_than=` or `predicate=`, a function of
the complete trace. Once an order is paid, "will it be paid?" is no longer a prediction;
`decided="mask"` removes such prefixes, and `benchmark` does so by default.

```python
>>> ia.predict.outcome(small, reaches="b", decided="mask")
array([True, None, None, False, False], dtype=object)

```

Models skip prefixes whose label is `None` or `nan`.

## Splitting by time

Cases overlap. If a training case is still running when the test period starts, its later
events come from the future. `temporal_split` cuts it there and marks it as censored, and the
label functions then give no answer that lies beyond the cut.

```python
>>> train, test = ia.predict.temporal_split(log, test=0.25)
>>> train.n_cases, test.n_cases, int(train.case_attr("case_censored").sum())
(750, 250, 4)
>>> bool(train.timestamps.max() <= test.timestamps.min())
True

```

`overlap="drop"` removes the overlapping cases and `overlap="keep"` accepts the leak.
`temporal_folds` repeats the split along the log. For splits by case that ignore time, use
`ia.experiment.train_test_split` and `ia.experiment.kfold`.

## Matrices for any library

`encode` returns `Features`: the matrix `X`, the feature `names`, and for each row the case
and the prefix length. `features.table()` puts them into one table. Apply the *fitted* encoder
to the test data to get the same columns.

```python
>>> features = ia.predict.encode(train, method="last_state", k=2)
>>> features
Features(3,034 prefixes × 8 features · LastState(k=2))
>>> features.names[:3]
('activity[-1]=cancel', 'activity[-1]=check', 'activity[-1]=create')
>>> ia.predict.encode(test, encoder=features.encoder).X.shape
(1005, 8)

```

| Method | Encoder | What a row holds |
|---|---|---|
| `"last_state"` | `LastState(k=1)` | the last `k` activities, one-hot |
| `"bag"` | `Bag()` | how often each activity occurred |
| `"ngrams"` | `NGrams(n=2)` | how often each run of `n` activities occurred |
| `"aggregate"` | `Aggregate()` | counts, times, statistics of event attributes |
| `"index"` | `IndexBased(length=None)` | what happened at each position |
| `"sequence"` | `Sequence(length=None)` | an integer tensor for sequence models |

Encoders combine with `+`. Labels that did not occur in training are all zeros by default;
`unknown="indicator"` gives them a column and `unknown="error"` refuses them.

```python
>>> encoder = ia.predict.LastState() + ia.predict.CaseAttributes("tier")
>>> encoder.fit(train).names[-2:]
('tier=free', 'tier=gold')

```

A row never depends on later events. What no library can check is whether a *column* tells
the future. Therefore event columns (`Aggregate(numeric=..., categorical=...)`) and case
attributes are used only when you name them. Name only what is known at that moment: not a
final status, and not the `remaining` column of `ia.prep.enrich`.

To train a model of your own:

```python
>>> X = features.X
>>> y = ia.predict.remaining_time(train)
>>> known = ~np.isnan(y)
>>> weights, *_ = np.linalg.lstsq(X[known], y[known], rcond=None)

```

## Models

`fit` returns a fitted copy and leaves the model unchanged.

```python
>>> model = ia.predict.Markov(order=2).fit(train)
>>> model.classes
array(['cancel', 'check', 'pay', '■'], dtype='<U6')
>>> model.predict_proba(ia.EventLog.from_traces([["create"]])).round(2)
array([[0., 1., 0., 0.]])

```

| Task | Baselines | Models |
|---|---|---|
| classes | `BaseRate` | `Markov`, `LogisticRegression`, `NearestPrefixes` |
| numbers | `MeanBaseline` | `TransitionSystem`, `Ridge` |

The second argument of `fit` is the target: a label function without its log, or an array.

```python
>>> logistic = ia.predict.LogisticRegression(encoder).fit(
...     train, ia.predict.outcome(reaches="pay", decided="mask")
... )
>>> ia.predict.score(test, model=logistic, metric="auc", max_length=1) > 0.8
True

```

`Estimator` wraps any object with `fit(X, y)` and `predict(X)`, for example
`ia.predict.Estimator(RandomForestClassifier(random_state=0), "aggregate")`, so that it can
take part in `evaluate` and `benchmark`.

## How early is it good enough?

`evaluate` reports metrics per prefix length, per share of the case that has passed
(`by="earliness"`), or as one row (`by="overall"`).

```python
>>> remaining = ia.predict.TransitionSystem(state="sequence").fit(train)
>>> ia.predict.evaluate(test, model=remaining).columns
('prefix_length', 'n', 'mae', 'rmse', 'nmae')
>>> ia.predict.evaluate(test, model=remaining, by="earliness", bins=4)["progress"]
array([0.25, 0.5 , 0.75, 1.  ])

```

Errors of a duration are stored in seconds and print as durations:

```python
>>> average = ia.predict.MeanBaseline().fit(train)
>>> ia.predict.evaluate(test, model=average, by="overall")
    n     mae    rmse      nmae
1,005  2h 11m  2h 32m  0.361093
[1 row × 4 columns]

```

Long prefixes exist only for long cases, so the rows of different lengths describe different
cases. The last prefix of a case is the complete case, although the model is not told so; limit
the comparison with `max_length` if only early predictions matter to you. `nmae` is the mean absolute error divided by the mean case duration.

## Sweeping settings

Models and encoders are plain values with `get_params` and `with_params`, and
`ia.predict.fit` is a pipeline step, so the experiment runner can vary them:

```python
>>> experiment = ia.experiment.Experiment(
...     ia.predict.fit(model=ia.predict.Markov()),
...     logs=train,
...     params={"fit.model": [ia.predict.Markov(order=k) for k in (0, 1, 2)]},
...     metrics={"accuracy": lambda model: ia.predict.score(test, model=model)},
... )
>>> experiment.run().table()["fit.model"].tolist()
['Markov(order=0)', 'Markov()', 'Markov(order=2)']

```

## Next

- [A baseline for predictive monitoring](../tutorials/prediction.md) compares models with the best possible one.
- API: [intarsia.predict](../api/predict.md).
