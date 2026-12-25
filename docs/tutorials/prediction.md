# A baseline for predictive monitoring

*How long will this case still take, and how will it end?*

Prediction on event logs is easy to get wrong: information from the future slips into the
training data, and a complicated model is celebrated that a simple average would have beaten.
This tutorial builds an honest baseline for a loan process. Because the log is simulated, we can
do something that is impossible with real data: compare the model with the best result that *any*
model could reach.

```python
import intarsia as ia

log = ia.datasets.loan_application(n_cases=3000)
log
```

```output
EventLog(3,000 cases · 22,246 events · 10 activities · 2025-01-06 → 2025-10-19)
```

## How long will it still take?

At every event of a running application, we want to know the time until it is closed.
`benchmark` trains on the earlier part of the log, tests on the later part, cuts training cases
off where the test period begins, and always includes trivial baselines.

```python
table = ia.predict.benchmark(log, task="remaining_time")
table.select("model", "encoding", "mae", "nmae")
```

```output
model                               encoding        mae      nmae
MeanBaseline()                                   2d 23h  0.501614
MeanBaseline(by_length=True)                     2d 13h  0.430454
TransitionSystem(state='set')                     2d 8h  0.397169
TransitionSystem(state='multiset')                2d 8h  0.397044
TransitionSystem()                                2d 8h  0.397037
Ridge(nonnegative=True)             LastState()   2d 8h  0.396851
Ridge(nonnegative=True)             Aggregate()   2d 8h  0.397814
[7 rows × 4 columns]
```

`mae` is the mean absolute error, printed as a duration, and `nmae` the same as a share of the average case duration. Look
at the baselines first. Predicting the average for every event gives the first row. Knowing how
many events have happened helps; knowing *which* events (the `TransitionSystem` rows) helps more;
the linear models add nothing beyond that. So the simple model is the one to beat, and to keep.

## When is it good enough?

One average hides that a prediction at the start of a case is much harder than one near the end.
Train the simple model and look at the error by progress:

```python
train, test = ia.predict.temporal_split(log, test=0.2)
model = ia.predict.TransitionSystem().fit(train)
average = ia.predict.MeanBaseline().fit(train)

errors = ia.predict.evaluate(test, model=model, by="earliness", bins=5)
naive = ia.predict.evaluate(test, model=average, by="earliness", bins=5)
errors.select("progress", "n", "mae")
```

```output
progress      n     mae
   20.0%    625   3d 4h
   40.0%    747   3d 1h
   60.0%  1,069  2d 16h
   80.0%    747   2d 6h
  100.0%  1,220   1d 6h
[5 rows × 3 columns]
```

```python
rows = [
    {"progress": row["progress"], "mae": row["mae"], "model": name}
    for name, table in {"always the average": naive, "transition system": errors}.items()
    for row in table.rows()
]
both = ia.Table.from_records(rows, units={"mae": "seconds"})
ia.plot.metric_chart(both, metric="mae", x="progress", by="model")
```

![Prediction error by progress](../assets/tutorials/predict-error.png)

Until more than half of the case is over, the model is hardly better than the average. If somebody
wants a delivery date on the first day, this is the honest answer: the log does not contain it.

## Will it be rejected?

The outcome is a label for the whole case. `outcome` leaves out the prefixes in which the answer
is already visible. We allow the model to see the amount of the loan, which is known from the
start; columns are never used unless you name them, because no library can know whether a column
tells the future.

```python
rejected = ia.predict.outcome(reaches="reject application")
scores = ia.predict.benchmark(
    log, task=rejected, case_attributes=["amount"], encodings=["last_state"], max_length=4
)
scores.select("model", "accuracy", "auc")
```

```output
model                     accuracy       auc
BaseRate()                   77.0%       0.5
BaseRate(by_length=True)     77.0%       0.5
Markov()                     77.0%  0.508867
LogisticRegression()         77.2%  0.637149
[4 rows × 3 columns]
```

Accuracy looks fine, and it is the accuracy of a model that approves everybody. The AUC tells the
truth: the probability that a rejected application gets a higher score than an accepted one, 0.5
for guessing. The logistic regression gets clearly above that, but is it any good?

## The best possible model

In a real project you would now try harder models for a week. Here we can look up the answer.
The process behind the log rejects applications with a probability that depends on the amount:

```python
choices = ia.datasets.process("loan_application").choices()
choices.filter(choices["branch"] == "'reject application'")["probability"][0]
```

```output
by_bins('amount', [20000.0, 60000.0], [0.15, 0.3, 0.5])
```

Up to 20,000 it is 15%, up to 60,000 it is 30%, above that 50%. A model that knew this exactly
would score, on the same test cases:

```python
import numpy as np

amount = test.case_attr("amount")
truth = ia.stats.reaches(test, activity="reject application")
risk = np.array([0.15, 0.30, 0.50])[np.searchsorted([20_000, 60_000], amount, side="right")]

yes, no = risk[truth], risk[~truth]
auc = np.mean((yes[:, None] > no) + 0.5 * (yes[:, None] == no))
print(f"AUC of the true probabilities: {auc:.2f}")
```

```output
AUC of the true probabilities: 0.64
```

The logistic regression is already about as good as knowing the truth. The rest is chance, and no
amount of modeling will predict it. With real data you never see this limit, which is a good
reason to practice on data where you do.

## Next

- [Predicting](../guide/prediction.md): encoders, your own models, scikit-learn, sweeps.
- [What if?](what-if.md): instead of predicting the future of the process, change it.
