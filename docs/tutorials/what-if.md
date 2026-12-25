# What if?

*Learn a simulator from a log, change one thing, and compare.*

A log shows how the process ran. A manager asks how it *would* run: with fewer document requests,
with faster appraisals, with quicker customers. This tutorial builds a **simulation twin** of a
loan process, asks it three such questions, and then does what real life never allows: it looks up
whether the answers were right.

```python
import intarsia as ia
from intarsia import simulate as sim

log = ia.datasets.loan_application(n_cases=2000)
ia.plot.process_map(log, metric="median_duration", legend=False)
```

![The loan process](../assets/tutorials/whatif-map.svg)

## Fit the twin

`fit` learns the control flow, the probabilities, the durations, the waiting times, the arrivals
and the case attributes. `flow="tree"` describes the flow with a discovered process tree, which
handles the two checks that run in parallel.

```python
twin = sim.fit(log, flow="tree")
twin.choices().select("branch", "probability")
```

```output
branch                                                probability
redo 'request documents'                              25.9%
(exit)                                                74.1%
->('make offer', X('accept offer', 'decline offer'))  73.9%
'reject application'                                  26.1%
'accept offer'                                        79.0%
'decline offer'                                       21.0%
[6 rows × 2 columns]
```

## Does it look like the original?

Never ask a simulator questions before you have tested it on what you know. `evaluate` compares a
simulated log with the real one, from 0 (indistinguishable) to 1 (nothing in common). A twin starts
where its log started, so the calendar matches:

```python
copy = twin.generate(n_cases=2000, seed=1)
sim.evaluate(log, copy).select("metric", "distance")
```

```output
metric              distance
variants               0.028
directly_follows   0.0061578
activities        0.00488219
case_length           0.0075
case_duration          0.029
interarrival        0.034017
arrival_hour           0.041
arrival_weekday        0.022
[8 rows × 2 columns]
```

These are small distances, and the picture agrees:

```python
ia.plot.compare_distributions(
    log.case_durations(),
    copy.case_durations(),
    labels=("log", "twin"),
    unit="duration",
    title="Case duration, observed and simulated",
)
```

![Observed and simulated durations](../assets/tutorials/whatif-check.png)

## Ask three questions

Each scenario changes one thing. `scenarios` runs all of them with the *same* cases and the same
random numbers, so that a difference comes from the change and not from luck.

```python
ideas = {
    "fewer document requests": {"probabilities": {"request documents": 0.10}},
    "appraisal in half the time": {"scale_waits": {"appraise collateral": 0.5}},
    "customers answer sooner": {"scale_waits": {"accept offer": 0.5, "decline offer": 0.5}},
}
worlds = sim.scenarios(twin, ideas, n_cases=5000, start="2025-01-06", seed=1)


def change(logs):
    before = logs["baseline"].case_durations().mean()
    return {name: logs[name].case_durations().mean() / before - 1 for name in ideas}


predicted = change(worlds)
for name, value in predicted.items():
    print(f"{name:<28} {value:+.1%} mean duration")
```

```output
fewer document requests      -10.5% mean duration
appraisal in half the time   -13.4% mean duration
customers answer sooner      -21.3% mean duration
```

The surprise is the last line. The largest lever is not in the bank at all but with the customer,
who takes days to answer an offer. A reminder may be worth more than another analyst.

The distribution says more than the mean:

```python
ia.plot.compare_distributions(
    worlds["baseline"].case_durations(),
    worlds["customers answer sooner"].case_durations(),
    labels=("as it is", "customers answer sooner"),
    unit="duration",
)
```

![Duration in the best scenario](../assets/tutorials/whatif-best.png)

A single question needs no dictionary. A twin has a method for each kind of change, and they take the
name of the activity:

```python
faster = twin.with_wait("appraise collateral", scale=0.5)
sooner = twin.with_wait("accept offer", shift="-1d")
rarer = twin.with_probability("request documents", 0.10)
logs = [version.generate(n_cases=2000, seed=1) for version in (twin, faster, sooner, rarer)]
[ia.humanize_duration(log.case_durations().mean()) for log in logs]
```

```output
['5d 22h', '5d 3h', '5d 9h', '5d 7h']
```

## Was the twin right?

The log came from a process that we know. We can apply the same three ideas to the real thing:

```python
truth = ia.datasets.process("loan_application")
actual = change(sim.scenarios(truth, ideas, n_cases=5000, start="2025-01-06", seed=1))
for name in ideas:
    print(f"{name:<28} predicted {predicted[name]:+.1%}, actual {actual[name]:+.1%}")
```

```output
fewer document requests      predicted -10.5%, actual -10.7%
appraisal in half the time   predicted -13.4%, actual -11.2%
customers answer sooner      predicted -21.3%, actual -21.5%
```

The twin got the ranking right and the size of the effects nearly so, from the log alone.

## Where a twin goes wrong

The twin repeats the waiting times it has seen. It does not know *why* people waited. In this bank
they wait partly because four analysts share the work, so the twin cannot answer "what if one
analyst leaves?". The true process can:

```python
staff = sim.scenarios(
    truth,
    {"three analysts": {"resources": {"analyst": 3}}},
    n_cases=2000,
    start="2025-01-06",
    seed=1,
)
for name, world in staff.items():
    print(f"{name:<15} {ia.humanize_duration(world.case_durations().mean())}")
```

```output
baseline        5d 21h
three analysts  8d 4h
```

For questions about capacity, describe the process yourself, with `resources`, `performed_by` and
`calendar`, and use the log to check it with `evaluate`. The rule stays the same: trust a simulator
only for changes that act through something it models.

## Next

- [A virtual A/B test](ab-test.md): when the change can be tried on real customers.
- [Experiments](../guide/experiments.md): test the difference between two worlds.
