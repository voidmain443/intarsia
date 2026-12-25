# Which discovery algorithm?

*Compare algorithms and settings with a parameter grid and conformance metrics.*

**Process discovery** builds a model from a log. There are several algorithms with several
settings, and on a noisy log they disagree. This tutorial compares them on a log whose true process
is known, so there is a right answer.

## The task

We take the purchasing process, whose true model is a process tree, and damage the log a little:
2% of neighboring events are swapped and 1% are lost, as in a system with sloppy timestamps.

```python
import intarsia as ia

true_model = ia.datasets.process("purchase_to_pay").flow
clean = ia.datasets.purchase_to_pay()
log = ia.simulate.add_noise(clean, swap=0.02, drop=0.01, seed=1)
clean.variants().n_rows, log.variants().n_rows
```

```output
(9, 62)
```

That little noise multiplies the number of variants, the distinct sequences of activities.

## What makes a model good?

- **Fitness**: can the model replay the log? 1 means every case fits.
- **Precision**: does the model allow only what the log shows? A model that allows everything has
  perfect fitness and is useless.
- **Simplicity**: is it easy to read?

The **F-score** combines fitness and precision. `ia.conform.quality` computes all of them from
*alignments*, the exact comparison of a case with a model.

## Four algorithms

```python
candidates = {
    "directly-follows graph": ia.discover.dfg(log),
    "alpha": ia.discover.alpha(log),
    "heuristics (0.9)": ia.discover.heuristics(log, dependency_threshold=0.9),
    "inductive": ia.discover.inductive(log),
}
rows = [
    {
        "algorithm": name,
        **ia.conform.quality(log, model=model).row(0),
        "sound": bool(ia.conform.soundness(model)),
    }
    for name, model in candidates.items()
]
ia.Table.from_records(rows).select(
    "algorithm", "fitness", "precision", "f_score", "simplicity", "sound"
)
```

```output
algorithm                fitness  precision   f_score  simplicity  sound
directly-follows graph         1   0.649847  0.787767    0.553719  True
alpha                   0.616873    0.49273  0.547857    0.888889  False
heuristics (0.9)        0.963622   0.695746  0.808062     0.51145  False
inductive                      1   0.479714  0.648387    0.590361  True
[4 rows × 6 columns]
```

Nobody wins. The graph and the inductive miner fit everything, noise included, and pay with
precision. Alpha is a textbook algorithm that assumes a perfect log. The heuristics net has the
best F-score but is not **sound**: some runs of the model get stuck.

The inductive miner has a setting for exactly this problem.

## A parameter grid

`noise` tells the inductive miner to ignore rare behavior. How much is right? An `Experiment` runs a
pipeline for every value and applies the metrics to each result. The conformance
measures can be used directly, and so can any function of your own.

```python
from intarsia.experiment import Experiment

grid = Experiment(
    ia.discover.inductive(),
    logs={"noisy": log, "clean": clean},
    params={"inductive.noise": [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]},
    metrics=[ia.conform.fitness, ia.conform.precision, ia.conform.simplicity],
)
run = grid.run()
table = run.table()
noisy = table.filter(table["log"] == "noisy")
noisy.select("inductive.noise", "fitness", "precision", "simplicity")
```

```output
inductive.noise   fitness  precision  simplicity
              0         1   0.479714    0.590361
           0.05   0.97075   0.999667    0.833333
            0.1   0.97075   0.999667    0.833333
            0.2  0.952528   0.999668    0.833333
            0.3  0.901445          1    0.894737
            0.4  0.845717          1           1
            0.5  0.845717          1           1
[7 rows × 4 columns]
```

```python
scores = [
    {"noise threshold": row["inductive.noise"], "measure": name, "score": row[name]}
    for row in noisy.rows()
    for name in ("fitness", "precision", "simplicity")
]
ia.plot.metric_chart(
    ia.Table.from_records(scores), metric="score", x="noise threshold", by="measure"
)
```

![Scores by noise threshold](../assets/tutorials/discovery-grid.png)

A small threshold removes most of the damage: precision jumps and fitness hardly drops. From there
on, more filtering only throws away real behavior.

## The right answer

Around 0.1 the model is precise, simple and fits almost everything. Is it the true process?

```python
best = ia.discover.inductive(log, noise=0.1)
ia.plot.process_tree(best)
```

![The discovered process tree](../assets/tutorials/discovery-tree.svg)

```python
shape = ia.convert.reduce_tree(sort=True)
(best | shape) == (true_model | shape)
```

```output
True
```

It is, exactly, from a damaged log. (`reduce_tree(sort=True)` brings both trees into the same normal
form, because the order of the branches of a choice has no meaning.)

As a Petri net, the notation most papers use:

```python
ia.plot.petri_net(ia.convert.to_petri(best), direction="TB")
```

![The same model as a Petri net](../assets/tutorials/discovery-net.svg)

## What to take with you

- Never judge a model by fitness alone.
- Look at a *range* of settings. A plateau is trustworthy; a peak at a single value is luck.
- On your own log there is no right answer to look up. You can still damage a synthetic log that
  resembles yours, as we did here, and see which setting recovers the process.

:::{note}
Alignments are exact and can be slow: a model with many optional parallel branches takes tens of
milliseconds per variant. A variant that needs more than `max_states` search states (50,000 by
default) stops the run with a `SearchBudgetError`, which says how far it came and what to try. It never
returns an approximation silently. The default heuristics net of this log is such a case.
`ia.conform.fitness(log, model=net, method="token_replay")` is the fast, approximate alternative.
:::

## Next

- [Discovering a process model](../guide/discovery.md) and
  [Checking conformance](../guide/conformance.md) describe every option.
- [Experiments](../guide/experiments.md#run-many-variants): repeats, bootstrap, parallel runs and
  caching.
