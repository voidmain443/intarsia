# Experiments

`intarsia.experiment` answers two kinds of questions. *Is B really different from A, where in
the process, and by how much?* And: *what happens if I run this pipeline in fifty variants?*

## Compare two groups

`ia.datasets.ab_test_example()` is a simulated experiment of an online shop with a new checkout
page. Each visit is a case, and the case attribute `arm` says which page the visitor saw. Because
the data are simulated, the truth is known, and estimate and truth can stand side by side:

```python
>>> import intarsia as ia
>>> from intarsia.experiment import conversion, count, duration, reach, time_between
>>> log = ia.datasets.ab_test_example()
>>> result = ia.experiment.ab_test(
...     log,
...     metrics={
...         "conversion": reach("purchase"),
...         "checkout time": time_between("start checkout", "purchase"),
...         "product views": count("view product"),
...     },
...     seed=0,
... )
>>> result
ABResult(control (n=9,950) vs treatment (n=10,050) · 2 of 3 significant)
>>> result.table().select(
...     "metric", "unit", "control", "treatment", "difference", "ci_low", "ci_high"
... )
metric         unit     control  treatment  difference    ci_low   ci_high
conversion     share      13.1%      16.0%     +2.9 pp   +2.0 pp   +3.9 pp
checkout time  seconds   2m 32s      2m 2s        -29s      -33s      -25s
product views  events     2.518      2.516   -0.001968  -0.05598  +0.05204
[3 rows × 7 columns]
>>> for name, truth in ia.datasets.AB_TEST_EFFECTS.items():
...     print(name, round(truth["difference"], 4))
conversion 0.0272
checkout_time -30.0
>>> print(result.summary())
treatment (10,050 cases) compared with control (9,950 cases): 3 comparisons, alpha = 0.05, Holm correction.
Arm sizes fit the planned split (p = 0.48).
Significant differences:
  - conversion: 13.1% → 16.0% (+2.9 pp, 95% CI +2.0 pp to +3.9 pp; +22.4% relative), p < 0.0001
  - checkout time: 2m 32s → 2m 2s (-29s, 95% CI -33s to -25s; -19.4% relative), p < 0.0001
No significant difference (which does not prove there is none; look at the intervals):
  - product views: 2.518 → 2.516 (-0.001968, 95% CI -0.05598 to +0.05204; -0.1% relative), p = 0.94

```

The data were drawn with seed 0. For 100 other seeds both effects were found every time, and the
intervals contained the truth in 95 and 97 of the 100 runs.

Every row is printed in its own unit, which the column `unit` names; keep that column when you select
some. Differences of shares are in percentage points (pp). The values themselves stay numbers:
`result.table()["control"]` holds seconds and shares from 0 to 1.

In a notebook, `result` shows this line and its table, and `result.plot()` draws the differences
with their intervals.

### What goes in, what comes out

`by="arm"` is the default; any other case attribute works as well. If every arm has its own log,
pass the logs instead: a list (the arms are then called `A`, `B`, ...) or a `{name: log}` mapping.
All functions that compare logs accept the three forms and give the same answer for each:

| Function | Goes in | Comes out |
|---|---|---|
| `ia.experiment.ab_test(logs, metrics=...)` | log with `by=`, list, or mapping; two or more arms | `ABResult`: one row per metric and treatment |
| `compare_logs(a, b, metrics=...)` | exactly two logs | `ABResult`: that of `ia.experiment.ab_test({"A": a, "B": b}, split=None)` |
| `compare_funnel(logs, steps=...)` | as `ab_test` | `ABResult`: one row per step |
| `segment_test(logs, segment=...)` | as `ab_test` | `ABResult`: one row per segment and metric |
| `compare_process(logs)` | as `ab_test`, two arms | `DFG` with the values of both sides and their differences |
| `process_differences(graph)` | the result of `compare_process` | `Table`: one row per step or activity |

**Which arm is the control?** Of several logs, the first one. The arms of a single log have no
order, so there the names decide, in any capitalization:

- an arm called `control`, `ctrl` or `baseline`,
- `A`, if the arms are `A` and `B` (and `C`, ...),
- the first of exactly these pairs: `False` and `True`, `0` and `1`, `off` and `on`, `before` and
  `after`, `old` and `new`.

Any other names raise an error that asks for `control=`, because a wrong guess would turn every
sign around. With arms such as "new page" and "old page", say `control="old page"`.

**Comparisons without random assignment**, such as last year and this year, have no planned split,
so the check of the arm sizes means nothing. `compare_logs` leaves it out; `ab_test` and
`compare_funnel` do with `split=None`. Without random assignment a difference is only a difference,
not proof of a cause.

### The case is the unit of analysis

Every metric is first reduced to **one value per case**. Tests, intervals and resampling
then treat cases as the independent observations, never events. Events of one case depend on
each other: a slow case is slow at every step. Counting its events separately pretends to
have more evidence than there is. In the simulations of our test suite, a t-test on events
"finds" a difference in about half of the experiments without any; the case-level tests stay
at the promised 5%.

For the same reason, make the thing that was randomized the case. If users were assigned to
arms and every user has several sessions, use the user as the case.

### Metrics

| Metric | Per case | Compares |
|---|---|---|
| `duration()`, `case_length()` | seconds, events | means |
| `reach("pay")` | contains the activity? | shares |
| `conversion("cart", "pay", within="1h")` | later reached the goal? | shares among cases with the start |
| `time_to("pay")`, `time_between("cart", "pay")` | seconds, only if it happened | means among those cases |
| `service_time("check")` | seconds the activity takes (needs start timestamps) | means among cases with it |
| `waiting_time("check")` | seconds before the activity begins | means among cases with it |
| `count("check")` | occurrences (rework) | means |
| `follows("a", "b")`, `starts_with("a")`, `ends_with("a")` | yes or no | shares |
| `attribute("amount")`, `attribute("cost", agg="sum")` | a number | means |
| `variants()`, `activities()`, `directly_follows()` | categories | whole distributions |

`.using("median")` or `stat="p90"` compares quantiles instead of means. If a case repeats an
activity, `service_time` and `waiting_time` take the mean of its visits; `agg="sum"` adds them up.

A metric that names an activity the data do not contain gives a warning, since the usual cause is a
typo. An activity that is absent from one arm only is a finding, and gives none.

**Metrics that do not apply to every case.** `time_to("pay")` has no value for a case that
never pays. Such cases are left out, and `n_control` and `n_treatment` count the rest. So
there are two questions with two metrics: *do more cases pay* (`reach`) and *how fast are
those who pay* (`time_to`). If the first differs, the groups behind the second are no longer
comparable; report both.

Your own metric is a function of a log. Return an array with one value per case, or a single
number, which is then compared by resampling cases:

```python
>>> from intarsia.experiment import compare_logs, metric
>>> control, treatment = log.split_by("arm").values()
>>> def choosy_buyers(log):
...     return [t.activities.count("view product") > 2 and "purchase" in t.activities for t in log]
>>> def events_per_activity(log):
...     return log.n_events / log.n_activities
>>> found = compare_logs(
...     control, treatment, metrics=[choosy_buyers, events_per_activity], seed=1
... )
>>> found.table().select("metric", "unit", "difference", "p_adjusted", "method")
metric               unit   difference  p_adjusted  method
choosy_buyers        share     +0.8 pp       0.017  two-proportion z
events_per_activity             +205.9      <0.001  case bootstrap
[2 rows × 5 columns]

```

Pieces work too, with or without filters in front:
`metric(ia.stats.conversion(start="view", goal="pay"))`, or
`reach("pay").after(ia.filters.attribute(column="country", keep="KR"))`. Filter only on what
was known before the treatment could act.

### Reading the result

* `ci_low` and `ci_high` enclose `difference` and show how large the effect may plausibly
  be. "Not significant" does not mean "no difference"; look at the interval.
* `p_adjusted` is corrected for the number of comparisons in the result (Holm by default).
  The intervals are not.
* `result.srm` checks the arm sizes against the planned split. If 50/50 was planned and one
  arm is clearly larger, assignment or logging is broken, and so are the results. State
  another plan with `split={"A": 0.9, "B": 0.1}`.
* Distributions are compared by the Jensen-Shannon divergence, from 0 (identical) to 1
  (nothing in common).

`method="auto"` picks a two-proportion z-test or Fisher's exact test for shares and Welch's t
for means. If the values are so skewed and the cases so few that the t-test would be
doubtful, it uses a permutation test instead.

A log with more than two arms compares every arm with the control. A difference map shows one of them at
a time: `ia.plot.difference_map(log, by="arm", treatment="B")`.

## Funnels

```python
>>> from intarsia.experiment import compare_funnel
>>> funnel = compare_funnel(log, steps=["visit", "add to cart", "purchase"])
>>> funnel.table().select("metric", "unit", "n_control", "control", "treatment", "difference")
metric                      unit   n_control  control  treatment  difference
visit → add to cart         share      9,950    33.9%      33.5%     -0.4 pp
add to cart → purchase      share      3,372    38.6%      47.9%     +9.3 pp
visit ⇒ purchase (overall)  share      9,950    13.1%      16.0%     +2.9 pp
[3 rows × 6 columns]

```

The counts are those of `ia.stats.funnel`. Steps after the first condition on reaching them;
take the verdict from the overall conversion and use the steps to locate it.

## Where in the process is the difference?

`compare_process` returns a directly-follows graph of both logs. Its layers hold the values
of each side (`_a`, `_b`), their `_delta`, and p-values adjusted over all edges, so a process
map can be colored by any of them. `diff.meta` says which arm is `a`, which is `b`, and what unit
each layer has.

```python
>>> from intarsia.experiment import compare_process, process_differences
>>> diff = compare_process(log)
>>> process_differences(diff, metric="probability").head(3).select(
...     "source", "target", "unit", "a", "b", "delta", "significant"
... )
source         target          unit       a      b     delta  significant
add to cart    start checkout  share  48.8%  60.1%  +11.2 pp  True
enter payment  purchase        share  79.1%  79.8%   +0.6 pp  False
enter payment  payment failed  share  20.9%  20.2%   -0.6 pp  False
[3 rows × 7 columns]
>>> process_differences(diff, metric="mean_duration").head(2).select(
...     "source", "target", "unit", "a", "b", "delta", "significant"
... )
source          target          unit          a       b  delta  significant
start checkout  enter payment   seconds  1m 32s  1m 14s   -19s  True
enter payment   payment failed  seconds   1m 3s     47s   -16s  True
[2 rows × 7 columns]

```

```python
ia.plot.difference_map(diff, metric="probability")
```

draws the answer; [Process diagrams](visualization.md#difference-maps) shows the picture.
On logs with millions of events, long-tailed durations take a few seconds to test. If you do not need
them, `compare_process(log, tests="case_share")` tests only the shares; all values are there anyway.

## The same cases twice: scenarios

`ia.simulate.scenarios` runs the *same* simulated cases under different conditions. With
`paired=True` each case is compared with itself, which removes the differences between cases and
finds much smaller effects:

```python
>>> from intarsia import simulate as sim
>>> shop = sim.Process(
...     ia.seq("visit", ia.xor("buy", ia.tau())),
...     probabilities={"buy": 0.3},
...     waits={"buy": sim.exponential("5min")},
...     arrivals="200/h",
... )
>>> worlds = sim.scenarios(shop, {"faster": {"scale_waits": {"buy": 0.98}}}, n_cases=2000, seed=1)
>>> ia.experiment.ab_test(worlds, metrics=duration(), seed=1)["duration"].describe()
'duration: 1m 38s → 1m 36s (-1.95s, 95% CI -16s to +12s; -2.0% relative), p = 0.79'
>>> ia.experiment.ab_test(worlds, metrics=duration(), paired=True, seed=1)["duration"].describe()
'duration: 1m 38s → 1m 36s (-1.95s, 95% CI -2.15s to -1.75s; -2.0% relative), p < 0.0001'

```

Two warnings:

- This is for simulated scenarios. In a real experiment nobody sees both versions, so the arms are
  not paired.
- When cases wait for the same resources, they are not independent, and the interval from a single
  run is far too narrow. Repeat the run with several seeds and compare one number per run with
  `stats.paired_t`.

## Segments

`segment_test(log, segment="country", metrics=...)` repeats the test in every segment.
P-values are corrected over all segments, and the result says that it is exploratory:
whoever looks at twenty segments will find something. Confirm it with a new experiment.

## How many cases do I need?

```python
>>> from intarsia.experiment import stats
>>> stats.sample_size_proportions(0.30, 0.33)
<plan for two-proportion z: n=3763/3763, effect=0.03, power=0.800, alpha=0.05>
>>> stats.mde_means(sd=600, n_a=1000)
<plan for t-test: n=1000/1000, effect=75.21, power=0.800, alpha=0.05>

```

`intarsia.experiment.stats` has the rest of the toolkit: bootstrap intervals, permutation tests,
classical tests, effect sizes and corrections for multiple comparisons.

## Run many variants

An `Experiment` is a pipeline plus the values to try. Parameters are addressed by the
pipeline's own names (`flow.get_params(defaults=True)` lists them).

```python
>>> from intarsia.experiment import Experiment
>>> flow = ia.filters.top_variants() | ia.as_piece(ia.DFG.from_log, name="dfg")
>>> def edges(dfg):
...     return dfg.n_edges
>>> def coverage(dfg, log):
...     return dfg.n_cases / log.n_cases
>>> experiment = Experiment(
...     flow,
...     logs={"L2": ia.datasets.simple("L2"), "L5": ia.datasets.simple("L5")},
...     params={"top_variants.k": [1, 2, 4]},
...     metrics=[edges, coverage],
... )
>>> run = experiment.run()
>>> run.table().select("log", "top_variants.k", "edges", "coverage", "error")
log  top_variants.k  edges  coverage  error
L2                1      3  0.307692
L2                2      6  0.538462
L2                4     10  0.846154
L5                1      6  0.285714
L5                2      9       0.5
L5                4     12  0.857143
[6 rows × 5 columns]
>>> run.pivot("top_variants.k", "log", "coverage")
top_variants.k    log=L2    log=L5
             1  0.307692  0.285714
             2  0.538462       0.5
             4  0.846154  0.857143
[3 rows × 3 columns]
>>> run.best("coverage", log="L2")["top_variants.k"]
4

```

`run.plot()` draws a metric over the parameters.

A metric gets the pipeline's result, and the input log if it takes a second argument. A
piece with a `model` option is called as `f(log, model=result)`, so conformance measures work as
they are. A metric that returns several numbers fills several columns:

```python
>>> mining = Experiment(
...     ia.filters.top_variants() | ia.discover.inductive(),
...     logs=ia.datasets.request_handling(),
...     params={"top_variants.k": [1, 3, 5]},
...     metrics={"quality": ia.conform.quality},
... )
>>> mining.run().table().select("top_variants.k", "quality.fitness", "quality.precision")
top_variants.k  quality.fitness  quality.precision
             1         0.666667                  1
             3         0.833333            0.76087
             5                1           0.541284
[3 rows × 3 columns]

```

* **Failures** are recorded in the `error` column; the other runs go on.
* **Seeds.** Steps with an open `seed` option get one derived from the experiment's seed, the
  log and the configuration. It does not depend on the order of execution. `repeats=20`
  repeats every configuration with new seeds, and `bootstrap=True` on resampled cases;
  `run.aggregate()` then gives means with confidence intervals.
* **Parallel.** `run(n_jobs=-1)` uses all CPUs and returns the same numbers. On macOS, Windows and,
  from Python 3.14, Linux, worker processes have to import your functions, so define them in a
  module (a `.py` file) and import them, also in a notebook; a script needs the usual
  `if __name__ == "__main__":`. Where workers could not import something, a warning names it and
  the work runs in the current process. On Linux up to Python 3.13, workers are copies of the
  process and know its functions already. Starting processes takes a moment, so this pays off
  when the runs take seconds rather than milliseconds.
* **Caching.** Steps that several configurations share run once. `run(cache="some/dir")`
  keeps results for the next session. The key contains the log's content, the steps, their
  code and their parameters, but not functions that a step merely calls: delete the
  directory after changing those. The files are pickles, so use only directories you trust.
* **Secrets.** Options named `salt`, `secret`, `password`, `token` or `key` (also as part of a
  name, as in `api_key`) appear in tables, error messages and `repr` as a short hash. Their
  values are not written to the cache as parameters. A short hash hides a value from view,
  but a guessable one can still be found by trying. Your own pieces declare such options with
  `@ia.piece(sensitive=("name",))`.

## Is the model stable?

`stability` discovers the model again on bootstrap samples of the cases and reports how
often each edge appears. `train_test_split`, `kfold` and `bootstrap_logs` provide logs for
your own evaluation.

```python
>>> from intarsia.experiment import stability
>>> noisy = ia.EventLog.from_text("abcd*60, acbd*38, abd*2")
>>> found = stability(noisy, n=200, seed=1)
>>> found.edge_metrics["stability"]["a", "b"], found.edge_metrics["stability"]["b", "d"]
(1.0, 1.0)
>>> top = ia.filters.top_variants(k=1) | ia.as_piece(ia.DFG.from_log)
>>> stability(noisy, discover=top, n=200, seed=1).edge_metrics["stability"]["a", "b"]
0.99

```

## Next

- [A virtual A/B test](../tutorials/ab-test.md) goes from an idea to a tested difference.
- [Synthetic logs and simulation](simulation.md) makes the data to rehearse on.
- API: [intarsia.experiment](../api/experiment.md).
