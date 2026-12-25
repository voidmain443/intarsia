# Synthetic logs and simulation

`intarsia.simulate` makes event logs. Describe a process in a few lines and generate a log;
change one thing and generate again; run an A/B test that never happened; or learn the
process from a real log and ask what would happen if it were different.

Because *you* wrote the process, you know the truth behind the log. That is what makes
generated logs useful for teaching, for demos without customer data, for testing an
analysis ("does my method find the effect I built in?") and for comparing algorithms.

```python
>>> import intarsia as ia
>>> from intarsia import simulate as sim

```

## A process in a few lines

A `Process` is a control flow plus, optionally, probabilities, times, case attributes and
resources. The flow below is a process tree: a visit, a loop of browsing in which adding
to the cart leads to more browsing, and an optional checkout.

```python
>>> shop = sim.Process(
...     ia.seq("visit", ia.loop("browse", "add to cart"), ia.xor("checkout", ia.tau())),
...     probabilities={
...         "add to cart": 0.4,
...         "checkout": sim.by("device", mobile=0.2, desktop=0.5),
...     },
...     durations={"checkout": sim.lognormal("2min", 0.6)},
...     waits={"*": sim.exponential("40s")},
...     arrivals="200/day",
...     attributes={"device": sim.categorical({"mobile": 0.7, "desktop": 0.3})},
... )
>>> log = shop.generate(5000, start="2026-01-01", seed=1)
>>> log
EventLog(5,000 cases · 17,968 events · 4 activities · 2026-01-01 → 2026-01-25)

```

* **`probabilities`** are given by activity: `"checkout": 0.3` is the probability of the
  branch that contains `checkout` at the nearest choice above it. For a loop, the
  activity in the redo part gives the probability of going around again. Branches without
  a number share the rest. `choices()` shows what the process will do:

```python
>>> shop.choices()
at                          kind    branch              probability
*('browse', 'add to cart')  loop    redo 'add to cart'  40.0%
*('browse', 'add to cart')  loop    (exit)              60.0%
X('checkout', tau)          choice  'checkout'          by('device', {'mobile': 0.2, 'desktop': 0.5})
X('checkout', tau)          choice  tau                 (share of the rest)
[4 rows × 4 columns]

```

* **`durations`** are service times (start to completion), **`waits`** are delays before
  an activity starts. `"*"` stands for every activity without its own entry. With a
  duration, the log gets a start timestamp next to the completion timestamp.
* **`arrivals`** says when cases begin: `"200/day"` is a Poisson stream.
* **`attributes`** are drawn per case. Anything may depend on them through
  `sim.by(attribute, value=..., default=...)` (or `sim.by_bins` for numbers): a
  probability, a duration, a wait, another attribute, even the whole flow.

The conversion differs by device exactly as specified:

```python
>>> for device, part in log.split_by("device").items():
...     bought = part.filter_events(part.labels == "checkout").n_cases
...     print(device, part.n_cases, round(bought / part.n_cases, 3))
desktop 1514 0.502
mobile 3486 0.194

```

### Distributions

Every distribution is a small immutable object with `mean()`, `std()`, `quantile(u)` and
`sample(seed, size)`. Durations read like you would say them.

| | |
|---|---|
| `sim.constant("5min")` | always the same |
| `sim.uniform("1min", "3min")` | anything in between |
| `sim.exponential("5min")` | memoryless, mean 5 minutes; or `rate="12/h"` |
| `sim.normal("10min", "2min")` | bell curve, cut off at zero |
| `sim.lognormal("2min", 0.6)` | median and spread of the logarithm; or `mean=`, `std=` |
| `sim.gamma(mean="10min", std="5min")` | or `shape`, `scale` |
| `sim.empirical(values)` | resample observed values |
| `sim.mixture((0.9, "1min"), (0.1, "1h"))` | mostly fast, sometimes very slow |

```python
>>> service = sim.lognormal("2min", 0.6)
>>> service, round(service.mean(), 1), service.sample(1, 3).round(1)
(lognormal(median='2m', sigma=0.6), 143.7, array([122.2, 322.8,  63.5]))
>>> service.scaled(0.5)
lognormal(median='1m', sigma=0.6)

```

A plain duration such as `"5min"` is accepted wherever a distribution is (it is a constant).

### Other control flows

The flow may also be a Markov chain: each step depends only on the current activity (or
on the last `k`). This suits processes with a lot of unstructured rework.

```python
>>> tickets = sim.Process(
...     sim.Markov(
...         {
...             (sim.START, "open"): 1.0,
...             ("open", "work"): 1.0,
...             ("work", "work"): 0.25,
...             ("work", "close"): 0.75,
...             ("close", sim.END): 1.0,
...         }
...     ),
...     durations={"work": sim.exponential("20min")},
...     waits={("work", "work"): "1d"},
... )
>>> tickets.generate(1000, seed=1).variants().head(3)
variant                          cases  share
⟨open, work, close⟩                755  75.5%
⟨open, work, work, close⟩          184  18.4%
⟨open, work, work, work, close⟩     42   4.2%
[3 rows × 3 columns]

```

An `ia.DFG` is read as a first-order Markov chain, and an `ia.PetriNet` or
`ia.HeuristicsNet` is played as a token game.

## Time: calendars and resources

A calendar restricts *when work happens*: work starts at the next working moment and
pauses outside working time. A resource pool restricts *how much work happens at once*:
activities performed by a pool with a capacity queue for a free unit, first come, first
served.

```python
>>> desk = sim.Process(
...     ia.seq("register", "review", "notify"),
...     durations={"review": sim.exponential("20min"), "notify": "2min"},
...     arrivals="2/h",
...     resources={"clerk": 1},
...     performed_by={"review": "clerk"},
... )
>>> log = desk.generate(20_000, seed=1)
>>> wait = ia.stats.waiting_times(log)
>>> [(a, ia.humanize_duration(m)) for a, m in zip(wait["activity"].tolist(), wait["mean_duration"].tolist())]
[('review', '37m 29s'), ('notify', '0s')]

```

Nobody told the simulator how long cases wait for the review; the waiting emerges from one
clerk serving two cases an hour with a mean service time of 20 minutes. Queueing theory
says 40 minutes for this textbook case (M/M/1), and the tests of intarsia check that.

```python
>>> office = sim.business_hours("09:00", "17:00", lunch="12:00-13:00")
>>> office
Calendar(mon-fri 09:00-12:00, 13:00-17:00)
>>> str(office.add("2026-01-02 16:30", "2h"))  # Friday afternoon: the rest waits for Monday
'2026-01-05T10:30:00.000000000'
>>> staffed = desk.with_calendar({"review": office})

```

A name in `performed_by` that is not in `resources` is just a label for the resource
column: no limit, no queue.

## What if?

A `Process` is immutable. Modifiers return a changed copy, so the original is always
there to compare with.

| modifier | what changes |
|---|---|
| `with_probability("checkout", 0.4)` | one choice |
| `with_probability("escalate", scale=0.5)`, `with_probability("reopen ticket", 0.0)` | an activity becomes rarer, more frequent, or impossible |
| `with_duration("review", scale=0.8)`, `with_wait("review", shift="-10min")` | a time: a new distribution, or the old one scaled or shifted |
| `with_arrivals(scale=1.5)` | more (or other) demand |
| `with_resources(clerk=2)` | capacity |
| `with_calendar(...)`, `with_performed_by(...)`, `with_attributes(...)` | the rest |
| `without("manual check")` | an activity no longer happens |
| `insert("fraud check", after="order", probability=0.1, duration="5min")` | a new step |
| `for_segment(device="mobile", probabilities={...})` | different behavior for some cases |
| `modified(**changes)` | several at once, by keyword |

`sim.scenarios` generates one log per variant. The logs hold the same cases, so analyse
them as pairs: `ia.experiment.ab_test(logs, paired=True)`.

```python
>>> logs = sim.scenarios(
...     desk,
...     {
...         "two clerks": {"resources": {"clerk": 2}},
...         "20% faster": {"scale_durations": {"review": 0.8}},
...         "no review": lambda p: p.without("review"),
...     },
...     n_cases=20_000,
...     seed=1,
... )
>>> for name, log in logs.items():
...     print(f"{name:12}", ia.humanize_duration(log.case_durations().mean()))
baseline     59m 20s
two clerks   24m 10s
20% faster   35m 7s
no review    2m

```

### Common random numbers

Two simulation runs differ for two reasons: the change you made, and luck. To see the
first, remove the second. intarsia does not draw random numbers from a stream, where one
extra draw would shift everything after it. Instead every random number is a function of

* the seed,
* the case (its index in order of arrival),
* what the number is for: this choice of the tree, the service time of that activity,
  in which round of a loop.

So with the same seed, case 1,234 arrives at the same moment in every scenario, has the
same attributes, makes the same choices and gets the same luck with its service times,
*except where the scenario changes something*. Durations are sampled by inversion
(`quantile(u)`), so "20% faster" really is the same draw, 20% shorter:

```python
>>> faster = shop.with_duration("checkout", scale=0.8)
>>> a = shop.generate(5000, seed=1)
>>> b = faster.generate(5000, seed=1)
>>> a.to_traces() == b.to_traces()
True
>>> persuasive = shop.with_probability("checkout", 0.6).generate(5000, seed=1)
>>> lost = sum(x[-1] == "checkout" != y[-1] for x, y in zip(a.to_traces(), persuasive.to_traces()))
>>> lost  # nobody who bought before is lost when the probability goes up
0

```

The practical consequence: differences between scenarios are far less noisy than
differences between independent runs, and a change that does nothing changes nothing.
Queues limit this a little: when a resource is shared, one faster case moves everybody
behind it, which is an effect of the change and not noise.

## A/B tests that never happened

`sim.ab_test` simulates a randomized experiment in *one* world: cases arrive in one
stream, each is assigned to an arm at random, and pools with the same name are shared
between the arms. The result is one log with the case attribute `arm`. It makes the data;
`ia.experiment.ab_test(ab, by="arm")` is the function that analyses them. The two share
a name and live in different modules, so this guide always writes them with the module.

```python
>>> treatment = shop.with_probability("checkout", sim.by("device", mobile=0.26, desktop=0.5))
>>> ab = sim.ab_test(shop, treatment, n_cases=20_000, seed=7)
>>> ab.case_columns
('device', 'arm')
>>> for arm, part in ab.split_by("arm").items():
...     bought = part.filter_events(part.labels == "checkout").n_cases
...     print(arm, part.n_cases, round(bought / part.n_cases, 4))
control 10007 0.2855
treatment 9993 0.3333

```

The true effect here is known: mobile visitors, 70% of all, convert at 26% instead of
20%, so the overall conversion rises from 29% to 33.2%. Whether an analysis recovers
+4.2 points from 20,000 visitors is exactly the kind of question a simulated experiment
answers. The treatment can also be given as `effects={"probabilities": {...}}`, the split
with `split=0.2`, and more than two arms as a mapping `{name: process}`.

Unlike `sim.scenarios`, the two arms of `sim.ab_test` contain *different* cases, as in
reality: the comparison includes sampling noise, and that is the point. Analyse it
without `paired`.

`ia.datasets.ab_test_example()` is a ready-made experiment, with its true effects in
`ia.datasets.AB_TEST_EFFECTS`.

## From a model: play-out

`sim.play_out` turns any process model into an order-only log, for example to see what a
discovered model allows, or to benchmark discovery: generate from a known model, discover,
compare.

```python
>>> tree = ia.seq("a", ia.xor("b", "c"), ia.par("d", "e"))
>>> sim.play_out(tree, n_cases=1000, seed=1).variants()
variant       cases  share
⟨a, c, d, e⟩    260  26.0%
⟨a, c, e, d⟩    255  25.5%
⟨a, b, e, d⟩    246  24.6%
⟨a, b, d, e⟩    239  23.9%
[4 rows × 3 columns]
>>> sim.play_out(ia.discover.dfg(ia.datasets.simple("L1")), n_cases=3, seed=2).to_traces()
[('a', 'b', 'c', 'd'), ('a', 'e', 'd'), ('a', 'e', 'd')]

```

Choices are uniform unless `probabilities` says otherwise, a loop goes around again with
probability `redo` (0.5), and concurrent branches are interleaved with equal chances. A
DFG is played as a Markov chain weighted by its frequencies, so it is very fast (millions
of events per second) but knows no concurrency.

Runs that never end are stopped at `max_length` events: by default this is an error;
`on_incomplete="drop"` leaves such cases out and `"keep"` keeps them cut off. A run that
produces no visible activity cannot be a case; it is left out, and `n_cases - log.n_cases`
tells how many there were.

## From a log: a simulation twin

`sim.fit` learns a `Process` from a log: the flow, the times, the arrival pattern and the
case attributes. `sim.evaluate` then says how close a generated log is to the real one
(it judges a simulation; `ia.predict.evaluate` scores a predictive model). A twin
remembers when its log began and generates from that moment on, unless
`generate(start=...)` says otherwise.

```python
>>> real = ia.datasets.order_to_cash(n_cases=3000)
>>> twin = sim.fit(real, flow="auto")
>>> simulated = twin.generate(3000, seed=1)
>>> sim.evaluate(real, simulated)
metric              distance  summary                  real  simulated  unit
variants                0.04  distinct variants           7          7  count
directly_follows   0.0148944  distinct pairs             17         17  count
activities        0.00105801  distinct activities         9          9  count
case_length       0.00733333  mean events per case    6.925      6.909  count
case_duration      0.0196667  median                 6d 17h     6d 13h  seconds
interarrival        0.018006  mean gap              34m 51s    34m 17s  seconds
arrival_hour       0.0216667  starts 09:00-17:00      75.6%      75.0%  share
arrival_weekday    0.0353333  starts on Sat/Sun       11.3%      11.8%  share
[8 rows × 6 columns]

```

Every row is a distance between 0 (the same) and 1 (nothing in common). Two samples of the
same process are never at distance 0, so compare with what two real samples would give.
The distance compares whole distributions. `real` and `simulated` add one number of each
log that you can check, named in `summary` and displayed in the unit of its row: the
median case took 6d 17h in the real log and 6d 13h in the simulated one, and 11.3% of the
real cases start on a weekend. The values behind the display stay numbers
(`table["real"]` holds seconds and shares between 0 and 1).

`flow` chooses the control flow model:

* `"markov"` (the default): a Markov chain of order `order`. Exact on directly-follows
  behavior, weak on concurrency.
* `"tree"`: a process tree found by the inductive miner, with probabilities estimated
  from the log. Good with concurrency, weak on unstructured rework.
* `"auto"`: tries both chains and the tree and keeps the closest.
* your own model.

The twin is a normal `Process`, so every what-if works on it:

```python
>>> fewer_reminders = twin.with_probability("send reminder", 0.05)
>>> what_if = fewer_reminders.generate(3000, seed=1)
>>> days = lambda log: round(float(log.case_durations().mean()) / 86_400, 1)
>>> days(simulated), days(what_if)
(9.3, 7.3)

```

The default twin is a Markov chain, which keeps one probability and one wait per
*transition* `(from, to)`. An activity name still works wherever its meaning is clear: it
stands for every transition into that activity.

```python
>>> tickets = ia.datasets.support_tickets(n_cases=3000)
>>> desk_twin = sim.fit(tickets)
>>> sorted(key for key in desk_twin.waits if key[1] == "investigate")
[('assign agent', 'investigate'), ('customer responds', 'investigate'), ('escalate', 'investigate'), ('reopen ticket', 'investigate')]
>>> logs = sim.scenarios(
...     desk_twin,
...     {
...         "investigate sooner": lambda p: p.with_wait("investigate", scale=0.5),
...         "no reopening": lambda p: p.with_probability("reopen ticket", 0.0),
...         "half the escalations": lambda p: p.with_probability("escalate", scale=0.5),
...     },
...     n_cases=3000,
...     seed=1,
... )
>>> for name, log in logs.items():
...     print(f"{name:21}", ia.humanize_duration(log.case_durations().mean()))
baseline              2d 12h
investigate sooner    2d 10h
no reopening          2d 8h
half the escalations  2d 11h

```

Removing or scaling an activity renormalizes the other transitions of each step, and the
cases that never took the changed transition stay exactly what they were:

```python
>>> before, after = logs["baseline"].to_traces(), logs["no reopening"].to_traces()
>>> reopened = sum("reopen ticket" in trace for trace in before)
>>> changed = sum(a != b for a, b in zip(before, after))
>>> reopened == changed
True

```

One thing an activity name cannot say on a Markov chain is an absolute probability when
several transitions lead to the activity. The error then names a transition of your model
to write instead, e.g. `with_probability(("assign agent", "investigate"), 0.3)`. If you
would rather think in activities throughout, fit with `sim.fit(log, waits="activity")` or
`sim.fit(log, flow="tree")`.

A twin is a model, and its what-ifs inherit its assumptions: check `sim.evaluate` first,
and remember that waits are learned as they were observed, queueing included.

### Queues and working hours

With `resources=True`, `sim.fit` also learns who does the work and when. Resources that
share activities form a pool with as many units as there are resources. A name that does
several things at once (`"finance"`, `"warehouse"`) is a department and gets no limit.
Activities that are only ever worked on in certain hours of the week get those hours as
their calendar. Service times are then measured in working time, and waits are learned
only from cases that did not have to queue, because the simulated queues and calendars
produce that part of the waiting again.

```python
>>> loans = ia.datasets.loan_application(n_cases=3000)
>>> staffed = sim.fit(loans, resources=True)
>>> staffed.resources
{'analyst-1 +3': 4, 'clerk-1 +2': 3}
>>> staffed.calendar["assess risk"]
Calendar(mon-fri 09:00-17:00)
>>> ia.humanize_duration(loans.case_durations().mean())
'5d 21h'
>>> ia.humanize_duration(staffed.generate(3000, seed=1).case_durations().mean())
'5d 7h'

```

Such a twin answers capacity questions (`staffed.with_resources(...)`,
`staffed.with_calendar(...)`) that the plain twin cannot, at the price of somewhat
rougher times: the plain twin copies the observed waits, this one has to explain them.

## Experiments on algorithms

Noise pieces perturb a log at a given rate; like all pieces they work in a pipeline.

```python
>>> clean = sim.play_out(tree, n_cases=1000, seed=1)
>>> noisy = clean | sim.add_noise(swap=0.05, drop=0.05, seed=1)
>>> len(clean.to_variants()), len(noisy.to_variants())
(4, 37)

```

`swap_events`, `drop_events`, `insert_events`, `duplicate_events`, `relabel_events` and
`jitter_timestamps` do one thing each. A rate of 0 returns the log unchanged.

Concept drift is a log whose process changes, suddenly or gradually:

```python
>>> old = sim.Process(ia.seq("a", ia.xor("b", "c")), probabilities={"b": 0.9}, arrivals="10/h")
>>> drifting = sim.drift(old, {"probabilities": {"b": 0.2}}, n_cases=4000, at=0.5, window=0.2, seed=1)
>>> regime = drifting.case_attr("regime")
>>> [int((regime[i : i + 1000] == "after").sum()) for i in range(0, 4000, 1000)]
[0, 0, 615, 1000]

```

And `random_tree` produces process trees to test discovery on:

```python
>>> print(sim.random_tree(8, seed=3))
->(+('a', 'b'), X('c', X('d', ->(X('e', 'f'), X('g', 'h')))))

```

## Built-in generated logs

`ia.datasets` has ready-made logs, generated from invented processes (nothing comes from
real data). Each takes `n_cases` and `seed`; `ia.datasets.process(name)` returns the
process behind it.

```python
>>> for name in ("order_to_cash", "purchase_to_pay", "loan_application", "support_tickets", "web_shop"):
...     print(getattr(ia.datasets, name)())
EventLog(1,000 cases · 6,913 events · 9 activities · 2025-01-06 → 2025-03-06)
EventLog(1,000 cases · 6,812 events · 9 activities · 2025-01-06 → 2025-04-03)
EventLog(1,000 cases · 7,458 events · 10 activities · 2025-01-06 → 2025-04-20)
EventLog(1,000 cases · 8,150 events · 9 activities · 2025-01-06 → 2025-01-20)
EventLog(2,000 cases · 8,657 events · 7 activities · 2025-03-03 → 2025-03-05)
>>> dict(ia.datasets.AB_TEST_EFFECTS["conversion"])
{'control': 0.136, 'treatment': 0.1632, 'difference': 0.0272, 'relative': 0.2}

```

## Reproducibility

Everything random takes `seed`. The same seed gives the same log, on every run; different
seeds give different logs. `seed=None` draws fresh randomness.

## Next

- [A virtual A/B test](../tutorials/ab-test.md) and [What if?](../tutorials/what-if.md) use all of this in context.
- [Experiments](experiments.md): test the difference between two logs.
- API: [intarsia.simulate](../api/simulate.md), [intarsia.datasets](../api/datasets.md).
