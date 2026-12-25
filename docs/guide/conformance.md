# Checking conformance

`intarsia.conform` answers two questions: *does the log do what the model says?* and *where
does it not?* Every function is a piece that takes the log as its subject and the model as
`model=`. The model may be a `PetriNet`, a `ProcessTree`, a `DFG`, a `HeuristicsNet` or a
`BPMN` diagram; anything but a Petri net is converted once with `ia.convert.to_petri`.

```python
>>> import intarsia as ia
>>> log = ia.datasets.request_handling()
>>> tree = ia.discover.inductive(log)
>>> log | ia.conform.quality(model=tree)
fitness  precision   f_score  generalization  simplicity
      1   0.541284  0.702381        0.514454    0.615385
[1 row × 5 columns]

```

Work is done per variant and broadcast to cases, so a log with a million events and a few
thousand variants costs a few thousand replays. Results are objects with tables, not bare
numbers: use them as metrics in experiments and still ask *why* afterwards.

## Which check?

| You want | Use | Exact? |
|---|---|---|
| one honest fitness number and the deviations behind it | `conform.alignments` | yes |
| a fast diagnosis of where tokens go missing | `conform.token_replay` | heuristic |
| all four quality dimensions for a model comparison | `conform.quality` | yes |
| a first check of a huge log against allowed steps | `conform.dfg_conformance` | yes, for a DFG |
| a coarse comparison of orderings | `conform.footprint_conformance` | yes |
| to know whether the model itself is healthy | `conform.soundness` | yes, up to `max_states` |
| business rules stated in one line | `conform.rules` | yes |
| unusual waiting times | `conform.temporal_deviations` | statistical |

## Alignments

An alignment pairs the events of a case with a run of the model. Each pair is a move:
*synchronous* (both agree), *log-only* (the case did something the model has no room for)
or *model-only* (the model demands something the case lacks). The optimal alignment is the
cheapest explanation of the case; by default log and model moves cost 1, synchronous moves
and silent transitions cost 0.

```python
>>> model = ia.discover.heuristics(log)
>>> result = ia.conform.alignments(log, model=model)
>>> result
Alignments(6 cases · 5 variants · fitness 0.9306 · 3 fitting · cost 5)
>>> result.table()
case_id  cost   fitness  fitting  sync_moves  log_moves  model_moves  variant
      1     0         1  True              5          0            0        0
      2     0         1  True              5          0            0        1
      3     1  0.928571  False             8          1            0        4
      4     2       0.8  False             4          1            1        2
      5     2  0.888889  False            11          2            0        3
      6     0         1  True              5          0            0        0
[6 rows × 8 columns]

```

`deviations()` ranks what goes wrong, `moves()` gives the same per activity, and `show()`
prints one alignment with `>>` where a side does not move and `τ` for a silent step:

```python
>>> result.deviations()
deviation  activity            cases  share  occurrences
inserted   examine thoroughly      3  50.0%            3
inserted   examine casually        1  16.7%            1
skipped    examine casually        1  16.7%            1
[3 rows × 5 columns]
>>> result.moves().head(2)
activity            synchronous  skipped  inserted  deviation_share
examine thoroughly            0        0         3           100.0%
examine casually              5        1         1            28.6%
[2 rows × 5 columns]
>>> print(result.show(2))
log    register request  >>  check ticket  examine thoroughly  >>                >>  decide  reject request
model  register request  τ   check ticket  >>                  examine casually  τ   decide  reject request

```

*Inserted* means the case did it and the model could not follow (a log-only move);
*skipped* means the model required it and the case did not do it (a model-only move). Here
the heuristics net simply never allows *examine thoroughly*.

The fitness of a case is `1 - cost / worst case`, where the worst case treats every event
as a log move and then runs the model on its own (`result.model_cost`, the alignment of
the empty trace). `result.fitness` applies the same formula to the totals of the log.

### Costs

Deviations are not equally serious. `costs=` takes a `MoveCosts`, or a mapping with the
keys `log`, `model`, `sync` and `silent`; each is one number or a mapping per activity
(the key `None` sets the default of the activities not listed).

```python
>>> strict = ia.conform.MoveCosts(model={"decide": 10}, log={"examine thoroughly": 0})
>>> ia.conform.alignments(log, model=model, costs=strict).cost
2
>>> ia.conform.alignments(log, model=model, costs={"log": 2}).cost
9

```

With integer costs the alignment costs are exact integers.

### How the search works, and when it gets slow

The search is A\* on the synchronous product of the trace and the net. intarsia has no LP
solver, so the heuristic is structural: for a marking and an activity it knows the fewest
and the most firings any completion can still contain, and compares them with what is left
of the trace. A token in front of a mandatory activity that the trace no longer contains
must cost a model move; an event whose activity can no longer fire must cost a log move.
The bound is admissible and consistent, so results are optimal. Ties are broken towards
the end of the model, the heuristic is evaluated lazily, and silent transitions that have
no alternative are fired at once.

Typical numbers on a laptop: 1,000 variants of 20 to 40 events against a model with 26
activities take 0.2 s when the log fits and 0.3 to 0.6 s with two to six deviations per
trace; a variant then needs a few dozen to a few hundred search states. The search gets
slow in three situations:

* **The model is not bounded.** Some run keeps adding tokens, so there is no end of the
  state space to reach. Nets that `discover.heuristics` or `discover.alpha` produce from a
  noisy log are often like this; `conform.soundness(model)` tells.
* **Many optional parts in parallel.** A model such as "any of 26 activities, each any
  number of times, in any order" has millions of markings that all cost nothing. The
  answer is still exact, but each variant takes about ten milliseconds instead of a
  fraction of one.
* **Many deviations in a model with much concurrency or many alternatives.** Every state
  cheaper than the optimum has to be visited, and their number grows quickly with the
  cost of the optimum.

`max_states` bounds the work per variant. The default of 50,000 makes a search that is
going nowhere stop after a few seconds instead of a minute. When a variant needs more,
`ia.SearchBudgetError` names it, says how many variants were aligned before it and lists
what to do, the most useful advice for this model first; nothing hangs silently and nothing
is approximated.

```python
>>> hard = ia.loop(ia.xor(ia.seq("a", "b", "c"), ia.seq("c", "b", "a")), ia.tau())
>>> try:
...     ia.conform.alignments(ia.EventLog.from_text("ccbbaaccbbaa"), model=hard, max_states=20)
... except ia.SearchBudgetError as error:
...     print(str(error).replace(". ", ".\n").replace("; (", ";\n("))
aligning variant 1 of 1, ⟨c, c, b, b, a, a, c, c, …⟩ (12 events), needed more than max_states=20 search states; 0 variants of 1 (0 of 1 case) were aligned before it.
The trace deviates a lot from the model, or the model has many optional or concurrent parts.
What to do, most useful first: (1) raise the budget: alignments(log, model=..., max_states=200) (time and memory grow with it);
(2) if you only need a fitness number, ia.conform.fitness(log, model=..., method="token_replay") is approximate and always fast;
(3) simplify the model, e.g.
discover it with a noise threshold (ia.discover.inductive(log, noise=0.2)), or check it with ia.conform.soundness;
(4) align the frequent behaviour only: log | ia.filters.top_variants(k=...) | ia.conform.alignments(model=...).

```

For a model that is not bounded the advice starts with repairing or replacing the model,
because no budget helps there.

`result.states` tells how many states each variant needed, which is the number to watch
when you tune a model or a budget.

## Token replay

Token replay pushes each case through the net and counts tokens: *produced*, *consumed*,
*missing* (a transition had to fire without being enabled) and *remaining* (left behind at
the end). Fitness is `0.5 * (1 - missing / consumed) + 0.5 * (1 - remaining / produced)`.

```python
>>> replay = ia.conform.token_replay(log, model=model)
>>> replay
TokenReplay(6 cases · fitness 0.9099 · 0 fitting · produced 68 · consumed 64 · missing 4 · remaining 8)
>>> replay.places().head(3)
place  produced  consumed  missing  remaining
p18           6         2        0          4
p5            5         6        2          1
p3           11         9        0          2
[3 rows × 5 columns]
>>> replay.transitions().head(2)
transition          label               fired  forced
examine casually    examine casually        6       2
examine thoroughly  examine thoroughly      3       2
[2 rows × 4 columns]

```

`places()` and `transitions()` point at the part of the model where the log breaks the
rules; `table()` has one row per case. A (marking, activity) pair that was seen before
costs one dictionary lookup, so a log of a million events with 17,000 variants replays in
about 0.3 s.

Replay is a heuristic. It never backtracks: silent transitions are fired along the
shortest silent path that enables the next event, and among several transitions with the
same label an enabled one is preferred (looking one event ahead). Where it has to guess it
can report missing tokens for a case the model accepts. Above it does so for the three
cases that the alignments call fitting, because silent transitions of the heuristics net
compete for the same tokens. With duplicate labels the guessing is systematic: on random
process trees with duplicate labels it called 387 of 480 accepted traces fitting, and
`token_replay` raises `InexactReplayWarning` once per call on such a model. It never calls
a case fitting that is not. An activity the model does not know counts as one missing and
one consumed token. Use `alignments` when the number matters.

## The four quality dimensions

```python
>>> flower = ia.loop(ia.tau(), *log.activities)  # allows everything
>>> ia.conform.fitness(log, model=flower)
1.0
>>> ia.conform.precision(log, model=flower)
Precision(0.1756 · 30 prefixes)
>>> round(ia.conform.fitness(log, model=model, method="token_replay"), 4)
0.9099
>>> metrics = [ia.conform.fitness, ia.conform.precision, ia.conform.generalization, ia.conform.simplicity]
>>> [round(metric(log, model=tree), 3) for metric in metrics]
[1.0, 0.541, 0.514, 0.615]

```

All four are called alike and return a number, so `fitness(model=m)`, `precision(model=m)`,
`generalization(model=m)` and `simplicity(model=m)` can stand side by side in the
`metrics=` of an experiment.

* **`fitness`** is the alignment fitness by default, or token replay with
  `method="token_replay"`.
* **`precision`** uses escaping edges (ETC precision, Muñoz-Gama and Carmona 2010). Traces
  are folded into a prefix automaton; in each state the activities the model allows are
  compared with those the log actually continues with.
  `precision = sum(cases * observed) / sum(cases * allowed)`. The model state after a
  prefix is the exact set of markings it can lead to, so duplicate labels and silent
  transitions are handled without guessing. The result is a `Precision`: a `float` that
  also has `table()`, which lists where the model allows too much.
* **`generalization`** is `1 - mean(1 / sqrt(executions))` over the transitions, counted
  in the alignments: parts of the model that are used once or never pull it down.
* **`simplicity`** depends on the model alone: `1 / (1 + max(mean degree - 2, 0))` over the
  nodes of the Petri net. `simplicity(model)` and `simplicity(log, model=model)` are the
  same.
* **`quality`** computes the alignments once and returns all four, plus the F-score of
  fitness and precision, as a one-row `Table`, which is convenient to stack in a sweep.

```python
>>> ia.conform.precision(log, model=tree).table().head(2)
prefix                                                      cases  allowed  observed  escaping
⟨register request, examine casually, check ticket, decide⟩      3        4         2  ⟨check ticket, reject request⟩
⟨register request, check ticket, examine casually, decide⟩      1        4         1  ⟨check ticket, pay compensation, reinitiate request⟩
[2 rows × 5 columns]
>>> rows = [
...     {"model": name, **ia.conform.quality(log, model=m).row(0)}
...     for name, m in [("inductive", tree), ("heuristics", model), ("alpha", ia.discover.alpha(log))]
... ]
>>> ia.Table.from_records(rows).select("model", "fitness", "precision", "f_score")
model        fitness  precision   f_score
inductive          1   0.541284  0.702381
heuristics  0.930556   0.738462  0.823454
alpha           0.75   0.827586  0.786885
[3 rows × 4 columns]

```

### Precision when the log does not fit

The two methods of `precision` differ only in how they treat cases the model cannot
replay; on a log that fits they give the same number.

```python
>>> ia.conform.precision(log, model=model)  # method="prefixes", the default
Precision(0.7385 · 19 prefixes · 78.6% of the events compared)
>>> ia.conform.precision(log, model=model, method="alignments")
Precision(0.5368 · 22 prefixes)

```

* `"prefixes"` folds the prefixes of the log itself and leaves out every prefix the model
  cannot replay, so a deviating case counts up to its first deviation (`covered` on the
  result says how much of the log was compared). It needs no search, does not depend on a
  choice among equally good alignments, and is the number that other tools report as
  alignment-based ETC precision.
* `"alignments"` first replaces every case by the model side of its optimal alignment
  (Adriansyah, Muñoz-Gama, Carmona, van Dongen and van der Aalst 2015), so nothing is left
  out and a deviating case counts for the model behaviour closest to it.

Use `"prefixes"` to compare models on a log that mostly fits, and to compare numbers with
other tools. Use `"alignments"` when fitness is low: `"prefixes"` then judges the model on
a small part of the log, while `"alignments"` still uses all of it, at the price of
aligning every variant. `quality(..., precision_method="alignments")` switches the table.

## Footprints and directly-follows graphs

Two checks that need no search. `footprint_conformance` compares the footprint matrices
of the log and the model cell by cell:

```python
>>> fp = ia.conform.footprint_conformance(log, model=tree)
>>> fp
FootprintConformance(0.8281 · 11 of 64 cells differ)
>>> fp.table().head(2)
a             b             log  model
check ticket  check ticket  #    ∥
check ticket  decide        →    ∥
[2 rows × 4 columns]

```

`dfg_conformance` checks every case against a directly-follows graph in a few vectorized
passes: allowed start, allowed end, only allowed steps. A million events take about 10 ms,
which makes it the check to run first on a huge log, for instance against the graph of
last month:

```python
>>> reference = ia.discover.dfg(log.head(3))
>>> check = ia.conform.dfg_conformance(log, model=reference)
>>> check
DFGConformance(6 cases · 4 fitting (66.7%) · 3 kinds of violation)
>>> check.violations()
kind  source              target              occurrences  cases
edge  check ticket        examine thoroughly            1      1
edge  examine thoroughly  decide                        1      1
edge  reinitiate request  examine thoroughly            1      1
[3 rows × 5 columns]

```

## Soundness

A discovered model can be broken regardless of any log. `soundness` explores the
reachability graph of a workflow net and reports each property with a witness:

```python
>>> ia.conform.soundness(ia.convert.to_petri(tree))
Soundness(sound · 8 states)
>>> broken = ia.conform.soundness(ia.discover.alpha(log))
>>> broken
Soundness(not sound · not option to complete · not proper completion)
>>> broken.table()
property             holds  witness
workflow net         True
bounded              True
option to complete   False  Marking({end: 1, p6: 1})
proper completion    False  Marking({end: 1, p6: 1})
no dead transitions  True
[5 rows × 3 columns]

```

The result is truthy when the net is sound. An unbounded net is reported with a pair of
markings, one strictly larger than the other and reachable from it; if exploration stops
at `max_states` without such a proof, the remaining properties are `None` (unknown) and
the net is not declared sound.

## Rules

Not every requirement is a model. `intarsia.conform.rules` holds small declarative checks
that an analyst can state in one line. A rule is a plain value: it has a readable repr, can
be compared, pickled and combined with `&`, `|` and `~`.

```python
>>> from intarsia.conform import rules as r
>>> checked = log | r.check(
...     rules=[
...         r.starts_with("register request"),
...         r.always_before("decide", "check ticket"),
...         r.never_together("pay compensation", "reject request"),
...         r.at_most("reinitiate request", 1),
...         r.four_eyes("decide", "reinitiate request"),
...         r.within("register request", "decide", "2d"),
...     ]
... )
>>> checked
RuleCheck(6 rules · 6 cases · 3 satisfy all (50.0%))
>>> checked.table().select("rule", "violations", "share_violating")
rule                                              violations  share_violating
starts_with(register request)                              0             0.0%
always_before(decide, check ticket)                        0             0.0%
never_together(pay compensation, reject request)           0             0.0%
at_most(reinitiate request, 1)                             1            16.7%
four_eyes(decide, reinitiate request)                      2            33.3%
within(register request, decide, 2d)                       1            16.7%
[6 rows × 3 columns]
>>> checked.violating(4).tolist()
[3, 5]

```

| Rule | Holds for a case when |
|---|---|
| `always_before(a, b)` | every `a` has a `b` somewhere before it |
| `always_after(a, b)` | every `a` has a `b` somewhere after it |
| `eventually_follows(a, b)` | there is an `a` with a later `b` |
| `never_follows(a, b)` | no `b` occurs after an `a` |
| `directly_follows(a, b)` | there is an `a` immediately followed by `b` |
| `never_together(a, b)` | `a` and `b` do not both occur |
| `exactly(a, n)`, `at_most(a, n)`, `at_least(a, n)` | `a` occurs that many times |
| `starts_with(a, ...)`, `ends_with(a, ...)` | the first (last) event is one of them |
| `within(a, b, max_time)` | every `a` is followed by a `b` within `max_time` |
| `four_eyes(a, b)` | no resource performs both `a` and `b` in the case |

`always_before` and `always_after` speak about *every* occurrence and pass when `a` is
absent; `eventually_follows` and `directly_follows` ask for *one* occurrence. Negate with
`~`, and build an implication from the pieces:

```python
>>> paid_means_examined = ~r.at_least("pay compensation", 1) | r.at_least("examine casually", 1)
>>> paid_means_examined
(~at_least(pay compensation, 1) | at_least(examine casually, 1))
>>> paid_means_examined.holds(log).tolist()
[True, True, True, True, True, True]

```

`within` needs timestamps and `four_eyes` needs resources; on a log without them they
raise `MissingRoleError` with the call that fixes it. All other rules work on order-only
logs. An activity the log does not contain is treated as "never happens". Where a rule
expects the activity to occur (`at_least("decdie", 1)`, the trigger of
`always_before("decdie", ...)`), it says so once with a `MissingActivityWarning` that
suggests the closest names, so a typing error does not pass as a rule that always holds.
Rules that forbid an activity (`never_follows`, `never_together`, `at_most(x, 0)`,
`exactly(x, 0)`, `~starts_with(x)`) stay quiet when it is absent: that is the log
complying. `rule.expected_activities()` lists the names a rule expects. `checked.mask` is the cases × rules matrix, `checked.case_table()` has one row per
case.

## Time

`temporal_profile` learns, for every ordered pair of activities, the mean and the standard
deviation of the time between them. `temporal_deviations` flags the pairs of events of a
case whose distance lies more than `zeta` standard deviations from the mean:

```python
>>> profile = ia.conform.temporal_profile(log)
>>> profile
TemporalProfile(8 activities · 41 pairs)
>>> ia.conform.temporal_deviations(log, reference=profile, zeta=2.0).select(
...     "case_id", "source", "target", "duration", "z"
... )
case_id  source            target            duration        z
      5  register request  decide               6d 7h  2.03436
      5  check ticket      examine casually    5d 18h   2.1423
      5  check ticket      decide               6d 1h  2.55115
[3 rows × 5 columns]

```

Durations are seconds, as everywhere in intarsia; the tables carry the unit, so they print
as `6d 7h` while the columns hold plain numbers (`table.to_text(raw=True)` prints those).
`reference=` is a reference log or a ready profile; leave it out to find the outliers of a
log against itself.

The time of a profile runs between *any* two activities of a case, however many events lie
between them, from timestamp to timestamp. The duration on an arrow of a directly-follows
graph is a different quantity: it covers only events that directly follow each other and,
when the log has start timestamps, runs from the completion of the source to the start of
the target.

## In an experiment

Because every function is a piece and returns values, conformance drops into a sweep
without glue:

```python
>>> for noise in (0.0, 0.4):
...     candidate = ia.discover.inductive(log, noise=noise, variant="imf")
...     row = ia.conform.quality(log, model=candidate).row(0)
...     print(noise, round(row["fitness"], 3), round(row["precision"], 3))
0.0 1.0 0.541
0.4 0.958 0.738

```

## Next

- [Which discovery algorithm?](../tutorials/compare-algorithms.md) uses these measures to choose a model.
- [Discovering a process model](discovery.md)
- API: [intarsia.conform](../api/conform.md).
