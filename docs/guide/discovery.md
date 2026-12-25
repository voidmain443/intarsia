# Discovering a process model

`intarsia.discover` turns an event log into a model, `intarsia.convert` turns one model into
another. Every function is a *piece*: call it on a log, or leave the log out to get a step
for a pipeline.

```python
>>> import intarsia as ia
>>> log = ia.datasets.simple("L1")
>>> log.to_variants()
{('a', 'b', 'c', 'd'): 3, ('a', 'c', 'b', 'd'): 2, ('a', 'e', 'd'): 1}

```

## Which algorithm?

| You want | Use | You get |
|---|---|---|
| a first look at what follows what | `discover.dfg`, `discover.process_map` | `DFG` |
| a readable map of a messy log | `discover.process_map`, `discover.heuristics` | `DFG`, `HeuristicsNet` |
| a model that is guaranteed to be sound | `discover.inductive` | `ProcessTree` |
| the textbook algorithm, for teaching | `discover.alpha` | `PetriNet` |
| to compare a log with a model | `discover.footprints` | `Footprints` |

When in doubt, start with `process_map` to look at the log and use `inductive` for a model
you want to check conformance against.

## Directly-follows graph and process map

`dfg` counts how often one activity directly follows another. With timestamps it also
carries the time on each edge (seconds): from one event to the next, or, when the log has
start timestamps, the wait from the completion of one activity to the start of the next,
with the service time of the activities as separate layers on the nodes.

```python
>>> graph = ia.discover.dfg(log)
>>> graph
DFG(5 activities · 8 edges · 6 cases)
>>> graph.edges["a", "b"]
3
>>> ia.discover.dfg(log, case_frequency=True).edge_metrics["case_frequency"]["a", "b"]
3.0

```

A real log gives a graph with too many edges to read. `process_map` has the two sliders
known from commercial tools: `activities` keeps that share of the activities (the most
frequent ones), `paths` that share of the edges (the strongest ones). Removing an activity
does not cut its cases in two: its neighbours become directly connected. No activity is
ever left dangling: every activity stays reachable from a start and can reach an end, even
with `paths=0.0`.

```python
>>> requests = ia.datasets.request_handling()
>>> ia.discover.dfg(requests)
DFG(8 activities · 15 edges · 6 cases)
>>> simple = ia.discover.process_map(requests, activities=0.6, paths=0.0)
>>> simple
DFG(5 activities · 5 edges · 6 cases)
>>> round(1 - sum(simple.edge_metrics["path_share"].values()), 2)  # share of steps hidden
0.48

```

```python
ia.plot.process_map(simple)
```

![The simplified map](../assets/diagrams/discover_map.svg)

The result is an ordinary `DFG`; the metric layers `event_share` (activities) and
`path_share` (edges) say how much of the log each remaining element stands for.

## Footprints

The footprint matrix sorts every pair of activities into one of four relations: `→`
(causes), `←` (is caused by), `∥` (both orders occur) and `#` (never next to each other).

```python
>>> fp = ia.discover.footprints(log)
>>> fp
   a  b  c  d  e
a  #  →  →  #  →
b  ←  #  ∥  →  #
c  ←  ∥  #  →  #
d  #  ←  ←  #  ←
e  ←  #  #  →  #
start: a · end: d
>>> fp.relation("b", "c") == ia.discover.PARALLEL
True

```

`footprints` also accepts a model, so a log and a model can be compared directly:

```python
>>> tree = ia.discover.inductive(log)
>>> ia.discover.footprints(tree) == fp
True

```

`fp.to_table()` gives the matrix as an `ia.Table`, `fp.matrix()` as a NumPy array.

## Alpha

The alpha algorithm builds a Petri net straight from the footprints. It is the classic
first algorithm of the field and a good teaching example, but it assumes a complete log
without noise and cannot express every process.

```python
>>> net = ia.discover.alpha(log)
>>> net
PetriNet(6 places · 5 transitions · 14 arcs)
>>> net.is_workflow_net()
True

```

`variant="plus"` (alpha+) additionally handles loops of length one (`a b b c`) and of
length two (`a b c b d`), which the classic algorithm gets wrong:

```python
>>> loops = ia.EventLog.from_text("ac, abc, abbc")
>>> len(ia.discover.alpha(loops).preset("b"))  # classic: b is not connected at all
0
>>> len(ia.discover.alpha(loops, variant="plus").preset("b"))
1

```

Neither variant filters noise: one stray trace changes the net. For real data use the
heuristics miner or the inductive miner with `noise`.

## Heuristics miner

The heuristics miner looks at frequencies. For every pair it computes a dependency value
between -1 and 1,

    dependency(a, b) = (|a > b| - |b > a|) / (|a > b| + |b > a| + 1)

and keeps the pairs above `dependency_threshold`. Many observations in one direction give a
value near 1; a single stray observation gives 0.5, which the default threshold rejects
(thresholds are exclusive).

```python
>>> net = ia.discover.heuristics(log)
>>> net
HeuristicsNet(5 activities · 6 dependencies · 6 cases)
>>> net.to_table()
source  target  frequency  dependency
a       b               3        0.75
a       c               2    0.666667
a       e               1         0.5
b       d               2    0.666667
c       d               3        0.75
e       d               1         0.5
[6 rows × 4 columns]

```

`b` and `c` follow each other in both orders, so neither depends on the other and the
edges between them are gone. (`a → e` survives with 0.5 because every activity keeps its
best incoming and outgoing dependency; `all_connected=False` turns that off.)

Noise disappears:

```python
>>> noisy = ia.EventLog.from_text("abcd*50, acbd, abcdc, ad")
>>> len(ia.discover.dfg(noisy).edges)
8
>>> sorted(ia.discover.heuristics(noisy).edges)
[('a', 'b'), ('b', 'c'), ('c', 'd')]

```

| Parameter | Meaning |
|---|---|
| `dependency_threshold=0.5` | a dependency must be stronger than this |
| `loop_one_threshold=0.5`, `loop_two_threshold=0.5` | the same for `a a` and `a b a` loops |
| `min_edge_count=1` | a dependency needs at least this many observations |
| `relative_to_best=None` | if set, also keep only dependencies within this distance of an activity's best one |
| `all_connected=True` | every activity keeps its best predecessor and successor |
| `and_threshold=0.65` | how often two successors must occur together to count as concurrent |
| `bindings=True` | replay the log to count split and join patterns |

The bindings tell a choice from concurrency: after `a`, five cases did both `b` and `c`,
one did `e`.

```python
>>> sorted((sorted(targets), n) for targets, n in net.output_bindings["a"].items())
[(['b', 'c'], 5), (['e'], 1)]

```

Long-distance dependencies are not mined.

## Inductive miner

The inductive miner splits the log recursively: it looks for a cut of the activities into
parts that are in a choice, a sequence, concurrent or a loop, splits the log accordingly
and continues with each part. The result is a process tree, which is sound by construction.

```python
>>> print(ia.discover.inductive(log))
->('a', X(+('b', 'c'), 'e'), 'd')

```

Read it as: `a`, then either `b` and `c` in any order or `e`, then `d`. The operators are
`->` sequence, `X` exclusive choice, `+` concurrency and `*` loop (first child is the body,
the others redo it); `tau` is a silent step.

```python
ia.plot.process_tree(ia.discover.inductive(log))
```

![The process tree](../assets/diagrams/discover_tree.svg)

Three guarantees hold for the default (`noise=0.0`, `variant="im"`):

- **fitness**: the tree can replay every trace of the log;
- **soundness**: the tree has no deadlocks, and each activity occurs exactly once in it;
- **rediscoverability**: if the log comes from a tree without duplicate activities, silent
  steps or loops whose body may start and end with the same activity, and shows every
  directly-follows pair, the miner returns that tree.

The result does not depend on the order of the cases.

### Noise

With `noise > 0` (IMf) infrequent behaviour is filtered before looking for a cut: an edge
is ignored when it is weaker than `noise` times the strongest edge leaving the same
activity. Traces that do not fit the chosen cut are repaired rather than dropped.

```python
>>> messy = ia.EventLog.from_text("abcd*90, acbd*5, abxcd*2, ad*3")
>>> print(ia.discover.inductive(messy))
->('a', X(tau, +('b', ->(X(tau, 'x'), 'c'))), 'd')
>>> print(ia.discover.inductive(messy, noise=0.1))
->('a', 'b', 'c', 'd')

```

The filtered model no longer fits every trace, and a rare activity (here `x`) may vanish.

### Large logs

`variant="imd"` works on the directly-follows graph only. It needs one pass over the log
and then time independent of the log size, so it handles hundreds of millions of events,
but it guarantees less: the model allows every directly-follows pair of the log, yet not
necessarily every trace, and where the default variant can still find structure it may
fall back to a loop over all activities. A `DFG` can be mined directly:

```python
>>> print(ia.discover.inductive(ia.discover.dfg(log)))
->('a', X(+('b', 'c'), 'e'), 'd')

```

`variant="imf"` is the same as `"im"` with a `noise` you choose; it exists for readability.

## Converting models

```python
>>> tree = ia.discover.inductive(log)
>>> net = ia.convert.to_petri(tree)
>>> net
PetriNet(8 places · 7 transitions (2 silent) · 16 arcs)
>>> system = ia.convert.reachability_graph(net)
>>> system
TransitionSystem(8 states · 9 steps · 1 final)
>>> sorted(system.traces(max_length=6))
[('a', 'b', 'c', 'd'), ('a', 'c', 'b', 'd'), ('a', 'e', 'd')]

```

| Function | From | To |
|---|---|---|
| `convert.to_petri` | `ProcessTree`, `DFG`, `HeuristicsNet` | `PetriNet` with the same language (a workflow net) |
| `convert.to_bpmn` | `ProcessTree`, `DFG`, most `PetriNet`s | [`BPMN`](bpmn.md) for business readers and modeling tools |
| `convert.to_dfg` | `ProcessTree`, `PetriNet`, `HeuristicsNet` | `DFG` of what the model allows (all frequencies 1) |
| `convert.reduce_tree` | `ProcessTree` | the smallest equivalent tree in normal form |
| `convert.reduce_petri` | `PetriNet` | a smaller net with the same language |
| `convert.reachability_graph` | `PetriNet` | `TransitionSystem` of all reachable markings |

`to_petri` already reduces its result (`reduce=False` keeps the raw translation).
`reachability_graph` raises `ModelError` when the net has more than `max_states` markings,
which is also what happens for an unbounded net.

```python
>>> verbose = ia.ProcessTree.parse("->('a', ->('b', tau), X('c', X('d', 'e')))")
>>> print(ia.convert.reduce_tree(verbose))
->('a', 'b', X('c', 'd', 'e'))

```

## Pipelines

Pieces chain with `|`, and a chain is itself a reusable step:

```python
>>> mine = ia.discover.inductive(noise=0.2) | ia.convert.to_petri()
>>> mine
inductive(noise=0.2) | to_petri()
>>> log | mine
PetriNet(8 places · 7 transitions (2 silent) · 16 arcs)

```

## Empty logs

`dfg` and `footprints` describe a log and return an empty result for an empty log. The
pieces that build a model (`process_map`, `alpha`, `heuristics`, `inductive`) raise
`EmptyLogError`, because there is no model of nothing.

## Next

- [Checking conformance](conformance.md): is the model any good?
- [BPMN](bpmn.md): show the model in the notation of business analysts.
- [Which discovery algorithm?](../tutorials/compare-algorithms.md): choose with numbers.
- API: [intarsia.discover](../api/discover.md), [intarsia.convert](../api/convert.md).
