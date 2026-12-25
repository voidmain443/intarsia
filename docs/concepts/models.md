# The models

A process model says which orders of activities are possible. intarsia has five kinds, from the
plain picture to the strict one. All are ordinary Python objects: they print, compare, save to
JSON and draw themselves.

```python
import intarsia as ia

log = ia.EventLog.from_text("abcd*3, acbd*2, aed")
```

## Directly-follows graph (`DFG`)

Which activity came directly after which, and how often. It describes the log and is the basis
of a process map. It does not know about concurrency: `b` before `c` and `c` before `b` look
like a loop.

```python
graph = ia.discover.dfg(log)
print(graph)
graph.edges["b", "c"], graph.edges["c", "b"]
```

```output
DFG(5 activities · 8 edges · 6 cases)
(3, 2)
```

A DFG carries any number of layers of values, for example the median duration of each step.

## Heuristics net

A DFG that was cleaned: only steps with enough evidence that one activity *depends* on the
other are kept. Useful for noisy logs.

```python
ia.discover.heuristics(log)
```

```output
HeuristicsNet(5 activities · 6 dependencies · 6 cases)
```

## Process tree

A nested description with four operators: sequence `->`, exclusive choice `X`, concurrency `+`
and loop `*`. A process tree is always *sound*: it can neither get stuck nor leave work behind.

```python
tree = ia.discover.inductive(log)
print(tree)
```

```output
->('a', X(+('b', 'c'), 'e'), 'd')
```

You can also write one yourself, which is the usual way to describe a process for a
[simulation](../tutorials/ab-test.md):

```python
mine = ia.seq("a", ia.xor(ia.par("b", "c"), "e"), "d")
mine == tree
```

```output
True
```

```python
ia.plot.process_tree(tree)
```

![The process tree](../assets/concepts/tree.svg)

## Petri net

The classic model of the field: *places* hold tokens, a *transition* (an activity) consumes
tokens from the places before it and produces tokens after it. Petri nets express concurrency
exactly, and [conformance checking](../tutorials/compare-algorithms.md) works on them.

```python
net = ia.convert.to_petri(tree)
ia.plot.petri_net(net)
```

![The same model as a Petri net](../assets/concepts/net.svg)

## BPMN

The notation that business analysts draw. A process tree converts exactly, and `.bpmn` files open in
modeling tools ([more](../guide/bpmn.md)).

```python
ia.convert.to_bpmn(tree)
```

```output
BPMN(5 tasks · 4 gateways · 12 flows)
```

## Which one?

| You want to | Use |
|---|---|
| look at a log, talk about it | `DFG`, drawn as a process map |
| see the main structure of a noisy log | `HeuristicsNet` |
| describe or discover a well-formed model | `ProcessTree` |
| check conformance, use textbook algorithms | `PetriNet` |

`ia.convert.to_petri` turns any of the others into a Petri net, `ia.convert.to_dfg` any of them
into a graph. [Discovering a process model](../guide/discovery.md) describes the algorithms.
