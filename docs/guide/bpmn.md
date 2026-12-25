# BPMN

BPMN is the notation business analysts draw and modeling tools exchange. In intarsia it is a
model like the others: `ia.BPMN` can be converted from and to process trees and Petri
nets, drawn, and saved as BPMN 2.0 XML that Camunda Modeler, bpmn.io, Signavio and
similar tools open.

```python
>>> import intarsia as ia
>>> log = ia.datasets.request_handling()
>>> model = log | ia.discover.inductive() | ia.convert.to_bpmn()
>>> model
BPMN(8 tasks · 10 gateways · 24 flows)

```

From here the usual three things are one call each:

```python
>>> diagram = model.plot(title="Request handling")        # or ia.plot.bpmn(model, ...)
>>> import tempfile, pathlib
>>> folder = pathlib.Path(tempfile.mkdtemp())
>>> ia.io.write_bpmn(model, folder / "requests.bpmn")     # opens in a BPMN modeler
>>> ia.conform.fitness(log, model=ia.convert.to_petri(model))
1.0

```

## The model

A `BPMN` holds **nodes** (`BPMNNode`: an id, a kind, a name) and **sequence flows**
(`BPMNFlow`: an id, a source, a target, optionally a name). It is immutable and hashable,
like a process tree: build it once, derive changed copies.

| kind | what it is | how intarsia executes it |
|---|---|---|
| `start`, `end` | start and end event | where a case begins and ends |
| `task` | a task; `name` is the activity | one event; a task without a name is a silent step |
| `exclusive` | exclusive gateway (×) | one incoming flow continues on one outgoing flow |
| `parallel` | parallel gateway (+) | waits for all incoming flows, continues on all outgoing |
| `event_based` | event-based gateway | like `exclusive`: one branch is taken |
| `intermediate` | intermediate event | a silent step |
| `inclusive` | inclusive gateway (○) | carried and drawn, but not executable |

Node fields `subtype` (`"userTask"`, `"serviceTask"`, a trigger such as `"timer"`) and
`lane` are kept and written back; they do not change the behaviour.

```python
>>> order = ia.BPMN(
...     [
...         ("start", "start"),
...         ("register", "task", "register"),
...         ("split", "exclusive"),
...         ("pay", "task", "pay"),
...         ("reject", "task", "reject"),
...         ("join", "exclusive"),
...         ("end", "end"),
...     ],
...     [
...         ("start", "register"),
...         ("register", "split"),
...         ("split", "pay", "accepted"),
...         ("split", "reject"),
...         ("pay", "join"),
...         ("reject", "join"),
...         ("join", "end"),
...     ],
...     name="Order",
... )
>>> order
BPMN('Order': 3 tasks · 2 gateways · 7 flows)
>>> order.activities
('pay', 'register', 'reject')
>>> [flow.target for flow in order.outgoing("split")]
['pay', 'reject']
>>> order.flow("flow3")
BPMNFlow('flow3', 'split' -> 'pay', 'accepted')

```

Construction refuses what is no diagram at all (a duplicate id, a flow to a node that
does not exist, a flow into a start event). Whether the diagram is a well-formed process
is a separate question, answered by `problems()`:

```python
>>> order.problems()
()
>>> broken = ia.BPMN([("s", "start"), ("a", "task", "a"), ("e", "end")], [("s", "a")])
>>> broken.problems()
("start event 's' cannot reach an end event", "task 'a' has no outgoing flow", "end event 'e' has no incoming flow")

```

Two models are equal when they have the same nodes and flows, whatever the order and the
process name. `to_dict` / `from_dict`, pickling, `map_labels`, `to_table()` (one row per
flow) and `node_table()` work as for the other models.

```python
>>> order.map_labels({"pay": "settle"}).activities
('register', 'reject', 'settle')
>>> ia.BPMN.from_dict(order.to_dict()) == order
True

```

## Converting

`ia.convert.to_bpmn` accepts every control-flow model.

**From a process tree** the translation is exact and block-structured: a choice becomes a
pair of exclusive gateways, parallelism a pair of parallel gateways, a loop an exclusive
join before and an exclusive split after its body. Silent steps become plain flows (a
skip around a task), and neighbouring gateways of one kind are merged: below, the join of
the choice and the join that opens the loop are one gateway.

```python
>>> tree = ia.seq("a", ia.xor("b", ia.tau()), ia.loop("c", "d"))
>>> skip = ia.convert.to_bpmn(tree)
>>> skip
BPMN(4 tasks · 3 gateways · 10 flows)
>>> [node.name for node in skip.tasks]
['a', 'b', 'c', 'd']

```

**From a DFG** every activity becomes a task, with an exclusive split after an activity
that has several successors and an exclusive join before one with several predecessors.
The diagram accepts the paths of the graph; it says nothing about parallelism.

```python
>>> ia.convert.to_bpmn(ia.discover.dfg(log))
BPMN(8 tasks · 11 gateways · 29 flows)

```

**From a Petri net** places become flows and transitions tasks. The net must be a
workflow net in the plain sense: arcs of weight 1, one token in one place to start and one
token in one place to finish, no transition without input or output, no dangling place.
Free-choice nets always convert. In a net that is not free-choice a choice depends on a
second token, which an exclusive gateway cannot see; such a net converts only if intarsia can
show, by playing the diagram through, that it never takes a branch it cannot finish.

```python
>>> l1 = ia.datasets.simple("L1")
>>> ia.convert.to_bpmn(ia.discover.heuristics(l1))
BPMN(5 tasks · 4 gateways · 12 flows)
>>> try:
...     ia.convert.to_bpmn(ia.discover.alpha(l1))
... except ia.ModelError as error:
...     print(str(error)[:95])
to_bpmn(PetriNet): the net is not free-choice: place 'p1' offers a choice, but its transition '

```

**Back again.** `to_petri(bpmn)` gives the net that defines the behaviour of the diagram:
one place per flow, one transition per node. `to_tree(bpmn)` folds a block-structured
diagram into a process tree and says so when the diagram is not block-structured.
`to_dfg(bpmn)` gives the directly-follows graph of its behaviour.

```python
>>> ia.convert.to_petri(skip)
PetriNet(5 places · 6 transitions (2 silent) · 12 arcs)
>>> ia.convert.to_tree(skip)
ProcessTree(->('a', X(tau, 'b'), *('c', 'd')))
>>> try:
...     ia.convert.to_tree(ia.convert.to_bpmn(ia.discover.dfg(l1)))
... except ia.ModelError as error:
...     print(str(error)[:44])
to_tree: the BPMN model is not block-structu

```

All of these keep the language: a trace is accepted by the tree exactly when it is
accepted by the diagram and by its net. The test suite checks this on random trees in
both directions.

Conformance checking and simulation work on the net of the diagram:

```python
>>> net = ia.convert.to_petri(model)
>>> ia.conform.fitness(log, model=net)
1.0

```

## Drawing

`ia.plot.bpmn(model)` (or `model.plot()`) returns an `intarsia.viz.Diagram` in BPMN notation:
a thin ring for the start event and a thick one for the end event, rounded boxes for
tasks, diamonds with × and + for gateways. Flows run at right angles, leave a splitting
gateway at the corner that points to the branch, and loop back below the nodes they pass.

```python
ia.plot.bpmn(model)
```

![Request handling as BPMN](../assets/diagrams/bpmn.svg)

```python
>>> diagram = ia.plot.bpmn(model, title="Request handling")
>>> diagram.save(folder / "requests.svg")
>>> down = ia.plot.bpmn(model, direction="TB", theme="dark")

```

A tree, a DFG or a net can be passed directly; it is converted first. Numbers per
activity color the tasks, the way `ia.plot.petri_net` does:

```python
>>> counts = {name: sum(name in trace for trace in log.to_traces()) for name in model.activities}
>>> shaded = ia.plot.bpmn(
...     model,
...     node_values=counts,
...     node_labels={name: f"{n} cases" for name, n in counts.items()},
...     value_title="Cases",
...     highlight=["decide"],
... )

```

`node_values`, `node_labels` and `highlight` take activity names or node ids.

## BPMN 2.0 files

```python
>>> ia.io.write_bpmn(model, folder / "requests.bpmn")
>>> ia.io.read_bpmn(folder / "requests.bpmn") == model
True
>>> ia.write(model, folder / "again.bpmn")           # by extension, also .bpmn.gz
>>> ia.read(folder / "again.bpmn") == model
True

```

A written file contains the process and the diagram interchange part (`BPMNDI`): the
position of every shape and the waypoints of every flow, from intarsia's own layout, with the
customary sizes. Tools open it as drawn. Writing the same model twice gives the same
bytes. `layout=False` leaves the diagram part out, `direction="TB"` turns it.

`read_bpmn` reads files of any modeler, with namespaces and prefixes in any form. The
layout in the file is not read. What intarsia has no counterpart for is never dropped
silently:

| in the file | what happens |
|---|---|
| tasks of every type, call activities, collapsed subprocesses | a `task`, the type in `subtype` |
| exclusive, parallel, inclusive, event-based gateways | the gateway kinds |
| start, end, intermediate events and their triggers | the event kinds, the trigger in `subtype` |
| lanes | the `lane` of their nodes |
| conditions on flows | not evaluated (the flow keeps its name) |
| data objects, annotations, associations, documentation, extensions | ignored: they route nothing |
| an expanded subprocess with one start and one end event | taken apart into the process, with a **warning** |
| terminate end event, loop and multi-instance markers | read as plain, with a **warning** |
| several processes (pools) | the first one, or `process="..."`, with a **warning** |
| boundary events, event subprocesses, complex gateways, anything else a flow is attached to | `ParseError` |

```python
>>> import io
>>> text = """<bpmn:definitions xmlns:bpmn="http://www.omg.org/spec/BPMN/20100524/MODEL">
...   <bpmn:process id="p" name="Claims">
...     <bpmn:startEvent id="s"/>
...     <bpmn:userTask id="t" name="check claim"/>
...     <bpmn:boundaryEvent id="late" name="too late" attachedToRef="t"/>
...     <bpmn:endEvent id="e"/>
...     <bpmn:sequenceFlow id="f1" sourceRef="s" targetRef="t"/>
...     <bpmn:sequenceFlow id="f2" sourceRef="t" targetRef="e"/>
...   </bpmn:process>
... </bpmn:definitions>"""
>>> try:
...     ia.io.read_bpmn(io.BytesIO(text.encode()))
... except ia.ParseError as error:
...     print(str(error)[:60])
<BytesIO>: the boundary event 'too late' interrupts or accom
>>> line = '    <bpmn:boundaryEvent id="late" name="too late" attachedToRef="t"/>\n'
>>> claims = ia.io.read_bpmn(io.BytesIO(text.replace(line, "").encode()))
>>> claims, claims.node("t").subtype
(BPMN('Claims': 1 task · 0 gateways · 2 flows), 'userTask')

```

Files are read with the standard library's XML parser. A file that declares a document
type (`<!DOCTYPE ...>`) is refused, so no entity is ever expanded and nothing is fetched.

## What is not there yet

* Inclusive gateways are carried, drawn and written, but have no execution semantics:
  `to_petri` refuses them.
* Lanes are kept on the nodes and written to the file, but not drawn as bands.
* Conditions, data and timers are not interpreted; BPMN here is control flow.

## Next

- [Discovering a process model](discovery.md): where a model comes from.
- [Checking conformance](conformance.md): how well it describes the log. Every `model=` takes a BPMN
  diagram directly.
- [Process diagrams](visualization.md): the other pictures.
