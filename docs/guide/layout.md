# Graph layout

`intarsia.layout` turns "these boxes, these arrows" into coordinates. It is pure Python and
NumPy: no Graphviz binary, no rendering backend. Geometry in, geometry out; drawing is the
job of `intarsia.viz`, and the ready-made diagrams (`intarsia.plot.process_map`, `petri_net`,
`process_tree`) sit on top of both.

| Function | For | Method |
|---|---|---|
| `layered` | process maps, Petri nets, any directed graph | Sugiyama: ranks, orders, coordinates, routes |
| `tree` | process trees, forests | tidy tree (Reingold–Tilford tradition) |
| `circular` | small networks | nodes on a circle |
| `force` | small networks (handover of work) | Fruchterman–Reingold plus overlap removal |

## The interface

```python
from intarsia.layout import EdgeSpec, NodeSpec, layered

nodes = [
    NodeSpec("start", 26, 26, shape="ellipse", rank="min"),
    NodeSpec("register", 110, 38),
    NodeSpec("check", 90, 38),
    NodeSpec("decide", 90, 38),
    NodeSpec("end", 26, 26, shape="ellipse", rank="max"),
]
edges = [
    EdgeSpec("start", "register", weight=100),
    EdgeSpec("register", "check", weight=100, label_width=30, label_height=14),
    EdgeSpec("check", "decide", weight=80, label_width=30, label_height=14),
    EdgeSpec("decide", "check", weight=20, label_width=30, label_height=14),  # a loop back
    EdgeSpec("check", "check", weight=5),  # a self-loop
    EdgeSpec("decide", "end", weight=80),
]
layout = layered(nodes, edges, direction="TB")

layout.nodes["check"]  # NodeBox(x, y, width, height): x, y are the CENTER
layout.edges[3].points  # control polygon of a piecewise cubic Bezier, source -> target
layout.edges[3].label  # (x, y) center of the reserved label box, or None
layout.edges[3].reversed  # True: drawn against the flow (it closes a cycle)
layout.width, layout.height  # size of the drawing; origin top-left, y grows downward
```

**Input.** `NodeSpec(id, width, height, shape="rect", rank=None)` and
`EdgeSpec(source, target, key=None, weight=1.0, min_len=1, label_width=0.0,
label_height=0.0)`. You measure your text and tell the layout the size of each box; units
are abstract pixels.

- `shape` is `"rect"` or `"ellipse"` and decides where edges touch the border.
- `rank="min"` pins a node to the first rank (start markers), `"max"` to the last (end
  markers), and all nodes with the same `"same:<group>"` share a rank. Pins win over edge
  directions: an edge into a `"min"` node is drawn against the flow.
- `weight` is the importance of an edge (for a process map, its frequency or a rescaled
  version of it). Heavy edges are short and straight, are the last to be reversed when a
  cycle has to be broken, and are the last to be crossed.
- `min_len` is the minimum number of ranks an edge spans (`0` allows both ends on one rank).
- `label_width`, `label_height` reserve a box on the edge. The layout makes room for it;
  it never overlaps a node or another label.
- `key` is yours: it tells parallel edges apart and is copied to the result.

**Output.** A frozen `Layout` with `nodes` (`{id: NodeBox}` in input order), `edges` (one
`EdgeRoute` per input edge, in input order), `width` and `height`. Everything is plain
floats and tuples; `layout.to_dict()` is ready for `json.dumps`.

`EdgeRoute.points` holds `3n + 1` points for `n` cubic Bezier segments: in SVG,
`M p0 C p1 p2 p3 C p4 p5 p6 ...`. The first point lies on the border of the source, the
last on the border of the target, also for edges with `reversed=True`, so an arrowhead
always belongs at `points[-1]`, pointing along `points[-2] -> points[-1]`.
`route.sample(per_segment=16)` returns points on the curve for backends without Bezier
primitives.

Errors are `intarsia.layout.LayoutError` (an `IntarsiaError` and a `ValueError`): duplicate node
ids, edges naming unknown nodes, negative sizes, unknown directions.

## `layered`

```text
layered(nodes, edges, *, direction="TB", node_sep=30.0, rank_sep=50.0, edge_sep=12.0, margin=12.0)
```

`direction` is `"TB"`, `"LR"`, `"BT"` or `"RL"`. `node_sep` is the free space between
neighbors in a rank, `edge_sep` the free space around the lane of a long edge, `margin`
the empty border. `rank_sep` is the *minimum* free space between ranks: a gap that some
edge crosses far sideways grows (by at most `0.7 * rank_sep`), so that the edge does not
run flat along the nodes.

What happens inside, and why the result looks the way it does:

1. **Components.** Disconnected parts are laid out one by one and packed in rows, tallest
   first, with small parts stacked in columns.
2. **Cycle breaking.** A weighted greedy feedback arc set (Eades, Lin and Smyth): the
   sequence starts at the sources and follows the flow, and the edges that point backward
   are reversed; then every reversed edge that can be restored without closing a cycle is
   restored, heaviest first. In a process map this reverses the rework loops, not the
   main path.
3. **Ranks.** Network simplex (Gansner, Koutsofios, North and Vo): the ranking that
   minimizes the total weighted edge length, subject to `min_len` and the pins. The
   result is optimal; the tests check it against a linear-programming oracle. Nodes with
   equal weight above and below move to the emptiest feasible rank.
4. **Labels.** If any edge has a label, every edge spans two half-ranks and each label
   becomes a box in the middle of its edge that takes part in the next two steps like a
   node. That is why labels never collide.
5. **Order.** Weighted-median sweeps with transposition, from several starting orders,
   keeping the best. A crossing costs the product of the two edge weights. On small
   graphs the result equals the brute-force optimum in practice (the test allows one
   extra crossing in one of 60 random graphs).
6. **Coordinates.** Brandes and Köpf: four alignments, compacted and balanced. Long
   edges become vertical runs. Two additions: medians are weighted, and when several
   nodes want to stand below the same node the one on the heaviest edge wins, so the
   main flow is one straight line.
7. **Routes.** Each edge is a monotone cubic spline (Fritsch and Carlson) through its
   lane: it passes every rank straight inside its own slot, so it cannot cut through a
   node, and it never overshoots, so there are no wiggles. Ports are spread along the
   node border in the order of where the edges go; an edge that runs straight on keeps
   its port exactly in line.

Special cases:

- **A pair `a -> b`, `b -> a`**: two separate curves, each with its own port and label.
- **Parallel edges**: fanned out symmetrically.
- **Self-loops**: a petal on one side of the node (right for `TB`/`BT`, bottom for
  `LR`/`RL`), nested when there are several, with the labels beside them. The node's slot
  is widened accordingly.
- **Edges inside one rank** (`"same:<group>"` pins or `min_len=0`): arcs over the rank,
  each on its own level.

The result is deterministic: the same input gives the same output, bit for bit.

### Order hints

Cycles are broken by weight: on a cycle the lightest edge is the one drawn against the
flow. When the caller knows better, a node can carry an `order` hint (any number; smaller
is earlier):

```python
from intarsia.layout import EdgeSpec, NodeSpec, layered

nodes = [NodeSpec(name, 60, 30, order=i) for i, name in enumerate("abc")]
edges = [EdgeSpec("a", "b", weight=5), EdgeSpec("b", "c", weight=2), EdgeSpec("c", "b", weight=6)]
[route.reversed for route in layered(nodes, edges).edges]  # [False, False, True]
```

On every cycle, the edges from a later to an earlier node are then the reversed ones,
whatever they weigh. An edge that lies on no cycle is never reversed, rank pins win over
hints, and cycles through nodes without a hint (or with equal hints) are broken by weight
as before. Without hints nothing changes. `intarsia.plot.process_map` uses this to draw a map
in process order.

### The straight spine

Coordinates follow Brandes and Köpf, with one addition: a segment that is the single
heaviest one at both of its ends is always aligned (the middle of a long edge is such a
segment, and so is every step of a path that carries more than anything joining or leaving
it). Where two such segments cross, the heavier one stays. The heaviest path through a
graph is therefore one straight line whenever the ranks allow it, and its port sits in the
middle of the node; with equal weights the layout stays symmetric.

### Tuning

- A process map that is too wide: shorten the labels' boxes, lower `node_sep` /
  `edge_sep`, or switch `direction`.
- Raw frequencies as weights are fine. If a few edges dominate so much that the rest of
  the map is neglected, pass `log1p(frequency)` instead.
- For Petri nets use `direction="LR"`, no weights, and smaller separations
  (`node_sep=24, rank_sep=36`).

## `tree`

```text
tree(nodes, edges, *, direction="TB", node_sep=20.0, rank_sep=40.0, margin=12.0)
```

Edges point from parent to child and must form a forest (`LayoutError` otherwise).
Children keep the order of `edges`; a parent is centered over its children; equal
subtrees are drawn equally wherever they hang; subtrees are pushed together until their
contours are `node_sep` apart; and the drawing of a mirrored tree is the mirror image.
Two refinements for process trees, whose operator nodes often have a leaf next to a large
subtree: neighboring siblings are at least 35% of the widest sibling gap apart, and a
level gap grows (by at most `rank_sep`) when its edges fan out widely. Both keep the
edges from hiding behind each other. Edges are straight lines from border to border.

## `circular` and `force`

```text
circular(nodes, edges, *, node_sep=30.0, margin=12.0)
force(nodes, edges, *, seed=0, iterations=200, node_sep=30.0, margin=12.0)
```

Small extras for networks without a flow direction. `circular` places the nodes on a
circle in input order, clockwise from the top. `force` runs a Fruchterman–Reingold
simulation (heavier edges pull harder) and then pushes overlapping boxes apart; it is
reproducible because `seed` defaults to `0` (`None` gives a different drawing each time).
In both, edges are straight, a pair `a -> b`, `b -> a` bows apart, and self-loops point
away from the center.

## Looking at a layout while developing

`intarsia.layout._debug.draw(layout, "out.png", nodes=nodes, edges=edges)` is a private
helper that draws a layout with matplotlib. It exists to judge layouts by eye; it is not a
renderer.

## Performance

`uv run python benchmarks/bench_layout.py` times synthetic process maps (three edges per
node, a label on every edge). On a laptop: 50 nodes in about 25 ms, 200 nodes and 600
edges in about 0.3 s, 500 nodes and 1500 edges in about 1.5 s. Above roughly 5,000 lane
segments the ordering step lowers its effort.

## References

- E. R. Gansner, E. Koutsofios, S. C. North, K.-P. Vo. A Technique for Drawing Directed
  Graphs. IEEE Transactions on Software Engineering 19(3), 1993.
- K. Sugiyama, S. Tagawa, M. Toda. Methods for Visual Understanding of Hierarchical
  System Structures. IEEE Transactions on Systems, Man, and Cybernetics 11(2), 1981.
- P. Eades, X. Lin, W. F. Smyth. A fast and effective heuristic for the feedback arc set
  problem. Information Processing Letters 47(6), 1993.
- U. Brandes, B. Köpf. Fast and Simple Horizontal Coordinate Assignment. Graph Drawing
  2001.
- F. N. Fritsch, R. E. Carlson. Monotone Piecewise Cubic Interpolation. SIAM Journal on
  Numerical Analysis 17(2), 1980.
- E. M. Reingold, J. S. Tilford. Tidier Drawings of Trees. IEEE Transactions on Software
  Engineering 7(2), 1981.
- C. Buchheim, M. Jünger, S. Leipert. Improving Walker's Algorithm to Run in Linear Time.
  Graph Drawing 2002.
- T. M. J. Fruchterman, E. M. Reingold. Graph Drawing by Force-directed Placement.
  Software: Practice and Experience 21(11), 1991.

## Next

- [Drawing your own diagrams](rendering.md) turns positions into a picture.
- API: [intarsia.layout](../api/layout.md).
