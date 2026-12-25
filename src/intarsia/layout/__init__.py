"""Graph layout in pure Python and NumPy: geometry in, geometry out, no drawing.

The layout engines turn node sizes and edges into node positions and edge routes:

- :func:`layered`: the Sugiyama method for directed graphs (process maps, Petri nets).
- :func:`tree`: tidy trees (process trees).
- :func:`circular`, :func:`force`: small extras for networks without a flow direction.

All of them take :class:`NodeSpec` and :class:`EdgeSpec` objects and return a
:class:`Layout`. Nothing here depends on a rendering backend or on Graphviz.

>>> from intarsia.layout import EdgeSpec, NodeSpec, layered
>>> result = layered([NodeSpec("a", 80, 36), NodeSpec("b", 80, 36)], [EdgeSpec("a", "b")])
>>> result.nodes["a"].y < result.nodes["b"].y
True
"""

from intarsia.layout._layered import layered
from intarsia.layout._simple import circular, force
from intarsia.layout._tree import tree
from intarsia.layout._types import (
    Direction,
    EdgeRoute,
    EdgeSpec,
    Layout,
    LayoutError,
    NodeBox,
    NodeSpec,
    Point,
    Shape,
)

__all__ = [
    "Direction",
    "EdgeRoute",
    "EdgeSpec",
    "Layout",
    "LayoutError",
    "NodeBox",
    "NodeSpec",
    "Point",
    "Shape",
    "circular",
    "force",
    "layered",
    "tree",
]
