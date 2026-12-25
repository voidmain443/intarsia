"""Private debug helper: draw a :class:`Layout` with matplotlib to judge it by eye.

Not part of the public interface and not a renderer: ``intarsia.viz`` draws for users.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

from intarsia.layout._types import EdgeSpec, Layout, NodeSpec

__all__ = ["draw"]


def draw(
    layout: Layout,
    path: str | Path,
    *,
    nodes: Iterable[NodeSpec] = (),
    edges: Iterable[EdgeSpec] = (),
    texts: Mapping[str, str] | None = None,
    scale: float = 1.0,
    show_control: bool = False,
) -> Path:
    """Write a PNG of ``layout`` to ``path`` and return the path.

    ``nodes`` supplies the shapes, ``edges`` the label sizes (drawn as boxes) and edge
    weights (stroke widths), ``texts`` the captions (default: the node ids).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon
    from matplotlib.patches import PathPatch as Patch
    from matplotlib.path import Path as MplPath

    shapes = {v.id: v.shape for v in nodes}
    specs = list(edges)
    width, height = max(layout.width, 1.0), max(layout.height, 1.0)
    fig = plt.figure(figsize=(width / 72 * scale, height / 72 * scale), dpi=144)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    heaviest = max((e.weight for e in specs), default=1.0) or 1.0
    for i, route in enumerate(layout.edges):
        spec = specs[i] if i < len(specs) else None
        codes = [MplPath.MOVETO] + [MplPath.CURVE4] * (len(route.points) - 1)
        lw = 0.9 + 2.4 * ((spec.weight / heaviest) ** 0.5 if spec else 0.0)
        color = "#b4532a" if route.reversed else "#4a5568"
        ax.add_patch(
            Patch(
                MplPath(route.points, codes), fill=False, lw=lw * scale, ec=color, capstyle="round"
            )
        )
        (x1, y1), (x2, y2) = route.points[-2], route.points[-1]
        dx, dy = x2 - x1, y2 - y1
        norm = (dx * dx + dy * dy) ** 0.5 or 1.0
        dx, dy = dx / norm, dy / norm
        size = 6.5 + lw
        ax.add_patch(
            Polygon(
                [
                    (x2, y2),
                    (x2 - dx * size - dy * size * 0.38, y2 - dy * size + dx * size * 0.38),
                    (x2 - dx * size + dy * size * 0.38, y2 - dy * size - dx * size * 0.38),
                ],
                closed=True,
                fc=color,
                ec=color,
                lw=0.5,
            )
        )
        if show_control:
            ax.plot(*zip(*route.points, strict=True), ".", ms=2, color="#e53e3e")
        if route.label is not None and spec is not None:
            lx, ly = route.label
            ax.add_patch(
                FancyBboxPatch(
                    (lx - spec.label_width / 2, ly - spec.label_height / 2),
                    spec.label_width,
                    spec.label_height,
                    boxstyle="round,pad=0,rounding_size=2",
                    fc="white",
                    ec="#cbd5e0",
                    lw=0.5,
                )
            )
            caption = spec.key if spec.key is not None else f"{spec.weight:g}"
            ax.text(
                lx, ly, caption, ha="center", va="center", fontsize=6.5 * scale, color="#2d3748"
            )
    for name, box in layout.nodes.items():
        if shapes.get(name, "rect") == "ellipse":
            ax.add_patch(
                Ellipse((box.x, box.y), box.width, box.height, fc="#ebf4ff", ec="#2b6cb0", lw=1.2)
            )
        else:
            ax.add_patch(
                FancyBboxPatch(
                    (box.left, box.top),
                    box.width,
                    box.height,
                    boxstyle="round,pad=0,rounding_size=5",
                    fc="#f7fafc",
                    ec="#2d3748",
                    lw=1.2,
                )
            )
        caption = name if texts is None else texts.get(name, "")
        ax.text(
            box.x, box.y, caption, ha="center", va="center", fontsize=8 * scale, color="#1a202c"
        )
    out = Path(path)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out
