"""`Diagram`: what plotting functions return."""

from __future__ import annotations

import os
import sys
from pathlib import Path as FilePath
from typing import TYPE_CHECKING

from intarsia.core import import_optional
from intarsia.viz._errors import RenderError
from intarsia.viz._html import InteractiveDiagram, render_html
from intarsia.viz._scene import Scene
from intarsia.viz._svg import render_svg

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["Diagram"]

_PIXELS_PER_INCH = 96.0  # CSS pixels, so SVG and matplotlib output have the same size


class Diagram:
    """A finished drawing that can be shown, saved or embedded in a matplotlib figure.

    In a notebook it displays itself as SVG.

    Parameters
    ----------
    scene
        What to draw.

    Examples
    --------
    >>> from intarsia.viz import Diagram, Rect, Scene
    >>> diagram = Diagram(Scene(120, 40, [Rect(10, 10, 100, 20, fill="#257de0")]))
    >>> diagram
    Diagram(120 x 40)
    >>> diagram.to_svg().startswith("<svg")
    True
    """

    __slots__ = ("_scene",)

    def __init__(self, scene: Scene, /) -> None:
        if not isinstance(scene, Scene):
            raise RenderError(f"Diagram needs a Scene, got {type(scene).__name__}.")
        self._scene = scene

    @property
    def scene(self) -> Scene:
        """The scene graph behind the drawing."""
        return self._scene

    @property
    def width(self) -> float:
        """Width in pixels."""
        return self._scene.width

    @property
    def height(self) -> float:
        """Height in pixels."""
        return self._scene.height

    def __repr__(self) -> str:
        return f"Diagram({self.width:g} x {self.height:g})"

    def __eq__(self, other: object) -> bool:
        return self._scene == other._scene if isinstance(other, Diagram) else NotImplemented

    def __hash__(self) -> int:
        return hash((Diagram, self._scene))

    # ----------------------------------------------------------------------- SVG

    def to_svg(self, *, scale: float = 1.0, responsive: bool = False) -> str:
        """The drawing as an SVG document (needs no optional package).

        The same diagram always gives exactly the same string.

        Parameters
        ----------
        scale
            Multiplies the nominal ``width`` and ``height``.
        responsive
            Let the image shrink to the width of the page that contains it.
        """
        return render_svg(self._scene, scale=_check_scale(scale), responsive=responsive)

    def _repr_svg_(self) -> str:
        return self.to_svg(responsive=True)

    # ---------------------------------------------------------------------- HTML

    def to_html(self, *, full: bool = True, title: str | None = None) -> str:
        """The drawing as interactive HTML: one self-contained string.

        Hovering a node or an edge shows the numbers behind it and emphasizes what it is
        connected to; a click pins that; Ctrl or \u2318 with the wheel (or a pinch) zooms
        around the pointer, dragging pans and a double click resets the view. A plain
        wheel scrolls the page the map sits in. Nothing is loaded from the network.
        Without scripts the static picture is shown.

        Parameters
        ----------
        full
            A complete HTML document. ``False`` gives a fragment to put into a page of
            your own; several fragments on one page do not disturb each other.
        title
            Title of the document. By default the title of the diagram.
        """
        return render_html(self._scene, full=full, title=title)

    def interactive(self) -> InteractiveDiagram:
        """This diagram as an object that a notebook displays as interactive HTML.

        A `Diagram` itself keeps displaying as a static SVG.
        """
        return InteractiveDiagram(self._scene)

    # ---------------------------------------------------------------- matplotlib

    def draw(self, ax: Axes | None = None, *, scale: float | None = 1.0) -> Axes:
        """Draw into matplotlib axes and return them.

        The axes get an equal aspect ratio and no frame. One rule decides the size: the
        diagram is drawn at its own size (12 px text is 9 pt, as in a figure of the
        diagram alone) whenever the axes have room for it, centered in them, and shrinks
        as one unit, text and line widths included, only when it does not fit. It never
        grows and is never cut off. When shrinking makes the smallest text smaller than
        5 pt, a warning says so and names a ``figsize`` that gives the diagram its room.

        Parameters
        ----------
        ax
            Where to draw. By default a new pyplot figure of the diagram's size.
        scale
            Multiplies the size the diagram keeps. ``None`` fills the axes instead,
            whatever their size, without a warning: for a poster, or a thumbnail.

        Examples
        --------
        A map beside a chart; the figure is as tall as the map needs:

        >>> import matplotlib.pyplot as plt
        >>> import intarsia as ia
        >>> log = ia.datasets.request_handling()
        >>> fig, (left, right) = plt.subplots(1, 2, figsize=(13, 7.5))
        >>> _ = ia.plot.process_map(log, ax=left)
        >>> _ = ia.plot.dotted_chart(log, ax=right)
        >>> plt.close(fig)
        """
        import_optional("matplotlib", purpose="Diagram.draw()")
        from intarsia.viz._mpl import draw_scene

        if ax is None:
            import matplotlib.pyplot as plt

            figure = plt.figure(figsize=self._inches(1.0), facecolor=self._facecolor())
            ax = figure.add_axes((0.0, 0.0, 1.0, 1.0))
        draw_scene(self._scene, ax, scale=scale)
        return ax

    def to_figure(self, *, scale: float = 1.0) -> Figure:
        """A new matplotlib figure holding only this diagram.

        The figure is not registered with pyplot, so it needs no closing.
        """
        import_optional("matplotlib", purpose="Diagram.to_figure()")
        from matplotlib.figure import Figure

        figure = Figure(figsize=self._inches(_check_scale(scale)), facecolor=self._facecolor())
        self.draw(figure.add_axes((0.0, 0.0, 1.0, 1.0)), scale=None)
        return figure

    def _inches(self, scale: float) -> tuple[float, float]:
        return self.width * scale / _PIXELS_PER_INCH, self.height * scale / _PIXELS_PER_INCH

    def _facecolor(self) -> str:
        background = self._scene.background
        return background if isinstance(background, str) else "none"

    # -------------------------------------------------------------------- output

    def save(self, path: str | os.PathLike[str], *, dpi: float = 192.0, scale: float = 1.0) -> None:
        """Write the drawing to a file; the extension chooses the format.

        Parameters
        ----------
        path
            ``.svg`` is written directly, ``.html`` (or ``.htm``) is the interactive page
            of `to_html`. ``.png`` and ``.pdf`` need matplotlib.
        dpi
            Resolution of PNG output. At 96 one scene pixel becomes one image pixel; the
            default doubles that for sharp results on high-density screens.
        scale
            Multiplies the nominal size, in every format.

        Raises
        ------
        OptionalDependencyError
            For PNG and PDF when matplotlib is not installed.
        RenderError
            For any other extension.
        """
        target = FilePath(path)
        suffix = target.suffix.lower()
        if suffix not in (".svg", ".html", ".htm", ".png", ".pdf"):
            raise RenderError(
                f"Cannot save a diagram as {target.name!r}: use a name ending in .svg, .png "
                "or .pdf, or in .html for the interactive page."
            )
        _check_scale(scale)
        if not 0 < dpi < float("inf"):
            raise RenderError(f"dpi must be a positive number, got {dpi!r}.")
        if suffix == ".svg":
            target.write_text(self.to_svg(scale=scale), encoding="utf-8", newline="\n")
            return
        if suffix in (".html", ".htm"):
            target.write_text(self.to_html(), encoding="utf-8", newline="\n")
            return
        mpl = import_optional("matplotlib", purpose=f"Saving a diagram as {suffix}")
        figure = self.to_figure(scale=scale)
        # No timestamp in PDFs, and no cropping from the user's rcParams.
        metadata = {"CreationDate": None} if suffix == ".pdf" else None
        with mpl.rc_context({"savefig.bbox": None}):
            figure.savefig(target, dpi=dpi, facecolor=figure.get_facecolor(), metadata=metadata)

    def show(self) -> None:
        """Display the drawing: inline in a notebook, otherwise in a matplotlib window."""
        ipython = sys.modules.get("IPython")
        shell = ipython.get_ipython() if ipython is not None else None
        if shell is not None and getattr(shell, "kernel", None) is not None:
            import_optional("IPython.display").display(self)
            return
        import_optional("matplotlib", purpose="Diagram.show() outside a notebook")
        import matplotlib.pyplot as plt

        self.draw()
        plt.show()


def _check_scale(scale: float) -> float:
    if not 0 < scale < float("inf"):
        raise RenderError(f"scale must be a positive number, got {scale!r}.")
    return scale
