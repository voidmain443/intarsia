"""One way to write any picture to a file."""

from __future__ import annotations

import os
import sys
from pathlib import Path as FilePath
from typing import TYPE_CHECKING, Any, Protocol, cast, overload

from intarsia.core import PieceFactory, import_optional
from intarsia.viz import Diagram, RenderError, get_theme
from intarsia.viz._html import InteractiveDiagram
from intarsia.viz._mpl import quiet_glyphs

if TYPE_CHECKING:
    from intarsia.core import Piece

__all__ = ["save"]

_DPI = 192.0  # twice the nominal 96, as `Diagram.save`: sharp on high-density screens
_MATPLOTLIB = (".png", ".pdf", ".svg", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".eps", ".ps")


def _save(
    picture: Any,
    /,
    *,
    path: str | os.PathLike[str],
    close: bool = True,
    dpi: float | None = None,
    scale: float = 1.0,
    transparent: bool = False,
) -> FilePath:
    """Write a picture to a file and return the path; the suffix chooses the format.

    One call for everything `intarsia.plot` draws: a `Diagram` (process map, net, tree, ...),
    an `Animation`, and the matplotlib ``Axes`` or ``Figure`` of a chart. It works as the
    last step of a pipeline, with the path given by name.

    Parameters
    ----------
    picture
        A `Diagram`, an `Animation`, the interactive form of a diagram, matplotlib
        ``Axes`` (the whole figure they belong to is saved) or a matplotlib ``Figure``.
    path
        Where to write. Diagrams: ``.svg``, ``.html`` (interactive), ``.png``, ``.pdf``.
        Animations: ``.svg`` (animated image), ``.html`` (with a player). Charts: any
        format of matplotlib, such as ``.png``, ``.svg`` or ``.pdf``. Missing folders are
        not created.
    close
        Close a matplotlib figure after saving it, so that drawing charts in a loop does
        not pile up open figures. Pass ``False`` to keep working with the figure.
    dpi
        Resolution of raster output. By default 192, twice the nominal size.
    scale
        Multiplies the nominal size of a diagram.
    transparent
        Leave out the background of a chart (diagrams always carry their theme's
        background).

    Returns
    -------
    pathlib.Path
        The file that was written.

    Raises
    ------
    RenderError
        If the picture is something else, or the format does not suit it.
    OptionalDependencyError
        For PNG or PDF of a diagram when matplotlib is not installed.

    Notes
    -----
    A chart is saved with the background its figure was drawn with (the theme's) and
    cropped to its content. SVG and PDF output of a chart carries no date, so the same
    chart gives the same file.

    Examples
    --------
    >>> import intarsia as ia, tempfile, pathlib
    >>> log = ia.datasets.request_handling()
    >>> folder = pathlib.Path(tempfile.mkdtemp())
    >>> ia.plot.save(ia.plot.process_map(log), folder / "map.svg").name
    'map.svg'
    >>> (log | ia.plot.process_map() | ia.plot.save(path=folder / "map.html")).name
    'map.html'
    """
    target = FilePath(path)
    suffix = target.suffix.lower()
    if dpi is not None and not 0 < dpi < float("inf"):
        raise RenderError(f"dpi must be a positive number, got {dpi!r}.")
    if isinstance(picture, Diagram):
        picture.save(target, dpi=dpi or _DPI, scale=scale)
        return target
    if isinstance(picture, InteractiveDiagram):
        if suffix not in (".html", ".htm"):
            raise RenderError(
                f"Cannot save an interactive diagram as {target.name!r}: use a name ending "
                "in .html, or save the diagram itself for .svg, .png or .pdf."
            )
        target.write_text(picture.to_html(), encoding="utf-8", newline="\n")
        return target
    animation = sys.modules.get("intarsia.plot._animate")
    if animation is not None and isinstance(picture, animation.Animation):
        picture.save(target)
        return target
    figure = _figure(picture)
    if figure is None:
        raise RenderError(
            f"save() writes a Diagram, an Animation, or the Axes or Figure of a chart, got "
            f"{type(picture).__name__}."
        )
    if suffix not in _MATPLOTLIB:
        raise RenderError(
            f"Cannot save a chart as {target.name!r}: use a name ending in .png, .svg or "
            ".pdf (or another format of matplotlib)."
        )
    mpl = import_optional("matplotlib", purpose="Saving a chart")
    metadata: dict[str, Any] | None = None
    if suffix == ".svg":
        metadata = {"Date": None}
    elif suffix == ".pdf":
        metadata = {"CreationDate": None}
    face = "none" if transparent else figure.get_facecolor()
    with mpl.rc_context({"svg.hashsalt": "intarsia"}), quiet_glyphs(known=True):
        figure.savefig(
            target,
            dpi=dpi or _DPI,
            facecolor=face,
            edgecolor="none",
            bbox_inches="tight",
            pad_inches=get_theme().spacing / 72 * 1.5,
            metadata=metadata,
        )
    if close:
        pyplot = sys.modules.get("matplotlib.pyplot")
        if pyplot is not None:
            pyplot.close(figure)
        else:
            figure.clear()
    return target


def _figure(picture: Any) -> Any:
    """The matplotlib figure of ``picture``, or ``None`` if it is not a chart."""
    figure_module = sys.modules.get("matplotlib.figure")
    if figure_module is None:  # nothing of matplotlib exists yet in this process
        return None
    if isinstance(picture, figure_module.Figure):
        return picture
    owner = getattr(picture, "figure", None)
    if isinstance(owner, figure_module.SubFigure):
        owner = owner.figure
    return owner if isinstance(owner, figure_module.Figure) else None


class _Save(Protocol):
    """How ``save`` is called: with the path second, by name, or deferred in a pipeline."""

    @overload
    def __call__(
        self,
        picture: Any,
        path: str | os.PathLike[str],
        /,
        *,
        close: bool = True,
        dpi: float | None = None,
        scale: float = 1.0,
        transparent: bool = False,
    ) -> FilePath: ...
    @overload
    def __call__(
        self,
        picture: Any,
        /,
        *,
        path: str | os.PathLike[str],
        close: bool = True,
        dpi: float | None = None,
        scale: float = 1.0,
        transparent: bool = False,
    ) -> FilePath: ...
    @overload
    def __call__(
        self,
        /,
        *,
        path: str | os.PathLike[str],
        close: bool = True,
        dpi: float | None = None,
        scale: float = 1.0,
        transparent: bool = False,
    ) -> Piece[Any, FilePath]: ...


class _SaveFactory(PieceFactory[Any, Any, FilePath]):
    """A piece whose eager call also takes the path as second positional argument."""

    def __call__(self, /, *args: Any, **kwargs: Any) -> Any:
        if len(args) == 2 and "path" not in kwargs:
            return super().__call__(args[0], path=args[1], **kwargs)
        return super().__call__(*args, **kwargs)


_save.__name__ = _save.__qualname__ = "save"
save = cast("_Save", _SaveFactory(_save))
