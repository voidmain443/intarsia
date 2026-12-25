"""Late-bound plotting shared by all process models (internal)."""

from __future__ import annotations

from typing import Any, ClassVar

from intarsia.core._lazy import resolve_feature
from intarsia.core._pipe import Pipeable

__all__ = ["Plottable"]


class Plottable(Pipeable):
    """Mixin giving a model ``plot()`` and a notebook SVG repr.

    Models are also :class:`~intarsia.core.Pipeable`: ``model | f`` is ``f(model)``.

    The drawing code lives in ``intarsia.plot``; models only know the *name* of the function
    that draws them (``_plot_function``), which is called as ``function(model, **kwargs)``.

    Contract for ``intarsia.plot`` authors: the returned figure object should offer
    ``_repr_svg_()`` or ``to_svg()`` returning an SVG string (or be that string), so that
    models render inline in notebooks.
    """

    __slots__ = ()
    _plot_function: ClassVar[str]

    def plot(self, **kwargs: Any) -> Any:
        """Draw the model with ``intarsia.plot`` and return the figure.

        Keyword arguments are passed to the drawing function
        (``intarsia.plot.process_map``, ``petri_net`` or ``process_tree``).

        Raises
        ------
        FeatureNotAvailableError
            If ``intarsia.plot`` is not part of this build.
        """
        purpose = f"{type(self).__name__}.plot()"
        return resolve_feature("intarsia.plot", self._plot_function, purpose=purpose)(
            self, **kwargs
        )

    def _repr_svg_(self) -> str | None:
        """SVG for notebooks, or ``None`` (falling back to ``repr``) if drawing fails."""
        try:
            figure = self.plot()
            if isinstance(figure, str):
                return figure
            for method in ("_repr_svg_", "to_svg"):
                render = getattr(figure, method, None)
                if callable(render):
                    svg = render()
                    return svg if isinstance(svg, str) else None
        except Exception:
            return None
        return None
