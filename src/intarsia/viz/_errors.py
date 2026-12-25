"""Errors raised by the rendering layer."""

from __future__ import annotations

from intarsia.core import IntarsiaError

__all__ = ["RenderError"]


class RenderError(IntarsiaError, ValueError):
    """A shape, color, scale, theme or output format was specified incorrectly."""
