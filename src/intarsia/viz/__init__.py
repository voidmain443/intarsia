"""Rendering: a small scene graph, an SVG and a matplotlib backend, themes and scales.

This package draws shapes and knows nothing about process models or layout::

    from intarsia.viz import Diagram, Rect, Scene, Text

    scene = Scene(
        140,
        56,
        [
            Rect(10, 10, 120, 36, radius=8, fill="white", stroke="#c2c2c2"),
            Text(70, 28, "주문 접수", anchor="middle", baseline="middle"),
        ],
    )
    Diagram(scene).save("box.svg")

SVG output, text measurement, colors, scales and themes need NumPy only. PNG, PDF and
drawing into figures use matplotlib (``pip install "intarsia[plot]"``).
"""

from intarsia.viz._color import (
    Color,
    ColorLike,
    contrast_ratio,
    darken,
    lighten,
    luminance,
    mix,
    parse_color,
    readable_text_color,
    to_hex,
    with_alpha,
)
from intarsia.viz._diagram import Diagram
from intarsia.viz._errors import RenderError
from intarsia.viz._legend import categorical_legend, color_legend, width_legend
from intarsia.viz._scales import (
    CategoricalScale,
    DivergingScale,
    SequentialScale,
    WidthScale,
    format_number,
)
from intarsia.viz._scene import (
    DEFAULT_FONT,
    Arrow,
    Circle,
    Element,
    Ellipse,
    Group,
    Meta,
    Path,
    Polygon,
    Rect,
    Scene,
    Shadow,
    Shape,
    Text,
    bounds,
)
from intarsia.viz._text import TextSize, measure_text, truncate_text, wrap_text
from intarsia.viz._theme import (
    Theme,
    available_themes,
    get_theme,
    mpl_rcparams,
    mpl_style,
    set_theme,
    theme,
)

__all__ = [
    "DEFAULT_FONT",
    "Arrow",
    "CategoricalScale",
    "Circle",
    "Color",
    "ColorLike",
    "Diagram",
    "DivergingScale",
    "Element",
    "Ellipse",
    "Group",
    "Meta",
    "Path",
    "Polygon",
    "Rect",
    "RenderError",
    "Scene",
    "SequentialScale",
    "Shadow",
    "Shape",
    "Text",
    "TextSize",
    "Theme",
    "WidthScale",
    "available_themes",
    "bounds",
    "categorical_legend",
    "color_legend",
    "contrast_ratio",
    "darken",
    "format_number",
    "get_theme",
    "lighten",
    "luminance",
    "measure_text",
    "mix",
    "mpl_rcparams",
    "mpl_style",
    "parse_color",
    "readable_text_color",
    "set_theme",
    "theme",
    "to_hex",
    "truncate_text",
    "width_legend",
    "with_alpha",
    "wrap_text",
]
