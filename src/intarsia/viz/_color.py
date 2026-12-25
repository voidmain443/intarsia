"""Colors: parsing, mixing in OKLab, and WCAG contrast."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import NamedTuple

from intarsia.viz._errors import RenderError

__all__ = [
    "Color",
    "ColorLike",
    "contrast_ratio",
    "darken",
    "lighten",
    "luminance",
    "mix",
    "normalize_paint",
    "parse_color",
    "readable_text_color",
    "to_hex",
    "with_alpha",
]

_CSS_COLORS = """
aliceblue:f0f8ff antiquewhite:faebd7 aqua:00ffff aquamarine:7fffd4 azure:f0ffff beige:f5f5dc
bisque:ffe4c4 black:000000 blanchedalmond:ffebcd blue:0000ff blueviolet:8a2be2 brown:a52a2a
burlywood:deb887 cadetblue:5f9ea0 chartreuse:7fff00 chocolate:d2691e coral:ff7f50
cornflowerblue:6495ed cornsilk:fff8dc crimson:dc143c cyan:00ffff darkblue:00008b darkcyan:008b8b
darkgoldenrod:b8860b darkgray:a9a9a9 darkgreen:006400 darkgrey:a9a9a9 darkkhaki:bdb76b
darkmagenta:8b008b darkolivegreen:556b2f darkorange:ff8c00 darkorchid:9932cc darkred:8b0000
darksalmon:e9967a darkseagreen:8fbc8f darkslateblue:483d8b darkslategray:2f4f4f
darkslategrey:2f4f4f darkturquoise:00ced1 darkviolet:9400d3 deeppink:ff1493 deepskyblue:00bfff
dimgray:696969 dimgrey:696969 dodgerblue:1e90ff firebrick:b22222 floralwhite:fffaf0
forestgreen:228b22 fuchsia:ff00ff gainsboro:dcdcdc ghostwhite:f8f8ff gold:ffd700
goldenrod:daa520 gray:808080 green:008000 greenyellow:adff2f grey:808080 honeydew:f0fff0
hotpink:ff69b4 indianred:cd5c5c indigo:4b0082 ivory:fffff0 khaki:f0e68c lavender:e6e6fa
lavenderblush:fff0f5 lawngreen:7cfc00 lemonchiffon:fffacd lightblue:add8e6 lightcoral:f08080
lightcyan:e0ffff lightgoldenrodyellow:fafad2 lightgray:d3d3d3 lightgreen:90ee90 lightgrey:d3d3d3
lightpink:ffb6c1 lightsalmon:ffa07a lightseagreen:20b2aa lightskyblue:87cefa
lightslategray:778899 lightslategrey:778899 lightsteelblue:b0c4de lightyellow:ffffe0 lime:00ff00
limegreen:32cd32 linen:faf0e6 magenta:ff00ff maroon:800000 mediumaquamarine:66cdaa
mediumblue:0000cd mediumorchid:ba55d3 mediumpurple:9370db mediumseagreen:3cb371
mediumslateblue:7b68ee mediumspringgreen:00fa9a mediumturquoise:48d1cc mediumvioletred:c71585
midnightblue:191970 mintcream:f5fffa mistyrose:ffe4e1 moccasin:ffe4b5 navajowhite:ffdead
navy:000080 oldlace:fdf5e6 olive:808000 olivedrab:6b8e23 orange:ffa500 orangered:ff4500
orchid:da70d6 palegoldenrod:eee8aa palegreen:98fb98 paleturquoise:afeeee palevioletred:db7093
papayawhip:ffefd5 peachpuff:ffdab9 peru:cd853f pink:ffc0cb plum:dda0dd powderblue:b0e0e6
purple:800080 rebeccapurple:663399 red:ff0000 rosybrown:bc8f8f royalblue:4169e1
saddlebrown:8b4513 salmon:fa8072 sandybrown:f4a460 seagreen:2e8b57 seashell:fff5ee sienna:a0522d
silver:c0c0c0 skyblue:87ceeb slateblue:6a5acd slategray:708090 slategrey:708090 snow:fffafa
springgreen:00ff7f steelblue:4682b4 tan:d2b48c teal:008080 thistle:d8bfd8 tomato:ff6347
turquoise:40e0d0 violet:ee82ee wheat:f5deb3 white:ffffff whitesmoke:f5f5f5 yellow:ffff00
yellowgreen:9acd32
"""
_NAMED: dict[str, str] = dict(item.split(":") for item in _CSS_COLORS.split())
_FUNC = re.compile(r"rgba?\(([^()]*)\)")


class Color(NamedTuple):
    """An sRGB color with channels and alpha in ``0..1``.

    Examples
    --------
    >>> from intarsia.viz import Color
    >>> Color(1.0, 0.0, 0.0).hex
    '#ff0000'
    >>> Color(1.0, 0.0, 0.0, 0.5).hex
    '#ff000080'
    """

    r: float
    g: float
    b: float
    a: float = 1.0

    @property
    def rgb_hex(self) -> str:
        """``#rrggbb``, ignoring alpha."""
        return "#" + "".join(f"{_byte(c):02x}" for c in self[:3])

    @property
    def hex(self) -> str:
        """``#rrggbb``, or ``#rrggbbaa`` when the color is translucent."""
        alpha = _byte(self.a)
        return self.rgb_hex if alpha == 255 else f"{self.rgb_hex}{alpha:02x}"


ColorLike = str | Sequence[float]
"""A CSS color string, or a sequence of 3 or 4 channels in ``0..1`` (such as `Color`)."""


def _byte(channel: float) -> int:
    return round(min(1.0, max(0.0, channel)) * 255)


def _bad(value: object) -> RenderError:
    return RenderError(
        f"{value!r} is not a color. Use '#rgb', '#rrggbb', '#rrggbbaa', 'rgb(r, g, b)', "
        "'rgba(r, g, b, a)', a CSS color name, or a tuple of 3 or 4 floats in 0..1."
    )


def parse_color(color: ColorLike, /) -> Color:
    """Read a color from any supported notation.

    Raises
    ------
    RenderError
        If ``color`` is not a color.

    Examples
    --------
    >>> from intarsia.viz import parse_color
    >>> parse_color("#f00")
    Color(r=1.0, g=0.0, b=0.0, a=1.0)
    >>> parse_color("rgba(0, 0, 255, 0.5)").a
    0.5
    """
    if isinstance(color, Color):
        return color
    if not isinstance(color, str):
        try:
            channels = [float(c) for c in color]
        except (TypeError, ValueError):
            raise _bad(color) from None
        if len(channels) not in (3, 4) or not all(0.0 <= c <= 1.0 for c in channels):
            raise _bad(color)
        return Color(*channels)
    text = color.strip().lower()
    if text == "transparent":
        return Color(0.0, 0.0, 0.0, 0.0)
    if text in _NAMED:
        text = "#" + _NAMED[text]
    if re.fullmatch(r"#(?:[0-9a-f]{3,4}|[0-9a-f]{6}|[0-9a-f]{8})", text):
        digits = text[1:]
        if len(digits) < 6:
            digits = "".join(d * 2 for d in digits)
        return Color(*(int(digits[i : i + 2], 16) / 255 for i in range(0, len(digits), 2)))
    match = _FUNC.fullmatch(text)
    if match:
        parts = [p for p in re.split(r"[\s,/]+", match[1].strip()) if p]
        try:
            if len(parts) in (3, 4):
                scale = [255.0, 255.0, 255.0, 1.0]
                values = [
                    float(p[:-1]) / 100 if p.endswith("%") else float(p) / s
                    for p, s in zip(parts, scale, strict=False)
                ]
                if all(0.0 <= v <= 1.0 for v in values):
                    return Color(*values)
        except ValueError:
            pass
    raise _bad(color)


def to_hex(color: ColorLike, /) -> str:
    """Canonical ``#rrggbb`` (or ``#rrggbbaa``) form of a color.

    Examples
    --------
    >>> from intarsia.viz import to_hex
    >>> to_hex("RebeccaPurple"), to_hex((0, 0, 0, 0.5))
    ('#663399', '#00000080')
    """
    return parse_color(color).hex


def normalize_paint(color: ColorLike | None, /) -> str | None:
    """Canonical hex, or ``None`` for ``None``, ``"none"`` and fully transparent colors."""
    if color is None or (isinstance(color, str) and color.strip().lower() == "none"):
        return None
    parsed = parse_color(color)
    return parsed.hex if parsed.a > 0 else None


# ----------------------------------------------------------------------------- OKLab


def _linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _gamma(c: float) -> float:
    c = min(1.0, max(0.0, c))
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def to_oklab(color: ColorLike, /) -> tuple[float, float, float]:
    """OKLab coordinates (perceptual lightness and two opponent axes) of a color."""
    r, g, b = (_linear(c) for c in parse_color(color)[:3])
    l_ = math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m_ = math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s_ = math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return (
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    )


def _from_oklab(lab: tuple[float, float, float], alpha: float) -> Color:
    light, a, b = lab
    l3 = (light + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m3 = (light - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s3 = (light - 0.0894841775 * a - 1.2914855480 * b) ** 3
    return Color(
        _gamma(4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3),
        _gamma(-1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3),
        _gamma(-0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3),
        alpha,
    )


def mix(first: ColorLike, second: ColorLike, /, amount: float = 0.5) -> str:
    """Blend two colors perceptually (in OKLab).

    Parameters
    ----------
    first, second
        The colors to blend.
    amount
        Share of ``second``: 0 gives ``first``, 1 gives ``second``. Clamped to ``0..1``.

    Examples
    --------
    >>> from intarsia.viz import mix
    >>> mix("#000000", "#ffffff", 0.0), mix("#000000", "#ffffff", 0.5)
    ('#000000', '#636363')
    """
    a, b = parse_color(first), parse_color(second)
    t = min(1.0, max(0.0, amount))
    if t == 0.0 or a == b:
        return a.hex
    if t == 1.0:
        return b.hex
    x, y = to_oklab(a), to_oklab(b)
    lab = (x[0] + (y[0] - x[0]) * t, x[1] + (y[1] - x[1]) * t, x[2] + (y[2] - x[2]) * t)
    return _from_oklab(lab, a.a + (b.a - a.a) * t).hex


def lighten(color: ColorLike, /, amount: float = 0.2) -> str:
    """Move a color toward white by ``amount`` (``0..1``), keeping its alpha.

    Examples
    --------
    >>> from intarsia.viz import lighten
    >>> lighten("#257de0", 1.0)
    '#ffffff'
    """
    parsed = parse_color(color)
    return mix(parsed, Color(1.0, 1.0, 1.0, parsed.a), amount)


def darken(color: ColorLike, /, amount: float = 0.2) -> str:
    """Move a color toward black by ``amount`` (``0..1``), keeping its alpha.

    Examples
    --------
    >>> from intarsia.viz import darken
    >>> darken("#3366cc", 0.2)
    '#234a97'
    """
    parsed = parse_color(color)
    return mix(parsed, Color(0.0, 0.0, 0.0, parsed.a), amount)


def with_alpha(color: ColorLike, alpha: float, /) -> str:
    """The same color with its alpha replaced.

    Examples
    --------
    >>> from intarsia.viz import with_alpha
    >>> with_alpha("#257de0", 0.5)
    '#257de080'
    """
    if not 0.0 <= alpha <= 1.0:
        raise RenderError(f"alpha must be between 0 and 1, got {alpha!r}.")
    return parse_color(color)._replace(a=alpha).hex


def luminance(color: ColorLike, /) -> float:
    """WCAG relative luminance (0 for black, 1 for white), ignoring alpha.

    Examples
    --------
    >>> from intarsia.viz import luminance
    >>> luminance("#ffffff"), luminance("#000000")
    (1.0, 0.0)
    >>> round(luminance("#3366cc"), 3)
    0.146
    """
    r, g, b = (_linear(c) for c in parse_color(color)[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(first: ColorLike, second: ColorLike, /) -> float:
    """WCAG 2 contrast ratio, from 1 (identical) to 21 (black on white).

    Examples
    --------
    >>> from intarsia.viz import contrast_ratio
    >>> round(contrast_ratio("black", "white"), 1)
    21.0
    """
    hi, lo = sorted((luminance(first), luminance(second)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def readable_text_color(
    background: ColorLike, /, *, dark: ColorLike = "#191919", light: ColorLike = "#ffffff"
) -> str:
    """The better of two inks on ``background``, guaranteed to reach WCAG AA (4.5:1).

    When neither ``dark`` nor ``light`` reaches 4.5:1, pure black or white is used, one of
    which always does.

    Examples
    --------
    >>> from intarsia.viz import readable_text_color
    >>> readable_text_color("#cce3fd"), readable_text_color("#0e3d7e")
    ('#191919', '#ffffff')
    """
    for candidates in ((dark, light), ("#000000", "#ffffff")):
        best = max(candidates, key=lambda ink: contrast_ratio(background, ink))
        if contrast_ratio(background, best) >= 4.5:
            break
    return to_hex(best)
