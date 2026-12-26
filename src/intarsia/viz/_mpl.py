"""The matplotlib backend: a scene as vector patches in data coordinates.

Everything, including text and stroke widths, is expressed in the coordinates of the scene,
so a diagram scales as one unit whatever the figure size, DPI or subplot. Text is drawn as
glyph outlines; stroke widths, which matplotlib keeps in points, are recomputed from the
axes transform each time a patch is drawn.

matplotlib is imported on first use only.
"""

from __future__ import annotations

import logging
import math
import os
import sys
import threading
import unicodedata
import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from statistics import NormalDist
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from intarsia.core import import_optional
from intarsia.viz._color import parse_color
from intarsia.viz._geometry import outline, resolve_arrows
from intarsia.viz._scene import Circle, Ellipse, Group, Path, Rect, Scene, Shape, Text
from intarsia.viz._text import LINE_HEIGHT, MIDDLE_SHIFT, is_invisible, is_wide

if TYPE_CHECKING:
    from collections.abc import Iterable

    from matplotlib.axes import Axes
    from matplotlib.backend_bases import RendererBase
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MplPath

    from intarsia.viz._scene import Element

    _Vertices = np.ndarray[Any, np.dtype[np.float64]]
    _Codes = np.ndarray[Any, np.dtype[np.uint8]]

__all__ = ["draw_scene", "installed_fonts"]

# How far a line box of the measured height reaches from the baseline, in em.
_ASCENT = LINE_HEIGHT / 2 + MIDDLE_SHIFT
_DESCENT = LINE_HEIGHT / 2 - MIDDLE_SHIFT
_SLANT = 0.2  # shear that imitates an italic face when a font has none

# Tried, after the scene's own fonts, for characters those fonts do not have.
_FALLBACK_FONTS = (
    "Apple SD Gothic Neo",
    "Malgun Gothic",
    "Noto Sans KR",
    "Noto Sans CJK KR",
    "NanumGothic",
    "Nanum Gothic",
    "NanumBarunGothic",
    "AppleGothic",
    "Gulim",
    "UnDotum",
    "Baekmuk Gulim",
    "Noto Sans CJK JP",
    "Noto Sans JP",
    "Hiragino Sans",
    "Yu Gothic",
    "Noto Sans CJK SC",
    "Noto Sans SC",
    "PingFang SC",
    "Microsoft YaHei",
    "WenQuanYi Zen Hei",
    "Arial Unicode MS",
    "DejaVu Sans",
)
_FALLBACK_KEYWORDS = ("cjk", "nanum", "gothic", "noto sans", "source han", "hei", "droid sans")
# Families that claim characters without drawing them: boxes, nothing, or colors that
# matplotlib leaves out.
_NOT_REALLY = ("last resort", "lastresort", "adobe blank", "notdef", "color")


# ---------------------------------------------------------------------------- patches


def _patch_class() -> type[PathPatch]:
    """Build `ScaledPatch` on first use, because its base class needs matplotlib."""
    from matplotlib.patches import PathPatch

    class ScaledPatch(PathPatch):
        """A patch whose stroke width and dashes are lengths in data coordinates."""

        def __init__(
            self, path: MplPath, *, data_width: float, data_dash: tuple[float, ...], **kwargs: Any
        ) -> None:
            super().__init__(path, linewidth=0.0, **kwargs)
            self._data_width = data_width
            self._data_dash = data_dash

        def draw(self, renderer: RendererBase) -> None:
            axes, figure = self.axes, self.figure
            if self._data_width > 0 and axes is not None and figure is not None:
                (x0, y0), (x1, y1) = axes.transData.transform([(0.0, 0.0), (1.0, 0.0)])
                points = float(np.hypot(x1 - x0, y1 - y0)) * 72.0 / figure.dpi
                width = self._data_width * points
                self.set_linewidth(width)
                if self._data_dash and width > 0:
                    # matplotlib multiplies dash lengths by the line width (by default).
                    unit = self._data_width if _scales_dashes() else 1.0 / points
                    self.set_linestyle((0.0, [d / unit for d in self._data_dash]))
            super().draw(renderer)

    # Importable by name (through module __getattr__), so figures can be pickled.
    ScaledPatch.__module__ = __name__
    ScaledPatch.__qualname__ = "ScaledPatch"
    return ScaledPatch


def _scales_dashes() -> bool:
    import matplotlib as mpl

    return bool(mpl.rcParams["lines.scale_dashes"])


def __getattr__(name: str) -> Any:
    if name == "ScaledPatch":
        cls = _patch_class()
        globals()[name] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ------------------------------------------------------------------------------ fonts


class _Face(NamedTuple):
    family: str
    weight: str
    style: str
    slant: float  # shear to apply because the family has no italic


class _Outline(NamedTuple):
    """Glyph outlines of one line at 1 em, y up, starting at x = 0 on the baseline."""

    vertices: _Vertices
    codes: _Codes
    advance: float


@lru_cache(maxsize=1)
def installed_fonts() -> dict[str, tuple[frozenset[bool], frozenset[bool]]]:
    """Installed families, with the available ``bold`` and ``italic`` states of each."""
    from matplotlib import font_manager

    seen: dict[str, tuple[set[bool], set[bool]]] = {}
    for entry in font_manager.fontManager.ttflist:
        weight = entry.weight
        if isinstance(weight, str):
            weight = font_manager.weight_dict.get(weight, 400)
        bolds, italics = seen.setdefault(entry.name, (set(), set()))
        bolds.add(weight >= 600)
        italics.add(entry.style != "normal")
    return {name: (frozenset(b), frozenset(i)) for name, (b, i) in seen.items()}


def _properties(face: _Face) -> FontProperties:
    from matplotlib.font_manager import FontProperties

    return FontProperties(family=[face.family], weight=face.weight, style=face.style)  # type: ignore[arg-type]


def _charmap(face: _Face) -> frozenset[int]:
    """The characters of a face."""
    return _read_charmap(face, _additions.get(face.family, 0))


@lru_cache(maxsize=512)
def _read_charmap(face: _Face, additions: int) -> frozenset[int]:
    from matplotlib.font_manager import findfont, get_font

    # The probe asks for faces that may not exist (a bold of a family with one weight);
    # matplotlib logs each miss, which says nothing to the reader of a picture.
    logger = logging.getLogger("matplotlib.font_manager")
    level = logger.level
    logger.setLevel(logging.ERROR)
    try:
        font = get_font(findfont(_properties(face), fallback_to_default=False))
        return frozenset(font.get_charmap())
    except (OSError, RuntimeError, ValueError):  # unreadable or vanished font file
        return frozenset()
    finally:
        logger.setLevel(level)


@lru_cache(maxsize=256)
def _faces(family: str, bold: bool, italic: bool) -> _Face | None:
    """The face of ``family`` closest to the request, or ``None`` if not installed."""
    styles = installed_fonts().get(family)
    if styles is None:
        return None
    bolds, italics = styles
    slant = _SLANT if italic and True not in italics else 0.0
    return _Face(
        family,
        "bold" if bold and True in bolds else "normal",
        "italic" if italic and not slant else "normal",
        slant,
    )


def _candidates(fonts: tuple[str, ...], bold: bool) -> Iterator[str]:
    """Families to look for a glyph in, best first.

    The one rule for which fonts are tried: diagrams ask it for every character
    (`_face_for`), charts for the characters that their own fonts lack (`chart_fonts`).
    `_face_for` tries every other family (`_other_families`) after these.
    """
    available = installed_fonts()
    named = [name for name in dict.fromkeys((*fonts, *_FALLBACK_FONTS)) if name in available]
    if bold:  # prefer a family with a real bold face over a fake one
        yield from (name for name in named if True in available[name][0])
    yield from named
    for name in sorted(available):
        if any(word in name.lower() for word in _FALLBACK_KEYWORDS):
            yield name


@lru_cache(maxsize=8192)
def _face_for(char: str, fonts: tuple[str, ...], bold: bool, italic: bool) -> _Face | None:
    known = installed_fonts()
    face = _first_with(char, _candidates(fonts, bold), bold, italic)
    if face is None:
        _find_new_fonts()
        if installed_fonts() is not known:
            face = _first_with(char, _candidates(fonts, bold), bold, italic)
    if face is None:  # any font is better than an empty box
        others = (name for name, codes in _other_families() if ord(char) in codes)
        face = _first_with(char, others, bold, italic)
    return face


def _first_with(char: str, families: Iterable[str], bold: bool, italic: bool) -> _Face | None:
    for family in families:
        face = _faces(family, bold, italic)
        if face is not None and ord(char) in _charmap(face):
            return face
    return None


@lru_cache(maxsize=1)
def _other_families() -> list[tuple[str, frozenset[int]]]:
    """The installed families that `_candidates` does not list by itself, with their characters.

    Every font file is opened once, by its path: asking matplotlib for the best match of each
    family, as `_charmap` does, takes many times longer on a computer with hundreds of them.
    """
    from matplotlib import font_manager

    skipped = {*_FALLBACK_FONTS}
    families: dict[str, tuple[str, int]] = {}
    for entry in font_manager.fontManager.ttflist:
        name = entry.name.lower()
        if entry.name not in skipped and not any(
            word in name for word in (*_FALLBACK_KEYWORDS, *_NOT_REALLY)
        ):
            families.setdefault(entry.name, (entry.fname, getattr(entry, "index", 0)))
    known = installed_fonts()
    codes: dict[tuple[str, int], frozenset[int]] = {}
    for name, (path, index) in families.items():
        if name in known and (path, index) not in codes:
            # From matplotlib 3.11 on, a file is known by all of its faces, not by the first.
            where: Any = font_manager.FontPath(path, index) if index else path
            try:
                codes[path, index] = frozenset(font_manager.get_font(where).get_charmap())
            except (OSError, RuntimeError, ValueError):  # unreadable or vanished font file
                codes[path, index] = frozenset()
    return [(name, codes[families[name]]) for name in sorted(families) if name in known]


def system_font_files() -> list[str]:
    """The font files of this computer, as matplotlib would find them if it looked now.

    The only place that searches the real system; tests replace it to imitate another one.
    """
    from matplotlib import font_manager

    if os.environ.get("MPL_IGNORE_SYSTEM_FONTS"):  # matplotlib 3.11 obeys it, 3.8 does not
        return []
    if sys.platform != "darwin":  # folders and fontconfig; on Windows the registry
        return font_manager.findSystemFonts()
    # Without arguments matplotlib would run `system_profiler`, which takes seconds. Beyond
    # these folders it knows the fonts that macOS downloads on request.
    assets = "/System/Library/AssetsV2"
    try:
        loaded = [e.path for e in os.scandir(assets) if "MobileAsset_Font" in e.name]
    except OSError:
        loaded = []
    folders = [*font_manager.X11FontDirectories, *font_manager.OSXFontDirectories, *loaded]
    return font_manager.findSystemFonts(folders)


_searched = False  # whether this process has looked for fonts that matplotlib does not know
_search_lock = threading.RLock()  # a second thread waits for the result instead of warning
_additions: dict[str, int] = {}  # how often files were added to a family


def _find_new_fonts() -> None:
    """Tell matplotlib about fonts installed since it last looked.

    matplotlib scans the system once and keeps the result in a file that later processes
    read, so by itself it never sees a font installed after its first use. This looks once
    per process, and only when a character is missing. `installed_fonts` returns a new
    object if anything was found.
    """
    global _searched
    if _searched:
        return
    with _search_lock:
        if not _searched:
            try:
                _add_unknown_fonts()
            finally:
                _searched = True


def _add_unknown_fonts() -> None:
    from matplotlib import font_manager

    manager = font_manager.fontManager
    known = {os.path.normcase(entry.fname) for entry in manager.ttflist}
    before = len(manager.ttflist)
    for path in sorted(system_font_files()):
        if os.path.normcase(path) not in known:
            try:
                manager.addfont(path)
            except Exception:  # color fonts, damaged files: matplotlib raises all kinds
                continue
    families = {entry.name for entry in manager.ttflist[before:]}
    for name in families:
        _additions[name] = _additions.get(name, 0) + 1
    if families:  # the characters of all other families stay known: reading them is slow
        for cached in (installed_fonts, _faces, _face_for, _line_outline, _other_families):
            cached.cache_clear()


def chart_fonts(fonts: Iterable[str]) -> list[str]:
    """The ``font.family`` of a chart: what matplotlib may use for text nobody has seen yet.

    The installed families of ``fonts`` and DejaVu Sans, then the families that diagrams use
    for Korean, Japanese and Chinese. `fonts_for` adds what a certain text needs beyond that.
    Listing every family of the rule instead would make matplotlib open all of them, and
    a full set of Noto fonts is more than a hundred files.
    """
    stack = list(dict.fromkeys([*available(fonts), "DejaVu Sans"]))
    for char in "가あ中门":  # Korean, Japanese, Chinese in both scripts
        if not _drawn_by(char, stack, bold=False):
            face = _face_for(char, tuple(stack), False, False)
            if face is not None:
                stack.append(face.family)
    return stack


def fonts_for(text: str, fonts: Sequence[str], *, bold: bool = False) -> list[str]:
    """``fonts``, followed by the families that diagrams would use for the rest of ``text``.

    matplotlib takes each character from the first family that has it, so the added families
    draw nothing but what ``fonts`` lack. Warns, once, about a character that no font has.
    """
    stack = list(fonts)
    if text.isascii():
        return stack
    for char in dict.fromkeys(text):
        if char.isspace() or _drawn_by(char, stack, bold=bold):
            continue
        face = _face_for(char, tuple(stack), bold, False)
        if face is not None:
            stack.append(face.family)
            continue
        if not is_invisible(char):
            _warn_missing(char)
        _undrawable.add(ord(char))
        quiet = _quiet.get()
        if quiet is not None:
            quiet.hush([ord(char)])
    return stack


def _drawn_by(char: str, families: Iterable[str], *, bold: bool) -> bool:
    faces = (_faces(family, bold, False) for family in families)
    return any(face is not None and ord(char) in _charmap(face) for face in faces)


_undrawable: set[int] = set()  # characters of charts that no font has


class _Quiet:
    """Ignore matplotlib's "Glyph ... missing" for certain characters, until closed.

    The warning filters are touched only if there is such a character.
    """

    def __init__(self) -> None:
        self._saved: warnings.catch_warnings[None] | None = None
        self._codes: set[int] = set()

    def hush(self, codes: Iterable[int]) -> None:
        new = set(codes) - self._codes
        if not new:
            return
        self._codes |= new
        pattern = "|".join(map(str, sorted(new)))
        if self._saved is None:
            self._saved = warnings.catch_warnings()
            self._saved.__enter__()
        warnings.filterwarnings("ignore", rf"Glyph ({pattern})\b.* missing from", UserWarning)

    def close(self) -> None:
        if self._saved is not None:
            self._saved.__exit__(None, None, None)


_quiet: ContextVar[_Quiet | None] = ContextVar("intarsia_quiet_glyphs", default=None)


@contextmanager
def quiet_glyphs(*, known: bool = False) -> Iterator[None]:
    """While intarsia itself measures or saves a chart, one warning about fonts is enough.

    matplotlib warns about each missing character whenever it measures or draws it. Inside
    this block those that `fonts_for` has reported are left out: the ones it finds inside
    the block and, with ``known``, the ones it found before. The filters of the process are
    restored at the end, so a figure that the user draws still gives matplotlib's warnings.
    """
    if _quiet.get() is not None:  # a chart inside a figure of charts: the outer block does it
        yield
        return
    quiet = _Quiet()
    token = _quiet.set(quiet)
    try:
        if known:
            quiet.hush(_undrawable)
        yield
    finally:
        _quiet.reset(token)
        quiet.close()


_warned = False


def _warn_missing(char: str) -> None:
    global _warned
    if _warned:
        return
    _warned = True
    what, remedy = _missing_kind(char)
    warnings.warn(
        f"No font that matplotlib can use draws {what} (first seen: {char!r}), so "
        f"placeholders are drawn instead. {remedy} SVG and HTML output are not affected: "
        "the viewer picks the font. This warning is shown once.",
        UserWarning,
        stacklevel=2,
    )


def _missing_kind(char: str) -> tuple[str, str]:
    """What kind of character could not be drawn, and what to do about it."""
    code = ord(char)
    name = unicodedata.name(char, "")
    if (
        0x1F000 <= code <= 0x1FAFF
        or 0x2600 <= code <= 0x27BF
        or 0x2B00 <= code <= 0x2BFF
        or unicodedata.category(char) == "So"
    ):
        return (
            "emoji or pictographs",
            "matplotlib cannot use color emoji fonts; a monochrome symbol font such as "
            "'Noto Emoji' or 'Symbola' draws them (install it and restart Python), or save "
            "the picture as SVG.",
        )
    if "HANGUL" in name:
        return (
            "Korean characters",
            "Install a font such as 'Noto Sans CJK KR' or NanumGothic (Debian/Ubuntu: "
            "apt install fonts-noto-cjk, or fonts-nanum) and restart Python.",
        )
    if "HIRAGANA" in name or "KATAKANA" in name:
        return (
            "Japanese characters",
            "Install a font such as 'Noto Sans CJK JP' (Debian/Ubuntu: apt install "
            "fonts-noto-cjk) and restart Python.",
        )
    if "CJK" in name or is_wide(char):
        return (
            "Chinese, Japanese or Korean characters",
            "Install a font such as 'Noto Sans CJK' (Debian/Ubuntu: apt install "
            "fonts-noto-cjk) and restart Python.",
        )
    script = name.split(" ")[0].capitalize() if name else ""
    what = f"{script} characters (U+{code:04X})" if script else f"the character U+{code:04X}"
    return (
        what,
        "Install a font that covers them, for example from the Noto family, and restart Python.",
    )


def _runs(
    line: str, fonts: tuple[str, ...], bold: bool, italic: bool
) -> list[tuple[_Face | None, str]]:
    """Split a line into stretches drawn with one font."""
    runs: list[tuple[_Face | None, str]] = []
    for char in line:
        if is_invisible(char):
            if runs and runs[-1][0] is not None and ord(char) in _charmap(runs[-1][0]):
                runs[-1] = (runs[-1][0], runs[-1][1] + char)
            continue
        face = _face_for(char, fonts, bold, italic)
        if face is None:
            _warn_missing(char)
        if runs and runs[-1][0] == face:
            runs[-1] = (face, runs[-1][1] + char)
        else:
            runs.append((face, char))
    return runs


def _shifted(vertices: _Vertices, dx: float, dy: float) -> _Vertices:
    moved: _Vertices = vertices + np.array([dx, dy])
    return moved


def _placeholder(count: int) -> _Outline:
    """Thin empty boxes for characters no font has."""
    boxes = []
    for i in range(count):
        x0, x1, y0, y1, w = i + 0.12, i + 0.88, 0.0, 0.72, 0.05
        boxes += [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        x0, x1, y0, y1 = x0 + w, x1 - w, y0 + w, y1 - w  # the hole winds the other way
        boxes += [(x0, y0), (x0, y1), (x1, y1), (x1, y0), (x0, y0)]
    codes = np.tile(np.array([1, 2, 2, 2, 79], dtype=np.uint8), 2 * count)
    return _Outline(np.array(boxes, dtype=np.float64), codes, float(count))


def _run_outline(face: _Face, run: str) -> _Outline:
    # Not `TextPath`: it would read "$...$" in a label as math and rejects blank strings.
    from matplotlib.textpath import text_to_path

    prop = _properties(face)

    def shape(text: str) -> tuple[_Vertices, _Codes]:
        vertices, codes = text_to_path.get_text_path(prop, text, ismath=False)
        points = np.asarray(vertices, dtype=np.float64).reshape(-1, 2)
        return points / text_to_path.FONT_SCALE, np.asarray(codes, dtype=np.uint8)

    vertices, codes = shape(run)
    right_to_left = any(unicodedata.bidirectional(ch) in ("R", "AL") for ch in run)
    if ord("|") in _charmap(face) and not right_to_left:
        # Where would the next glyph start? Ask with a bar appended: this gives the exact
        # advance, kerning and trailing spaces included, through public API only.
        bar, _ = shape("|")
        extended, _ = shape(run + "|")
        advance = float(np.min(extended[-len(bar) :, 0]) - np.min(bar[:, 0]))
    else:
        advance = float(np.max(vertices[:, 0])) if len(vertices) else 0.3 * len(run)
    if face.slant and len(vertices):
        vertices = vertices + np.column_stack(
            [vertices[:, 1] * face.slant, np.zeros(len(vertices))]
        )
    return _Outline(vertices, codes, advance)


@lru_cache(maxsize=4096)
def _line_outline(line: str, fonts: tuple[str, ...], bold: bool, italic: bool) -> _Outline:
    vertices, codes = [np.empty((0, 2))], [np.empty(0, dtype=np.uint8)]
    advance = 0.0
    for face, run in _runs(line, fonts, bold, italic):
        piece = _placeholder(len(run)) if face is None else _run_outline(face, run)
        vertices.append(_shifted(piece.vertices, advance, 0.0))
        codes.append(piece.codes)
        advance += piece.advance
    return _Outline(np.concatenate(vertices), np.concatenate(codes), advance)


def clear_font_caches() -> None:
    """Forget everything learned about installed fonts (for tests)."""
    global _searched, _warned
    _warned = _searched = False
    _undrawable.clear()
    for cached in (
        installed_fonts,
        _read_charmap,
        _faces,
        _face_for,
        _line_outline,
        _other_families,
    ):
        cached.cache_clear()


# ---------------------------------------------------------------------------- drawing


class _Painter:
    def __init__(self, ax: Axes, fonts: tuple[str, ...]) -> None:
        self.ax = ax
        self.fonts = fonts

    def add(
        self,
        path: MplPath,
        *,
        fill: str | None = None,
        stroke: str | None = None,
        width: float = 0.0,
        opacity: float = 1.0,
        dash: tuple[float, ...] = (),
        cap: str = "butt",
        join: str = "round",
    ) -> None:
        def rgba(color: str | None) -> tuple[float, float, float, float] | str:
            if color is None:
                return "none"
            r, g, b, a = parse_color(color)
            return r, g, b, a * opacity

        cls = globals().get("ScaledPatch") or __getattr__("ScaledPatch")
        patch = cls(
            path,
            data_width=width if stroke is not None else 0.0,
            data_dash=dash,
            facecolor=rgba(fill),
            edgecolor=rgba(stroke if width > 0 else None),
            capstyle="projecting" if cap == "square" else cap,
            joinstyle=join,
        )
        patch.set_snap(False)
        self.ax.add_artist(patch)

    def draw(self, element: Element, dx: float, dy: float, opacity: float) -> None:
        if isinstance(element, Group):
            for child in element.children:
                x, y = element.translate
                self.draw(child, dx + x, dy + y, opacity * element.opacity)
        elif isinstance(element, Text):
            self.text(element, dx, dy, opacity * element.opacity)
        elif isinstance(element, Path):
            line, heads = resolve_arrows(element)
            self.shape(line, dx, dy, opacity)
            for head in heads:
                self.draw(head, dx, dy, opacity)
        else:
            self.shape(element, dx, dy, opacity)

    def shape(self, shape: Shape, dx: float, dy: float, opacity: float) -> None:
        path = _mpl_path(outline(shape), dx, dy)
        opacity *= shape.opacity
        fill = shape.fill if isinstance(shape.fill, str) else None
        stroke = shape.stroke if isinstance(shape.stroke, str) else None
        if shape.shadow is not None and fill is not None:
            self.shadow(shape, dx, dy, opacity * parse_color(fill).a)
        if fill is not None or (stroke is not None and shape.stroke_width > 0):
            self.add(
                path,
                fill=fill,
                stroke=stroke,
                width=shape.stroke_width,
                opacity=opacity,
                dash=shape.dash,
                cap=shape.cap,
                join=shape.join,
            )

    def shadow(self, shape: Shape, dx: float, dy: float, opacity: float) -> None:
        """Approximate a Gaussian blur by translucent copies of varying size.

        The outline of copy ``i`` sits at the ``i``-th quantile of the blur, so together the
        copies fade across the edge like the blurred shape does.
        """
        shadow = shape.shadow
        assert shadow is not None
        dx, dy, color = dx + shadow.dx, dy + shadow.dy, parse_color(shadow.color)
        if shadow.blur == 0:
            self.add(_mpl_path(outline(shape), dx, dy), fill=color.hex, opacity=opacity)
            return
        layers = min(20, max(8, math.ceil(2 * shadow.blur)))
        # Stacking `layers` copies of this opacity gives the shadow's own opacity.
        alpha = 1 - (1 - color.a * opacity) ** (1 / layers)
        blur = NormalDist(0.0, shadow.blur / 2)
        opaque = color.rgb_hex
        for i in range(layers):
            grow = blur.inv_cdf(1 - (i + 0.5) / layers)
            copy = _grown(shape, grow)
            if copy is not None:
                self.add(_mpl_path(outline(copy), dx, dy), fill=opaque, opacity=alpha)
            elif grow > 0:  # any other outline: grow it with a stroke; the shape hides the rest
                path = _mpl_path(outline(shape), dx, dy)
                self.add(path, fill=opaque, stroke=opaque, width=2 * grow, opacity=alpha)

    def text(self, text: Text, dx: float, dy: float, opacity: float) -> None:
        from matplotlib.path import Path as MplPath

        fill = text.fill if isinstance(text.fill, str) else None
        if fill is None or not text.text.strip():
            return
        size = text.drawn_size
        vertices, codes = [], []
        for line in text.lines():
            glyphs = _line_outline(
                line.text, text.font or self.fonts, text.weight == "bold", text.italic
            )
            if not len(glyphs.vertices):
                continue
            # Accents of some fonts rise above the line box: shrink such a line to fit it.
            top, bottom = np.max(glyphs.vertices[:, 1]), np.min(glyphs.vertices[:, 1])
            em = size * min(1.0, _ASCENT / max(top, _ASCENT), _DESCENT / max(-bottom, _DESCENT))
            advance = glyphs.advance * em
            # Fonts wider than the bundled table are condensed to the measured width.
            squeeze = min(1.0, line.width / advance) if advance > 0 else 1.0
            shift = {"start": 0.0, "middle": 0.5, "end": 1.0}[text.anchor] * advance * squeeze
            vertices.append(
                glyphs.vertices * [em * squeeze, -em] + [line.x - shift + dx, line.baseline + dy]
            )
            codes.append(glyphs.codes)
        if not vertices:
            return
        path = MplPath(np.concatenate(vertices), np.concatenate(codes))
        if isinstance(text.halo, str) and text.halo_width > 0:
            self.add(path, stroke=text.halo, width=2 * text.halo_width, opacity=opacity)
        self.add(path, fill=fill, opacity=opacity)


def _grown(shape: Shape, by: float) -> Shape | None:
    """The shape with its outline moved outward (inward if negative), if that is simple."""
    match shape:
        case Rect(x=x, y=y, width=w, height=h, radius=r):
            by = max(by, -min(w, h) / 2)
            return Rect(x - by, y - by, w + 2 * by, h + 2 * by, max(0.0, r + by))
        case Circle(cx=cx, cy=cy, r=r):
            return Circle(cx, cy, max(0.0, r + by))
        case Ellipse(cx=cx, cy=cy, rx=rx, ry=ry):
            return Ellipse(cx, cy, max(0.0, rx + by), max(0.0, ry + by))
        case _:
            return None


def _mpl_path(path: Path, dx: float, dy: float) -> MplPath:
    from matplotlib.path import Path as MplPath

    vertices, codes = [path.start], [MplPath.MOVETO]
    for segment in path.segments:
        vertices += segment
        codes += [MplPath.LINETO if len(segment) == 1 else MplPath.CURVE4] * len(segment)
    if path.closed:
        vertices.append(path.start)
        codes.append(MplPath.CLOSEPOLY)
    return MplPath(_shifted(np.array(vertices, dtype=np.float64), dx, dy), codes)


PIXELS_PER_INCH = 96.0  # CSS pixels, so SVG and matplotlib output have the same size
READABLE_POINTS = 5.0  # text smaller than this in a figure draws a warning


def _text_sizes(elements: Iterable[Any]) -> Iterator[float]:
    for element in elements:
        if isinstance(element, Text):
            yield element.size
        elif isinstance(element, Group):
            yield from _text_sizes(element.children)


class _Fit:
    """Keep a scene at its nominal size inside axes, shrinking it only to fit.

    Installed as the locator of the axes, so it runs on every draw: the limits follow the
    space the axes have after ``tight_layout``, a resize or a layout engine moved them.
    """

    def __init__(self, scene: Scene, scale: float | None, ax: Axes) -> None:
        self.width, self.height = scene.width, scene.height
        self.scale = scale
        self._ax = ax

    def get_subplotspec(self) -> Any:
        """Where the axes sit in their grid: ``tight_layout`` asks the locator for it."""
        return self._ax.get_subplotspec()

    def space(self, ax: Axes) -> tuple[float, float]:
        """The room of the axes, in scene pixels at nominal size."""
        box = ax.get_position(original=True)
        parent: Any = ax.figure  # the figure or the subfigure the axes sit in
        inches_x, inches_y = parent.bbox.width / parent.dpi, parent.bbox.height / parent.dpi
        return box.width * inches_x * PIXELS_PER_INCH, box.height * inches_y * PIXELS_PER_INCH

    def factor(self, ax: Axes) -> float:
        """How much the scene is scaled: 1 when it fits, less when it must shrink."""
        room_x, room_y = self.space(ax)
        fit = min(room_x / self.width, room_y / self.height)
        if self.scale is None:  # fill the axes, whatever their size
            return fit
        return min(self.scale, fit) if fit > 0 else self.scale

    def __call__(self, ax: Any, renderer: Any = None) -> Any:
        room_x, room_y = self.space(ax)
        factor = self.factor(ax)
        if factor > 0 and room_x > 0 and room_y > 0:
            half_x, half_y = room_x / factor / 2.0, room_y / factor / 2.0
            ax.set_xlim(self.width / 2.0 - half_x, self.width / 2.0 + half_x)
            ax.set_ylim(self.height / 2.0 + half_y, self.height / 2.0 - half_y)
        return ax.get_position(original=True)


def draw_scene(scene: Scene, ax: Axes, *, scale: float | None = 1.0) -> None:
    """Draw ``scene`` into ``ax``: equal aspect, y downward, no frame.

    The scene keeps its nominal size (one scene pixel is 1/96 inch, times ``scale``)
    whenever the axes have room for it, centered in them, and shrinks as one unit only
    when it must. ``scale=None`` fills the axes instead, whatever their size. A warning
    that names ``figsize`` is given when shrinking makes the text smaller than
    `READABLE_POINTS`.
    """
    import_optional("matplotlib", purpose="Drawing a diagram with matplotlib")
    fit = _Fit(scene, scale, ax)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_axis_off()
    ax.set_axes_locator(fit)
    fit(ax)
    if scale is not None:
        factor = fit.factor(ax)
        smallest = min(_text_sizes(scene.elements), default=0.0) * 72.0 / PIXELS_PER_INCH
        if 0 < factor < scale and 0 < smallest * factor < READABLE_POINTS:
            figure: Any = ax.figure
            while getattr(figure, "figure", None) not in (None, figure):
                figure = figure.figure
            size = figure.get_size_inches()
            room = fit.space(ax)
            need = (scene.width * scale / room[0], scene.height * scale / room[1])
            wanted = [
                math.ceil(float(side) * max(1.0, grow) * 2.0) / 2.0
                for side, grow in zip(size, need, strict=True)
            ]
            warnings.warn(
                f"The diagram ({scene.width:.0f} x {scene.height:.0f} px) is drawn at "
                f"{factor / scale:.0%} of its size to fit these axes, which makes its "
                f"smallest text about {smallest * factor:.1f} pt. Give the figure more room, "
                f"for example figsize=({wanted[0]:g}, {wanted[1]:g}), give the diagram a "
                "larger share of the figure (width_ratios), or draw a simpler diagram.",
                UserWarning,
                stacklevel=3,
            )
    painter = _Painter(ax, scene.font)
    if isinstance(scene.background, str):
        page = outline(Rect(0.0, 0.0, scene.width, scene.height))
        painter.add(_mpl_path(page, 0.0, 0.0), fill=scene.background)
    for element in scene.elements:
        painter.draw(element, 0.0, 0.0, 1.0)


def available(fonts: Iterable[str]) -> list[str]:
    """The families of ``fonts`` that are installed, in order."""
    names = installed_fonts()
    return [name for name in fonts if name in names]
