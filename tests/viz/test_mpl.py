"""The matplotlib backend: scaling, agreement with SVG, fonts and the no-overflow promise."""

from __future__ import annotations

import io
import math
import pickle
import warnings
from typing import Any
from xml.etree import ElementTree

import numpy as np
import pytest

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from intarsia.viz import (  # noqa: E402
    Circle,
    Diagram,
    Ellipse,
    Group,
    Path,
    Polygon,
    Rect,
    RenderError,
    Scene,
    Shadow,
    Text,
    bounds,
    measure_text,
)
from intarsia.viz import _mpl as backend  # noqa: E402
from intarsia.viz._scene import DEFAULT_FONT  # noqa: E402

LABELS = [
    "Register request",
    "APPROVE Purchase ORDER",
    "WAREHOUSE MMM",
    "illicit fjord fill",
    "Check (1,234) [50%] #7 & co. @x",
    "~!@$%^*()_+{}|;'\"<>?/",
    "0123456789",
    "Größe Café ÀÉÎ",
    "Проверка",
    "gjpqy",
    "$5 to $6",
]
HANGUL = ["주문 접수", "재고 확인 (3,210건)", "정밀 심사 v2.1 → 완료", "뷁쀍쬀"]


def has_font(*names: str) -> bool:
    return any(name in backend.installed_fonts() for name in names)


CJK_FONTS = [name for name in backend._FALLBACK_FONTS if name != "DejaVu Sans"]


@pytest.fixture
def clean_fonts():
    backend.clear_font_caches()
    yield
    backend.clear_font_caches()


def pixels(figure: Figure, dpi: float = 100) -> np.ndarray:
    figure.set_dpi(dpi)
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba()).astype(float) / 255


def ink_box(image: np.ndarray, color: tuple[float, float, float], tolerance: float = 0.35):
    """Extent (x0, y0, x1, y1) of the pixels close to ``color``."""
    close = np.abs(image[..., :3] - color).max(axis=-1) < tolerance
    ys, xs = np.nonzero(close)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


# ----------------------------------------------------------------------- no overflow


@pytest.mark.parametrize("weight", ["normal", "bold"])
@pytest.mark.parametrize(
    "family", ["DejaVu Sans", "Helvetica Neue", "Arial", "Verdana", "NanumGothic"]
)
@pytest.mark.parametrize(
    "text", [*LABELS, *(pytest.param(t, marks=pytest.mark.needs_korean_font) for t in HANGUL)]
)
def test_rendered_text_stays_inside_its_measured_box(text, family, weight) -> None:
    if not has_font(family):
        pytest.skip(f"{family} is not installed")
    size, pad = 40.0, 40.0
    box = measure_text(text, size=size, weight=weight)
    scene = Scene(
        box.width + 2 * pad,
        box.height + 2 * pad,
        [Text(pad, pad, text, size, baseline="top", weight=weight, fill="black")],
        background="white",
        font=(family, *CJK_FONTS, "DejaVu Sans"),
    )
    image = pixels(Diagram(scene).to_figure(), dpi=96)
    x0, y0, x1, y1 = ink_box(image, (0, 0, 0), tolerance=0.8)
    # Side bearings can be slightly negative; a hundredth of an em is not an overflow.
    slack = 0.01 * size + 1
    assert x0 >= pad - slack
    assert x1 <= pad + box.width + slack
    assert y0 >= pad - slack
    assert y1 <= pad + box.height + slack
    assert x1 - x0 > 0.6 * box.width, "the measured box should not be wastefully large"


def test_fonts_wider_than_the_table_are_condensed(monkeypatch) -> None:
    real = backend._line_outline

    def twice_as_wide(*args):
        glyphs = real(*args)
        return glyphs._replace(vertices=glyphs.vertices * [2, 1], advance=glyphs.advance * 2)

    monkeypatch.setattr(backend, "_line_outline", twice_as_wide)
    width = measure_text("Register", size=40).width
    scene = Scene(width + 80, 80, [Text(40, 40, "Register", 40, fill="black")], background="white")
    x0, _, x1, _ = ink_box(pixels(Diagram(scene).to_figure(), dpi=96), (0, 0, 0), 0.8)
    assert x0 >= 39
    assert x1 <= 40 + width + 1


def test_fonts_taller_than_the_line_box_are_shrunk(monkeypatch) -> None:
    real = backend._line_outline

    def twice_as_tall(*args):
        glyphs = real(*args)
        return glyphs._replace(vertices=glyphs.vertices * [1, 2])

    monkeypatch.setattr(backend, "_line_outline", twice_as_tall)
    text = Text(40, 40, "Äg", 40, baseline="top", fill="black")
    image = pixels(Diagram(Scene(160, 130, [text], background="white")).to_figure(), dpi=96)
    _, y0, _, y1 = ink_box(image, (0, 0, 0), 0.8)
    assert y0 >= 39
    assert y1 <= 40 + measure_text("Äg", size=40).height + 1


def test_max_width_is_respected() -> None:
    scene = Scene(
        200, 60, [Text(20, 30, "a rather long label", 20, max_width=100)], background="white"
    )
    x0, _, x1, _ = ink_box(pixels(Diagram(scene).to_figure(), dpi=96), (0.1, 0.1, 0.1), 0.7)
    assert x0 >= 19
    assert x1 <= 121


# --------------------------------------------------------------------------- scaling


def scaling_scene() -> Scene:
    return Scene(
        200,
        100,
        [
            Rect(20, 20, 160, 60, fill="#ff0000"),
            Text(100, 50, "HHHH", 30, anchor="middle", baseline="middle", fill="#0000ff"),
            Path.line([(20, 90), (180, 90)], stroke="#00ff00", stroke_width=8),
        ],
        background="white",
    )


def proportions(image: np.ndarray) -> np.ndarray:
    """Text width, text height and line thickness relative to the box width."""
    red = ink_box(image, (1, 0, 0))
    blue = ink_box(image, (0, 0, 1))
    green = ink_box(image, (0, 1, 0))
    unit = red[2] - red[0]
    return np.array([blue[2] - blue[0], blue[3] - blue[1], green[3] - green[1]]) / unit


def test_a_diagram_scales_as_one_unit() -> None:
    diagram = Diagram(scaling_scene())
    large = Figure(figsize=(16, 8))
    diagram.draw(large.add_axes((0, 0, 1, 1)))
    expected = proportions(pixels(large, dpi=100))
    assert expected[2] == pytest.approx(8 / 160, abs=0.003)

    small = Figure(figsize=(6, 6))
    diagram.draw(small.add_subplot(2, 2, 3))
    np.testing.assert_allclose(proportions(pixels(small, dpi=400)), expected, atol=0.01)

    resized = Figure(figsize=(3, 3))  # drawn first, resized afterwards
    diagram.draw(resized.add_axes((0, 0, 1, 1)))
    resized.set_size_inches(10, 7)
    np.testing.assert_allclose(proportions(pixels(resized, dpi=150)), expected, atol=0.01)


def test_dashes_scale_with_the_drawing() -> None:
    scene = Scene(
        200,
        20,
        [Path.line([(0, 10), (200, 10)], stroke="black", stroke_width=4, dash=(10, 10))],
        background="white",
    )
    for scale_dashes in (True, False):
        with mpl.rc_context({"lines.scale_dashes": scale_dashes}):
            for dpi in (96, 288):
                row = pixels(Diagram(scene).to_figure(), dpi=dpi)
                line = row[row.shape[0] // 2, :, 0] < 0.5
                assert np.count_nonzero(np.diff(line.astype(int)) == -1) == 10


def test_axes_setup() -> None:
    figure = Figure()
    ax = figure.add_subplot()
    assert Diagram(scaling_scene()).draw(ax, scale=None) is ax
    assert ax.get_aspect() == 1
    assert not ax.axison
    # filling the axes: the scene is centered and touches the tighter pair of sides
    (left, right), (bottom, top) = ax.get_xlim(), ax.get_ylim()
    assert (left + right) / 2 == pytest.approx(100)
    assert (bottom + top) / 2 == pytest.approx(50)
    assert bottom > top
    assert right - left == pytest.approx(200) or bottom - top == pytest.approx(100)


def axes_of(inches: tuple[float, float]) -> Any:
    return Figure(figsize=inches).add_axes((0.0, 0.0, 1.0, 1.0))


def test_a_diagram_keeps_its_size_when_the_axes_have_room() -> None:
    ax = axes_of((5.0, 4.0))  # 480 x 384 px of room for a scene of 200 x 100
    Diagram(scaling_scene()).draw(ax)
    left, right = ax.get_xlim()
    bottom, top = ax.get_ylim()
    assert right - left == pytest.approx(480)  # one scene pixel stays 1/96 inch
    assert bottom - top == pytest.approx(384)
    assert (left + right) / 2 == pytest.approx(100)
    Diagram(scaling_scene()).draw(ax, scale=2.0)
    assert ax.get_xlim()[1] - ax.get_xlim()[0] == pytest.approx(240)


def test_a_diagram_shrinks_only_to_fit_and_is_never_cut() -> None:
    ax = axes_of((1.5, 1.5))  # 144 px wide: the scene must shrink to 72%
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Diagram(scaling_scene()).draw(ax)
    left, right = ax.get_xlim()
    assert right - left == pytest.approx(200)
    assert left == pytest.approx(0)


def test_the_size_follows_the_axes_when_the_figure_changes() -> None:
    figure = Figure(figsize=(5.0, 4.0))
    ax = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    Diagram(scaling_scene()).draw(ax)
    figure.set_size_inches(10.0, 4.0)
    FigureCanvasAgg(figure).draw()
    assert ax.get_xlim()[1] - ax.get_xlim()[0] == pytest.approx(960)


def test_small_text_warns_and_names_figsize() -> None:
    scene = Scene(2000, 1000, [Text(10, 10, "label", 10)])
    ax = Figure(figsize=(4.0, 3.0)).add_subplot()
    with pytest.warns(UserWarning, match=r"figsize=\(\d"):
        Diagram(scene).draw(ax)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Diagram(scene).draw(ax, scale=None)  # asked for: no warning
        Diagram(scaling_scene()).draw(ax)  # fits


def test_tight_layout_accepts_axes_with_a_diagram() -> None:
    figure = Figure(figsize=(8.0, 4.0))
    left, _ = figure.subplots(1, 2)
    Diagram(scaling_scene()).draw(left)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        figure.tight_layout()


# ----------------------------------------------------------------- agreement with SVG


def svg_centers(svg: str) -> dict[str, tuple[float, float]]:
    """Center of every element that carries a unique fill, from the SVG alone."""
    ns = "{http://www.w3.org/2000/svg}"
    out = {}

    def visit(node, dx, dy):
        shift = node.get("transform", "translate(0 0)")[10:-1].split()
        dx, dy = dx + float(shift[0]), dy + float(shift[1])
        tag, get = node.tag.removeprefix(ns), lambda k: float(node.get(k, "0"))
        if tag == "rect" and node.get("x"):
            out[node.get("fill")] = (
                dx + get("x") + get("width") / 2,
                dy + get("y") + get("height") / 2,
            )
        elif tag in ("circle", "ellipse"):
            out[node.get("fill")] = (dx + get("cx"), dy + get("cy"))
        elif tag == "polygon":
            pts = np.array([[float(v) for v in p.split(",")] for p in node.get("points").split()])
            lo, hi = pts.min(axis=0), pts.max(axis=0)
            out[node.get("fill")] = tuple((lo + hi) / 2 + [dx, dy])
        elif (
            tag == "text"
        ):  # capitals centered on the anchor: middle is 0.355 em above the baseline
            out[node.get("fill")] = (dx + get("x"), dy + get("y") - 0.355 * get("font-size"))
        for child in node:
            visit(child, dx, dy)

    visit(ElementTree.fromstring(svg), 0.0, 0.0)
    return out


def test_backends_agree_on_positions_and_colors() -> None:
    scene = Scene(
        300,
        200,
        [
            Group([Rect(0, 0, 60, 30, 8, fill="#ff0000")], translate=(20, 15)),
            Group(
                [Group([Circle(0, 0, 14, fill="#00ff00")], translate=(10, 10))], translate=(150, 20)
            ),
            Ellipse(250, 40, 30, 12, fill="#0000ff"),
            Polygon([(20, 100), (80, 100), (50, 150)], fill="#ff00ff"),
            Text(200, 120, "HOH", 40, anchor="middle", baseline="middle", fill="#00ffff"),
            Path.line(
                [(100, 180), (280, 180)], stroke="#ffaa00", stroke_width=6, end_arrow="triangle"
            ),
        ],
        background="black",
    )
    diagram = Diagram(scene)
    image = pixels(diagram.to_figure(), dpi=192)
    centers = svg_centers(diagram.to_svg())
    for color in ("#ff0000", "#00ff00", "#0000ff", "#ff00ff", "#00ffff"):
        rgb = tuple(int(color[i : i + 2], 16) / 255 for i in (1, 3, 5))
        x0, y0, x1, y1 = (v / 2 for v in ink_box(image, rgb, 0.3))
        assert ((x0 + x1) / 2, (y0 + y1) / 2) == pytest.approx(centers[color], abs=0.8), color
    # The arrow, line and head together, spans exactly the path.
    x0, _, x1, _ = (v / 2 for v in ink_box(image, (1.0, 2 / 3, 0.0), 0.3))
    assert (x0, x1) == pytest.approx((100, 280), abs=1.5)


def test_group_opacity_matches_the_svg_arithmetic() -> None:
    scene = Scene(
        40, 40, [Group([Rect(0, 0, 40, 40, fill="black")], opacity=0.25)], background="white"
    )
    assert 'fill-opacity="0.25"' in Diagram(scene).to_svg()
    assert pixels(Diagram(scene).to_figure())[20, 20, 0] == pytest.approx(0.75, abs=0.01)


def test_shadow_fades_outward() -> None:
    for shape in (
        Rect(30, 30, 40, 40, 8, fill="white", shadow=Shadow(0, 0, 12, "#00000080")),
        Circle(50, 50, 20, fill="white", shadow=Shadow(0, 0, 12, "#00000080")),
        Polygon(
            [(30, 30), (70, 30), (70, 70), (30, 70)],
            fill="white",
            shadow=Shadow(0, 0, 12, "#00000080"),
        ),
    ):
        image = pixels(Diagram(Scene(100, 100, [shape], background="white")).to_figure(), dpi=96)
        row = image[50, 70:95, 0]
        assert np.all(np.diff(row[1:]) >= -1e-6)
        assert row[1] == pytest.approx(1 - 0.25, abs=0.08)  # half the shadow's alpha at the edge
        assert row[-1] == pytest.approx(1, abs=0.01)


# ----------------------------------------------------------------------------- fonts


@pytest.mark.needs_korean_font
def test_hangul_uses_a_font_that_has_it_and_never_warns(clean_fonts) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        runs = backend._runs("주문 v2", ("DejaVu Sans",), False, False)
    assert [text for _, text in runs] == ["주문", " v2"]
    korean, latin = runs[0][0], runs[1][0]
    assert korean is not None
    assert korean.family != "DejaVu Sans"
    assert latin is not None
    assert latin.family == "DejaVu Sans"


def test_missing_cjk_font_warns_once_and_draws_placeholders(monkeypatch, clean_fonts) -> None:
    only = {"DejaVu Sans": backend.installed_fonts()["DejaVu Sans"]}
    monkeypatch.setattr(backend, "installed_fonts", lambda: only)
    monkeypatch.setattr(backend, "system_font_files", list)
    diagram = Diagram(
        Scene(200, 40, [Text(10, 25, "주문 접수", 20, fill="black")], background="white")
    )
    with pytest.warns(UserWarning, match=r"Noto Sans CJK KR"):
        figure = diagram.to_figure()
    Diagram(Scene(50, 40, [Text(5, 25, "확인")])).to_figure()  # a second warning would raise
    assert pixels(figure)[..., 0].min() < 0.5
    monkeypatch.undo()


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("\U0001f4e6 parcel", "emoji or pictographs"),
        ("\u2705 done", "emoji or pictographs"),
        ("\uc8fc\ubb38", "Korean characters"),
        ("\u3042\u308a", "Japanese characters"),
        ("\u4e2d\u6587", "Chinese, Japanese or Korean characters"),
        ("\u0e01\u0e02", "Thai characters"),
    ],
)
def test_the_font_warning_names_the_kind_of_character(
    monkeypatch, clean_fonts, text: str, kind: str
) -> None:
    only = {"DejaVu Sans": backend.installed_fonts()["DejaVu Sans"]}
    monkeypatch.setattr(backend, "installed_fonts", lambda: only)
    monkeypatch.setattr(backend, "system_font_files", list)
    with pytest.warns(UserWarning, match="placeholders") as caught:
        Diagram(Scene(200, 40, [Text(10, 25, text, 20)])).to_figure()
    message = str(caught[0].message)
    assert kind in message
    assert ("CJK" in message) == ("Korean" in kind or "Japanese" in kind)
    monkeypatch.undo()


@pytest.mark.parametrize("bold", [False, True])
@pytest.mark.parametrize("fonts", [("DejaVu Sans",), ("Arial", "Liberation Sans"), DEFAULT_FONT])
def test_charts_find_a_font_wherever_diagrams_do(fonts, bold, clean_fonts) -> None:
    for char in "aé→가힣あ中门ไमაع📦✅":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            found = backend.fonts_for(char, backend.chart_fonts(fonts), bold=bold)
        diagram = backend._face_for(char, fonts, bold, False)
        assert backend._drawn_by(char, found, bold=bold) == (diagram is not None), char


def test_chart_fonts_keep_the_theme_first_and_name_only_installed_families(clean_fonts) -> None:
    installed = backend.installed_fonts()
    stack = backend.chart_fonts(DEFAULT_FONT)
    theme = [name for name in DEFAULT_FONT if name in installed]
    assert stack[: len(theme)] == theme
    assert set(stack) <= set(installed)
    assert backend.fonts_for("plain", stack) == stack
    assert backend.chart_fonts(("DejaVu Sans",))[0] == "DejaVu Sans"


@pytest.mark.parametrize("family", ["Noto Sans CJK JP", "Some Nanum Font"])
def test_charts_use_the_fallback_families_of_diagrams(family, monkeypatch, clean_fonts) -> None:
    """matplotlib 3.8 knows the file of fonts-noto-cjk by its first name only, "... JP"."""
    known = {"DejaVu Sans": backend.installed_fonts()["DejaVu Sans"]}
    known[family] = (frozenset({False}), frozenset({False}))
    korean = frozenset(map(ord, "가나다"))
    latin = backend._charmap(backend._Face("DejaVu Sans", "normal", "normal", 0.0))
    with monkeypatch.context() as patch:
        patch.setattr(backend, "installed_fonts", lambda: known)
        patch.setattr(backend, "system_font_files", list)
        patch.setattr(backend, "_charmap", lambda face: korean if face.family == family else latin)
        assert backend.chart_fonts(DEFAULT_FONT) == ["DejaVu Sans", family]
        assert backend.fonts_for("나", ["DejaVu Sans"], bold=True) == ["DejaVu Sans", family]


def test_the_font_probe_is_quiet_and_restores_the_logger(clean_fonts, caplog) -> None:
    import logging

    logger = logging.getLogger("matplotlib.font_manager")
    logger.setLevel(logging.INFO)
    try:
        with caplog.at_level(logging.DEBUG, logger="matplotlib"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            level = logger.level
            Diagram(
                Scene(200, 40, [Text(10, 25, "\U0001f4e6 \uc8fc\ubb38 bold", 20, weight="bold")])
            ).to_figure()
        assert logger.level == level
        assert not [r for r in caplog.records if "findfont" in r.getMessage()]
    finally:
        logger.setLevel(logging.NOTSET)


def test_dollar_signs_are_not_math() -> None:
    plain = backend._line_outline("$5 to $6", ("DejaVu Sans",), False, False)
    assert plain.advance > backend._line_outline("5 to 6", ("DejaVu Sans",), False, False).advance


def test_trailing_spaces_count_toward_the_advance() -> None:
    one, two = (
        backend._line_outline(t, ("DejaVu Sans",), False, False).advance for t in ("a", "a  ")
    )
    assert two > one + 0.5


# ---------------------------------------------------------------------------- output


def full_scene() -> Scene:
    return Scene(
        160,
        120,
        [
            Rect(5, 5, 60, 30, 8, fill="white", stroke="#ccc", shadow=Shadow(), dash=(3, 2)),
            Path.bezier(
                [(35, 35), (35, 60), (90, 60), (90, 90)],
                stroke="gray",
                end_arrow="vee",
                start_arrow="dot",
            ),
            Text(80, 20, "Label\nsecond", halo="white", weight="bold", italic=True),
            Text(80, 100, "", 10),
        ],
    )


@pytest.mark.parametrize("suffix", [".png", ".pdf"])
def test_save(tmp_path, suffix) -> None:
    target = tmp_path / f"out{suffix}"
    Diagram(full_scene()).save(target)
    assert target.read_bytes()[:4] in (b"\x89PNG", b"%PDF")


def test_png_size_and_transparency(tmp_path) -> None:
    with mpl.rc_context({"savefig.bbox": "tight"}):
        Diagram(full_scene()).save(tmp_path / "a.png", dpi=96, scale=2)
    image = plt.imread(tmp_path / "a.png")
    assert image.shape == (240, 320, 4)
    assert image[-1, -1, 3] == 0  # no background means transparent


def test_matplotlib_svg_backend_and_pickling() -> None:
    figure = Diagram(full_scene()).to_figure()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="svg")
    ElementTree.fromstring(buffer.getvalue())
    clone = pickle.loads(pickle.dumps(figure))
    np.testing.assert_array_equal(pixels(clone), pixels(figure))


def test_draw_without_axes_makes_a_figure_of_the_right_size() -> None:
    ax = Diagram(full_scene()).draw()
    try:
        np.testing.assert_allclose(ax.figure.get_size_inches(), (160 / 96, 120 / 96))
        assert plt.fignum_exists(ax.figure.number)
    finally:
        plt.close(ax.figure)


def test_to_figure_leaves_pyplot_alone() -> None:
    before = plt.get_fignums()
    Diagram(full_scene()).to_figure()
    assert plt.get_fignums() == before


def test_show_opens_a_window_outside_notebooks(monkeypatch) -> None:
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
    Diagram(full_scene()).show()
    assert len(shown) == 1
    plt.close(shown[0])


def test_unsupported_output(tmp_path) -> None:
    with pytest.raises(RenderError, match=r"\.svg, \.png or \.pdf"):
        Diagram(full_scene()).save(tmp_path / "a.jpg")
    with pytest.raises(RenderError, match="dpi"):
        Diagram(full_scene()).save(tmp_path / "a.png", dpi=0)


def test_bounds_agree_with_matplotlib_extents() -> None:
    curve = Path.bezier([(10, 10), (150, -40), (-40, 90), (100, 60)], stroke="black")
    expected = backend._mpl_path(curve, 0, 0).get_extents()
    np.testing.assert_allclose(bounds(curve), (expected.x0, expected.y0, expected.x1, expected.y1))
    assert math.isfinite(expected.width)
