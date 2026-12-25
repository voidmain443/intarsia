"""Text measurement: safe upper bounds, wrapping and truncation."""

from __future__ import annotations

import subprocess
import sys
import unicodedata

import pytest
from hypothesis import given
from hypothesis import strategies as st

from intarsia.viz import RenderError, measure_text, truncate_text, wrap_text
from intarsia.viz._text import normalize_text

labels = st.text(
    alphabet=st.one_of(
        st.characters(min_codepoint=32, max_codepoint=126),
        st.sampled_from("가나다주문접수漢字カナ…→é \n"),
    ),
    max_size=60,
)
widths = st.floats(20, 300)


def width(text: str, **options) -> float:
    return measure_text(text, size=10, **options).width


def test_wide_characters_are_one_em() -> None:
    assert width("가") == width("漢") == width("あ") == width("Ａ") == 10
    assert width("주문접수") == 40
    assert width("주문접수", weight="bold") == 40


def test_unknown_characters_are_not_underestimated() -> None:
    assert width("\u0e01") >= 10  # Thai, not in the table
    assert width("😀") >= 12.5


def test_combining_marks_and_joiners_take_no_space() -> None:
    assert width("x\u0301") == width("x")
    assert width("a\u200db") == width("ab")


def test_decomposed_hangul_measures_like_composed() -> None:
    assert measure_text(unicodedata.normalize("NFD", "주문 접수"), size=10) == measure_text(
        "주문 접수", size=10
    )


def test_bold_and_italic_reserve_more_room() -> None:
    assert width("Register", weight="bold") > width("Register")
    assert width("Register", italic=True) > width("Register")


def test_empty_text_has_a_line_height_but_no_width() -> None:
    assert measure_text("", size=10) == (0.0, 12.5)


def test_control_characters_are_replaced() -> None:
    assert normalize_text("a\r\nb\tc\x00\ud800") == "a\nb c\ufffd\ufffd"


@given(labels, st.floats(1, 100))
def test_measurement_is_linear_in_size(text: str, size: float) -> None:
    unit, scaled = measure_text(text, size=1), measure_text(text, size=size)
    assert scaled.width == pytest.approx(unit.width * size, abs=1e-3)
    assert scaled.height == pytest.approx(unit.height * size)


@given(labels, labels)
def test_width_is_monotone_under_concatenation(a: str, b: str) -> None:
    assert width(a + "x" + b) + 1e-6 >= max(width(a), width(b))


@given(labels, widths, st.sampled_from(["normal", "bold"]))
def test_wrapped_lines_fit_and_lose_nothing(text, max_width, weight) -> None:
    wrapped = wrap_text(text, max_width, size=10, weight=weight)
    assert width(wrapped, weight=weight) <= max_width + 1e-6
    assert "".join(wrapped.split()) == "".join(normalize_text(text).split())


@given(labels, widths, st.integers(1, 4))
def test_max_lines_limits_and_marks_the_cut(text, max_width, max_lines) -> None:
    full = wrap_text(text, max_width, size=10)
    cut = wrap_text(text, max_width, size=10, max_lines=max_lines)
    assert cut.count("\n") < max_lines
    assert width(cut) <= max_width + 1e-6
    if full.count("\n") < max_lines:
        assert cut == full
    else:
        assert cut.endswith("…")


def test_wrapping_prefers_spaces_then_separators_then_characters() -> None:
    assert wrap_text("send the_long_name", 60, size=10) == "send\nthe_long_\nname"
    assert wrap_text("재고확인및승인", 30, size=10) == "재고확\n인및승\n인"
    assert wrap_text("a\n\nb", 50, size=10) == "a\n\nb"


def test_a_character_wider_than_the_limit_gets_its_own_line() -> None:
    assert wrap_text("가나", 5, size=10) == "가\n나"


@given(labels, st.floats(0, 300))
def test_truncated_text_fits(text, max_width) -> None:
    cut = truncate_text(text, max_width, size=10)
    whole = normalize_text(text).replace("\n", " ")
    assert width(cut) <= max_width + 1e-6
    if width(whole) <= max_width:
        assert cut == whole
    else:
        assert cut == "" or (cut.endswith("…") and whole.startswith(cut[:-1]))


def test_truncation_keeps_combined_characters_together() -> None:
    assert "x\u0301" in truncate_text("x\u0301" * 20, 60, size=10)
    assert not truncate_text("ax\u0301x\u0301x\u0301", 17, size=10).startswith("ax…")


def test_bad_arguments() -> None:
    with pytest.raises(RenderError, match="size"):
        measure_text("a", size=0)
    with pytest.raises(RenderError, match="weight"):
        measure_text("a", size=10, weight="heavy")  # type: ignore[arg-type]
    with pytest.raises(RenderError, match="max_lines"):
        wrap_text("a", 10, size=10, max_lines=0)


def test_svg_text_colors_and_scales_need_no_matplotlib() -> None:
    code = """
import sys
sys.modules["matplotlib"] = None
from intarsia.core import OptionalDependencyError
from intarsia.viz import *
scene = Scene(100, 100, [Text(5, 20, "주문"), Rect(0, 0, 5, 5, fill="red", shadow=Shadow())])
diagram = Diagram(scene)
assert "주문" in diagram.to_svg()
color_legend(SequentialScale((0, 9))); wrap_text("a b", 3, size=10)
for use in (lambda: diagram.save("x.png"), diagram.draw, diagram.to_figure, mpl_rcparams, diagram.show):
    try:
        use()
    except OptionalDependencyError as error:
        assert "intarsia[plot]" in str(error), error
    else:
        raise AssertionError(use)
"""
    subprocess.run([sys.executable, "-c", code], check=True)
