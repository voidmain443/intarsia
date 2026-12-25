"""The SVG backend: well-formed, escaped, compact and byte-for-byte deterministic."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path as FilePath
from xml.etree import ElementTree

import pytest
from hypothesis import given
from hypothesis import strategies as st

from intarsia.viz import (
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
)

NS = "{http://www.w3.org/2000/svg}"
SNAPSHOT = FilePath(__file__).parent / "sample_scene.svg"


def sample_scene() -> Scene:
    return Scene(
        240,
        160,
        [
            Path.bezier(
                [(120, 40), (120, 70), (60, 70), (60, 100)],
                stroke="#949494",
                stroke_width=2,
                end_arrow="triangle",
            ),
            Path.line(
                [(150, 40), (180, 60), (180, 100)], stroke="#257de0", dash=(4, 3), end_arrow="vee"
            ),
            Group(
                [
                    Rect(-50, -15, 100, 30, 8, fill="#fff", stroke="#c2c2c2", shadow=Shadow()),
                    Text(
                        0,
                        0,
                        '주문 <접수> & "확인"',
                        anchor="middle",
                        baseline="middle",
                        weight="bold",
                    ),
                ],
                translate=(120, 25),
                title="주문 접수: 1,284",
                id="n1",
                classes=("node", "start"),
                data={"activity": 'a "b"', "count": 1284},
            ),
            Ellipse(60, 120, 30, 15, fill="#257de0", opacity=0.5),
            Polygon([(160, 105), (200, 105), (180, 135)], fill="#0008"),
            Circle(225, 120, 6, stroke="black", stroke_width=1.5),
            Text(
                10, 150, "two\nlines", 9, fill="#666", halo="white", baseline="bottom", italic=True
            ),
        ],
        background="#ffffff",
        title="Sample",
    )


def parse(scene: Scene) -> ElementTree.Element:
    return ElementTree.fromstring(Diagram(scene).to_svg())


def test_snapshot() -> None:
    # After an intended change: uv run python tests/viz/test_svg.py
    assert Diagram(sample_scene()).to_svg() == SNAPSHOT.read_text(encoding="utf-8")


def test_same_scene_same_bytes_in_another_process() -> None:
    code = (
        "import sys, runpy; m = runpy.run_path(sys.argv[1]);"
        "from intarsia.viz import Diagram;"
        "sys.stdout.buffer.write(Diagram(m['sample_scene']()).to_svg().encode())"
    )
    out = subprocess.run([sys.executable, "-c", code, __file__], check=True, capture_output=True)
    assert out.stdout == Diagram(sample_scene()).to_svg().encode()


def test_document_structure() -> None:
    root = parse(sample_scene())
    assert root.tag == NS + "svg"
    assert root.get("viewBox") == "0 0 240 160"
    assert (root.get("width"), root.get("height")) == ("240", "160")
    assert root.get("aria-label") == "Sample"
    group = root.find(f"{NS}g[@id='n1']")
    assert group is not None
    assert group.get("class") == "node start"
    assert group.get("data-activity") == 'a "b"'
    assert group.get("data-count") == "1284"
    assert group.get("transform") == "translate(120 25)"
    assert group[0].tag == NS + "title"
    assert group[0].text == "주문 접수: 1,284"
    text = group.find(NS + "text")
    assert text is not None
    assert text.text == '주문 <접수> & "확인"'


def test_font_stack_contains_korean_system_fonts() -> None:
    family = parse(sample_scene()).get("font-family", "")
    for name in ("Apple SD Gothic Neo", "Malgun Gothic", "Noto Sans KR"):
        assert f"'{name}'" in family
    assert family.endswith("sans-serif")


def test_coordinates_are_rounded_and_negative_zero_is_zero() -> None:
    svg = Diagram(Scene(10, 10, [Circle(1 / 3, -0.0001, 2.5, fill="red")])).to_svg()
    assert '<circle cx="0.33" cy="0" r="2.5" fill="#ff0000"/>' in svg


@given(st.text(max_size=30))
def test_any_text_gives_well_formed_xml(text: str) -> None:
    scene = Scene(
        50,
        50,
        [Group([Text(0, 10, "x" + text)], title=text, id=text, data={"v": text})],
        title=text,
    )
    root = parse(scene)
    drawn = "".join(root.itertext())
    for char in text:
        if char.isalnum() and char.isascii():
            assert char in drawn


def test_spaces_are_preserved_only_when_needed() -> None:
    assert "xml:space" not in Diagram(Scene(9, 9, [Text(0, 0, "a b")])).to_svg()
    assert 'xml:space="preserve"' in Diagram(Scene(9, 9, [Text(0, 0, "a  b")])).to_svg()


def test_translucency_and_group_opacity_multiply() -> None:
    scene = Scene(9, 9, [Group([Circle(0, 0, 1, fill="#ff000080", opacity=0.5)], opacity=0.5)])
    circle = parse(scene).find(f".//{NS}circle")
    assert circle is not None
    assert float(circle.get("fill-opacity", "1")) == pytest.approx(0.125, abs=0.002)


def test_shadow_filters_are_shared_and_only_for_filled_shapes() -> None:
    shadow = Shadow(0, 2, 4)
    shapes = [Rect(i, 0, 5, 5, fill="white", shadow=shadow) for i in range(5)]
    svg = Diagram(Scene(9, 9, [*shapes, Rect(0, 0, 5, 5, stroke="red", shadow=shadow)])).to_svg()
    assert svg.count("<filter") == 1
    assert svg.count("url(#") == 5


def test_empty_and_invisible_elements_leave_no_trace() -> None:
    svg = Diagram(Scene(9, 9, [Text(0, 0, " "), Text(0, 0, "a", fill=None)])).to_svg()
    assert "<text" not in svg


def test_scale_changes_the_nominal_size_only() -> None:
    diagram = Diagram(sample_scene())
    plain, scaled = diagram.to_svg(), diagram.to_svg(scale=2)
    assert 'width="480" height="320" viewBox="0 0 240 160"' in scaled
    assert plain.split("\n")[1:] == scaled.split("\n")[1:]
    with pytest.raises(RenderError, match="scale"):
        diagram.to_svg(scale=0)


def test_notebook_output_is_responsive_svg() -> None:
    svg = Diagram(sample_scene())._repr_svg_()
    assert re.match(r"<svg [^>]*max-width:100%", svg)


def test_save_svg(tmp_path) -> None:
    diagram = Diagram(sample_scene())
    diagram.save(tmp_path / "a.SVG")
    assert (tmp_path / "a.SVG").read_bytes() == diagram.to_svg().encode()


def test_diagram_is_a_value() -> None:
    a, b = Diagram(sample_scene()), Diagram(sample_scene())
    assert a == b
    assert hash(a) == hash(b)
    assert (a.width, a.height) == (240, 160)
    assert a != "a"
    with pytest.raises(RenderError, match="Scene"):
        Diagram("nope")  # type: ignore[arg-type]


if __name__ == "__main__":
    SNAPSHOT.write_text(Diagram(sample_scene()).to_svg(), encoding="utf-8", newline="\n")
