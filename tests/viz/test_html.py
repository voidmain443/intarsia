"""Tests of element metadata and of the interactive HTML output of a diagram."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from html.parser import HTMLParser

import pytest

from intarsia.viz import Circle, Diagram, Group, Meta, Path, Rect, RenderError, Scene, Shadow, Text
from intarsia.viz._html import _SCRIPT, InteractiveDiagram
from intarsia.viz._svg import render_svg

HOSTILE = [
    "</script><script>window.pwned=1</script>",
    '"><img src=x onerror="window.pwned=2">',
    "a & b ]]> <!-- c -->",
    'it\'s "quoted"\nsecond line',
    "\U0001f680 launch \ud55c\uae00",
    "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645",
    "javascript:window.pwned=3",
    '</svg></div><svg onload="window.pwned=4">',
    "tab\there \u2028 separator \x0b control",
]


def scene(labels: list[str] | None = None, *, meta: bool = True) -> Scene:
    labels = labels or ["Register", "Decide"]
    elements = []
    for i, label in enumerate(labels):
        elements.append(
            Group(
                [Rect(-30, -10, 60, 20, fill="#cfe3fb", shadow=Shadow()), Text(0, 0, label, 11)],
                translate=(50, 30 + 50 * i),
                title=label,
                classes=("node",),
                data={"activity": label},
                meta=Meta("node", key=f"n{i}", label=label, info={"Frequency": "1,204"})
                if meta
                else None,
            )
        )
    for i in range(len(labels) - 1):
        elements.append(
            Group(
                [Path.line([(50, 40 + 50 * i), (50, 70 + 50 * i)], stroke="#555555")],
                meta=Meta(
                    "edge",
                    source=f"n{i}",
                    target=f"n{i + 1}",
                    label=f"{labels[i]} \u2192 {labels[i + 1]}",
                    info=[("Frequency", "12"), ("Mean duration", "3h 5m")],
                )
                if meta
                else None,
            )
        )
    return Scene(100, 50 * len(labels) + 10, elements, title="Two steps")


class Page(HTMLParser):
    """Collects what a browser would see: tags, attributes and text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: list[str] = []
        self.attributes: list[tuple[str, str, str | None]] = []
        self.text: list[str] = []
        self.scripts: list[str] = []
        self._in_script = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)
        self.attributes += [(tag, name, value) for name, value in attrs]
        self._in_script = tag == "script"

    def handle_endtag(self, tag: str) -> None:
        self._in_script = False

    def handle_data(self, data: str) -> None:
        (self.scripts if self._in_script else self.text).append(data)

    def values(self, name: str) -> list[str]:
        return [value or "" for _, attr, value in self.attributes if attr == name]


def parse(html: str) -> Page:
    page = Page()
    page.feed(html)
    page.close()
    return page


# ---------------------------------------------------------------------- metadata


def test_meta_keeps_order_and_normalizes_text() -> None:
    meta = Meta("edge", source="a", target="b", info={"z": 1, "a": "x\r\ny"})
    assert meta.info == (("z", "1"), ("a", "x\ny"))
    assert Meta("node", key=3, label="a\x00b").key == "3"
    assert Meta("node", label="a\x00b").label == "a\ufffdb"
    assert hash(meta) == hash(
        Meta("edge", source="a", target="b", info=[("z", "1"), ("a", "x\ny")])
    )


def test_meta_is_validated() -> None:
    with pytest.raises(RenderError, match="role"):
        Meta("arrow")  # type: ignore[arg-type]
    with pytest.raises(RenderError, match="Meta"):
        Group([Circle(0, 0, 2)], meta="node")  # type: ignore[arg-type]


def test_static_svg_does_not_depend_on_metadata() -> None:
    with_meta, without = scene(), scene(meta=False)
    assert render_svg(with_meta) == render_svg(without)
    assert Diagram(with_meta).to_svg() == Diagram(without).to_svg()
    assert "data-ia" not in Diagram(with_meta)._repr_svg_()


def test_metadata_becomes_data_attributes() -> None:
    svg = render_svg(scene(), metadata=True)
    root = ET.fromstring(svg)
    nodes = [g for g in root.iter("{http://www.w3.org/2000/svg}g") if g.get("data-ia-role")]
    assert [g.get("data-ia-role") for g in nodes] == ["node", "node", "edge"]
    assert nodes[0].get("data-ia-key") == "n0"
    assert nodes[0].get("data-ia-label") == "Register"
    assert json.loads(nodes[0].get("data-ia-info") or "") == [["Frequency", "1,204"]]
    assert (nodes[2].get("data-ia-from"), nodes[2].get("data-ia-to")) == ("n0", "n1")
    assert json.loads(nodes[2].get("data-ia-info") or "")[1] == ["Mean duration", "3h 5m"]
    # everything else is the static picture
    assert re.sub(r' data-ia-[a-z]+="[^"]*"', "", svg) == render_svg(scene())


# ---------------------------------------------------------------------- HTML


def test_html_is_one_self_contained_document() -> None:
    html = Diagram(scene()).to_html()
    assert html.startswith("<!DOCTYPE html>")
    page = parse(html)
    assert page.tags.count("script") == 1
    assert page.tags.count("svg") == 1
    # nothing is fetched: no sources, links, imports or remote urls
    assert not page.values("src")
    assert not page.values("href")
    assert "link" not in page.tags
    assert "iframe" not in page.tags
    assert "@import" not in html
    assert "@font-face" not in html
    assert set(re.findall(r"https?://[^\"' )]+", html)) == {"http://www.w3.org/2000/svg"}
    assert all(url.startswith("#") for url in re.findall(r"url\(([^)]*)\)", html))
    assert Diagram(scene()).to_html() == html


def test_html_contains_the_static_picture() -> None:
    diagram = Diagram(scene())
    html = diagram.to_html(full=False)
    assert not html.startswith("<!DOCTYPE")
    start, end = html.index("<svg"), html.index("</svg>") + len("</svg>")
    embedded = re.sub(r' data-ia-[a-z]+="[^"]*"', "", html[start:end])
    embedded = re.sub(r"intarsia-[0-9a-f]{8}-shadow", "intarsia-shadow", embedded)
    assert embedded == diagram.to_svg(responsive=True).strip()
    # the tooltip of browsers without scripts is still there
    assert "<title>Register</title>" in html


def test_fragments_share_no_ids_and_no_globals() -> None:
    first = Diagram(scene()).to_html(full=False)
    second = Diagram(scene(["Other", "Steps", "Here"])).to_html(full=False)
    ids_first, ids_second = (set(parse(text).values("id")) for text in (first, second))
    assert ids_first
    assert ids_second
    assert not ids_first & ids_second
    assert all(re.fullmatch(r"intarsia-[0-9a-f]{8}-shadow-[0-9a-f]+", name) for name in ids_first)
    # the script is one closure: it declares nothing outside and uses no ids
    assert _SCRIPT.startswith("(function(){") and _SCRIPT.endswith("})();")  # noqa: PT018
    assert "getElementById" not in _SCRIPT
    assert "window." not in _SCRIPT


def test_script_never_builds_markup_or_code_from_data() -> None:
    for forbidden in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert forbidden not in _SCRIPT
    assert "new Function" not in _SCRIPT
    assert "textContent" in _SCRIPT
    assert "</script" not in _SCRIPT.lower()


def test_title_and_page_are_escaped() -> None:
    html = Diagram(scene()).to_html(title="a</title><script>x</script>")
    page = parse(html)
    assert page.tags.count("script") == 1
    assert "a</title><script>x</script>" in page.text


def test_hostile_labels_stay_text() -> None:
    diagram = Diagram(scene(HOSTILE))
    html = diagram.to_html()
    page = parse(html)
    assert set(page.tags) <= {
        "html", "head", "meta", "title", "style", "body", "div", "script",
        "svg", "defs", "filter", "g", "rect", "path", "polygon", "text", "tspan",
        "fegaussianblur", "feoffset", "feflood", "fecomposite", "femerge", "femergenode",
    }  # fmt: skip
    assert page.tags.count("script") == 1
    assert page.tags.count("svg") == 1
    assert not [name for _, name, _ in page.attributes if name.startswith("on")]
    assert page.scripts == [_SCRIPT]
    expected = [Meta("node", label=label).label for label in HOSTILE]
    assert page.values("data-ia-label")[: len(HOSTILE)] == expected
    for raw in page.values("data-ia-info"):
        assert all(len(row) == 2 for row in json.loads(raw))
    # the picture inside is well-formed XML with the labels as text
    ET.fromstring(diagram.to_svg())
    svg = html[html.index("<svg") : html.index("</svg>") + len("</svg>")]
    labels = [g.get("data-ia-label") for g in ET.fromstring(svg).iter() if g.get("data-ia-key")]
    assert labels == expected


def test_interactive_object_and_saving(tmp_path) -> None:
    diagram = Diagram(scene())
    assert not hasattr(diagram, "_repr_html_")  # the static SVG stays the default display
    shown = diagram.interactive()
    assert isinstance(shown, InteractiveDiagram)
    assert repr(shown) == "InteractiveDiagram(100 x 110)"
    assert shown._repr_html_() == diagram.to_html(full=False)
    assert shown.to_html() == diagram.to_html()
    for name in ("map.html", "map.HTM"):
        diagram.save(tmp_path / name)
        assert (tmp_path / name).read_text(encoding="utf-8") == diagram.to_html()
    diagram.save(tmp_path / "map.svg")
    assert "data-ia" not in (tmp_path / "map.svg").read_text(encoding="utf-8")


def test_dark_background_gets_a_light_tooltip() -> None:
    dark = Scene(50, 50, [Circle(25, 25, 5, fill="#ffffff")], background="#101418")
    assert "--ia-tip-bg:#f4f4f4" in Diagram(dark).to_html()
    assert "--ia-tip-bg:#202124" in Diagram(scene()).to_html()
