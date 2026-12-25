"""Tests of the interactive HTML form of the diagrams of intarsia.plot."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from html.parser import HTMLParser

import pytest

import intarsia as ia
from intarsia.models import PetriNet
from intarsia.viz import Diagram, Group, Meta
from intarsia.viz._text import normalize_text

HOSTILE = [
    "</script><script>window.pwned=1</script>",
    '"><img src=x onerror="window.pwned=2">',
    "a & b ]]> <!-- c -->",
    'it\'s "quoted"\nsecond line',
    "\U0001f680 launch \ud55c\uae00",
    "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645",
    "javascript:window.pwned=3",
    '</svg></div><svg onload="window.pwned=4">',
]
SVG_TAGS = {
    "svg", "defs", "filter", "g", "rect", "circle", "ellipse", "path", "polygon", "text",
    "tspan", "title", "fegaussianblur", "feoffset", "feflood", "fecomposite", "femerge",
    "femergenode",
}  # fmt: skip
PAGE_TAGS = {"html", "head", "meta", "title", "style", "body", "div", "script"}


class Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: list[str] = []
        self.attributes: list[tuple[str, str | None]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)
        self.attributes += attrs

    def values(self, name: str) -> list[str]:
        return [value or "" for attr, value in self.attributes if attr == name]


def parse(html: str) -> Page:
    page = Page()
    page.feed(html)
    page.close()
    return page


def metas(diagram: Diagram) -> list[Meta]:
    found: list[Meta] = []

    def visit(element: object) -> None:
        if isinstance(element, Group):
            if element.meta is not None:
                found.append(element.meta)
            for child in element.children:
                visit(child)

    for element in diagram.scene.elements:
        visit(element)
    return found


def hostile_log() -> ia.EventLog:
    traces = [HOSTILE[: 4 + i % 5] for i in range(8)]
    return ia.EventLog.from_traces(traces)


def hostile_net() -> PetriNet:
    net = PetriNet()
    for place in HOSTILE[:3]:
        net.add_place(place)
    net.add_transition(HOSTILE[3], label=HOSTILE[4])
    net.add_transition(HOSTILE[5], label=HOSTILE[7])
    net.add_arc(HOSTILE[0], HOSTILE[3])
    net.add_arc(HOSTILE[3], HOSTILE[1], 2)
    net.add_arc(HOSTILE[1], HOSTILE[5])
    net.add_arc(HOSTILE[5], HOSTILE[2])
    net.initial_marking = {HOSTILE[0]: 1}
    return net


def diagrams() -> dict[str, Diagram]:
    log = ia.EventLog.from_text("abcd*6, acbd*3, abxd*2", start="2024-01-01", step="90m")
    other = ia.EventLog.from_text("abcd*2, acbd*7, ad*2", start="2024-01-01", step="2h")
    net = PetriNet()
    for place in ("p0", "p1"):
        net.add_place(place)
    net.add_transition("t", label="register")
    net.add_arc("p0", "t")
    net.add_arc("t", "p1", 2)
    net.initial_marking = {"p0": 3}
    return {
        "process_map": ia.plot.process_map(log),
        "difference_map": ia.plot.difference_map(log, other, labels=("before", "after")),
        "petri_net": ia.plot.petri_net(net),
        "process_tree": ia.plot.process_tree(ia.seq("a", ia.xor("b", "c"))),
        "network": ia.plot.network({("Mina", "Jun"): 4.0, ("Jun", "Sora"): 1.0}),
    }


@pytest.mark.parametrize("name", ["process_map", "difference_map", "petri_net", "network"])
def test_every_edge_names_two_nodes_of_the_diagram(name: str) -> None:
    found = metas(diagrams()[name])
    keys = [m.key for m in found if m.role == "node"]
    assert len(keys) == len(set(keys)) > 1
    edges = [m for m in found if m.role == "edge"]
    assert edges
    for edge in [m for m in found if m.role != "node"]:
        assert edge.source in keys
        assert edge.target in keys
        assert edge.label


def test_every_diagram_has_an_interactive_form() -> None:
    for name, diagram in diagrams().items():
        html = diagram.to_html()
        page = parse(html)
        assert page.tags.count("script") == 1, name
        assert page.values("data-ia-role").count("node") >= 2, name
        assert set(page.tags) <= SVG_TAGS | PAGE_TAGS, name
        # the static form did not change
        assert "data-ia" not in diagram.to_svg(), name


def test_process_map_tooltips_carry_every_metric() -> None:
    log = ia.datasets.request_handling()
    found = metas(ia.plot.process_map(log, metric="mean_duration"))
    nodes = {m.label: dict(m.info) for m in found if m.role == "node"}
    assert nodes["register request"] == {"Frequency": "6", "Cases starting here": "6"}
    assert nodes["decide"]["Frequency"] == "9"
    assert nodes["Start"] == {}
    edges = {m.label: m for m in found if m.role == "edge"}
    row = dict(edges["decide \u2192 reject request"].info)
    assert list(row) == [
        "Frequency",
        "Mean time between activities",
        "Median time between activities",
        "Shortest time between activities",
        "Longest time between activities",
    ]
    assert row["Frequency"] == "3"
    assert row["Mean time between activities"] == "13h 20m"
    assert dict(edges["Start \u2192 register request"].info) == {"Cases": "6"}
    # an edge label says the same as the edge it belongs to
    labels = {(m.source, m.target): m for m in found if m.role == "label"}
    for edge in edges.values():
        if (edge.source, edge.target) in labels:
            assert labels[edge.source, edge.target].info == edge.info
    # the number in the tooltip is the number drawn on the map
    svg = ia.plot.process_map(log, metric="mean_duration").to_svg()
    assert ">13h 20m<" in svg


def test_tooltips_use_the_callers_format() -> None:
    log = ia.EventLog.from_text("ab*1500")
    found = metas(ia.plot.process_map(log, format=lambda v: f"<{v:.0f}>"))
    assert dict(next(m for m in found if m.label == "a").info)["Frequency"] == "<1500>"


def test_difference_map_tooltips_show_both_sides() -> None:
    found = metas(diagrams()["difference_map"])
    row = dict(next(m for m in found if m.label == "x").info)
    assert list(row)[:5] == [
        "Share of cases, change",
        "Share of cases, before",
        "Share of cases, after",
        "Frequency, before",
        "Frequency, after",
    ]
    assert row["Share of cases, change"] == "only before \u00b7 \u221218 pp"
    assert (row["Frequency, before"], row["Frequency, after"]) == ("2", "0")


def test_petri_net_and_tree_tooltips() -> None:
    net = {m.label: dict(m.info) for m in metas(diagrams()["petri_net"])}
    assert net["Place p0"] == {"Tokens": "3"}
    assert net["register \u2192 place p1"] == {"Weight": "2"}
    found = metas(diagrams()["process_tree"])
    assert [m.label for m in found if m.role == "node"] == [
        "Sequence",
        "a",
        "Exclusive choice",
        "b",
        "c",
    ]
    branches = [(m.source, m.target, m.label) for m in found if m.role == "edge"]
    assert len(branches) == 4
    assert ("n0", "n2", "Sequence \u2192 Exclusive choice") in branches


@pytest.mark.parametrize(
    "draw",
    [
        lambda: ia.plot.process_map(hostile_log(), title=HOSTILE[0]),
        lambda: ia.plot.difference_map(hostile_log(), ia.EventLog.from_traces([HOSTILE[2:6]] * 3)),
        lambda: ia.plot.petri_net(hostile_net(), place_labels=True, title=HOSTILE[1]),
        lambda: ia.plot.process_tree(ia.seq(HOSTILE[0], ia.xor(*HOSTILE[1:5]), *HOSTILE[5:])),
        lambda: ia.plot.network({(HOSTILE[i], HOSTILE[i + 1]): i + 1.0 for i in range(7)}),
    ],
    ids=["process_map", "difference_map", "petri_net", "process_tree", "network"],
)
def test_hostile_labels_stay_text_in_every_diagram(draw) -> None:
    diagram = draw()
    html = diagram.to_html()
    page = parse(html)
    assert set(page.tags) <= SVG_TAGS | PAGE_TAGS
    assert page.tags.count("script") == 1
    assert page.tags.count("svg") == 1
    assert "img" not in page.tags
    assert not [name for name, _ in page.attributes if name.startswith("on")]
    assert not page.values("src")
    assert not page.values("href")
    assert html.lower().count("<script") == html.lower().count("</script") == 1
    shown = set(page.values("data-ia-label"))
    wanted = {normalize_text(label) for label in HOSTILE}
    assert len({label for label in wanted if any(label in text for text in shown)}) >= 5
    for raw in page.values("data-ia-info"):
        json.loads(raw)
    # both forms of the picture are well-formed XML
    ET.fromstring(diagram.to_svg())
    ET.fromstring(html[html.index("<svg") : html.index("</svg>") + len("</svg>")])
    assert not re.search(r"<(img|iframe|object|embed|link)\b", html, re.IGNORECASE)
