"""PNML and PTML."""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given

import intarsia as ia
from intarsia.io import read_pnml, read_ptml, write_pnml, write_ptml
from intarsia.testing import strategies as ist

from .conftest import petri_nets, texts


def doc(text: str) -> io.BytesIO:
    return io.BytesIO(text.encode("utf-8"))


@given(petri_nets())
def test_pnml_round_trip(tmp_path_factory: Any, net: ia.PetriNet) -> None:
    path = tmp_path_factory.getbasetemp() / "net.pnml"
    write_pnml(net, path)
    back = read_pnml(path)
    assert back == net
    assert back.name == net.name
    ids = [e.get("id") for e in ET.parse(path).iter() if e.get("id")]
    assert len(set(ids)) == len(ids)
    assert all(re.fullmatch(r"[A-Za-z_][\w.-]*", i or "") for i in ids)


FOREIGN = """<?xml version="1.0"?>
<pnml><net id="n" type="http://www.pnml.org/version-2009/grammar/pnmlcoremodel">
 <name><text>demo</text></name>
 <page id="g1">
  <place id="p1"><name><text>{first}</text></name><graphics><position x="1" y="2"/></graphics>
    <initialMarking><text> 1 </text></initialMarking></place>
  <transition id="t1"><name><text>pay</text></name></transition>
  <transition id="t2"><name><text>tau split</text></name>
    <toolspecific tool="ProM" version="6.4" activity="$invisible$"/></transition>
  <transition id="t3"/>
  <referencePlace id="r1" ref="p2"/>
  <arc id="a1" source="p1" target="t1"><inscription><text>2</text></inscription>
    <arctype><text>normal</text></arctype></arc>
  <arc id="a2" source="t1" target="r1"/>
 </page>
 <page id="g2"><place id="p2"><name><text>end</text></name></place></page>
 <finalmarkings><marking><place idref="p1"><text>0</text></place>
   <place idref="p2"><text>1</text></place></marking></finalmarkings>
</net></pnml>"""


def test_pnml_of_other_tools() -> None:
    net = read_pnml(doc(FOREIGN.format(first="start")))
    assert net.name == "demo"
    assert [p.name for p in net.places] == ["end", "start"]
    assert {t.name: t.label for t in net.transitions} == {"t1": "pay", "t2": None, "t3": None}
    assert {(a.name, b.name): w for (a, b), w in net.arcs.items()} == {
        ("start", "t1"): 2,
        ("t1", "end"): 1,
    }
    assert net.initial_marking == ia.Marking(["start"])
    assert net.final_marking == ia.Marking(["end"])
    # Names that repeat cannot identify places: ids do.
    assert [p.name for p in read_pnml(doc(FOREIGN.format(first="end"))).places] == ["p1", "p2"]


def test_pnml_several_final_markings() -> None:
    more = "</marking><marking><place idref='p1'><text>1</text></place></marking></finalmarkings>"
    text = FOREIGN.format(first="start").replace("</marking></finalmarkings>", more)
    with pytest.warns(UserWarning, match="2 final markings"):
        assert read_pnml(doc(text)).final_marking == ia.Marking(["end"])


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("</pnml>", "", "not well-formed"),
        ("pnml>", "petri>", "not"),
        ('target="t1"', 'target="zz"', "unknown node 'zz'"),
        ('target="t1"', 'target="p2"', "must connect a place and a transition"),
        ('target="t1"', "", "no 'target' attribute"),
        ("normal", "inhibitor", "type 'inhibitor' are not supported"),
        ('ref="p2"', 'ref="p9"', "unknown 'p9'"),
        ('ref="p2"', 'ref="r1"', "unknown 'r1'"),
        ("<text> 1 </text>", "<text>one</text>", "not a number"),
        ("<text> 1 </text>", "<text>-1</text>", "initial marking of 'p1': '-1' is not a number"),
        ("<text> 1 </text>", "<text>1.5</text>", "'1.5' is not a number"),
        ("<text>2</text>", "<text>1, 2</text>", "inscription of the arc .* is not a number"),
        ("<text> 1 </text>", f"<text>1{'0' * 5000}</text>", "BytesIO.*not a number"),
        ('id="t2"', 'id="t1"', "already has a node"),
    ],
)
def test_malformed_pnml(old: str, new: str, message: str) -> None:
    text = FOREIGN.format(first="start")
    assert old in text
    with pytest.raises(ia.ParseError, match=message):
        read_pnml(doc(text.replace(old, new)))


def test_pnml_without_net() -> None:
    with pytest.raises(ia.ParseError, match="no <net>"):
        read_pnml(doc("<pnml/>"))
    with pytest.raises(ia.ParseError, match="without places"):
        read_pnml(doc("<pnml><net id='n'/></pnml>"))
    with pytest.raises(TypeError, match="PetriNet"):
        write_pnml(ia.tau(), "x.pnml")  # type: ignore[arg-type]


@given(ist.process_trees(max_leaves=10), texts())
def test_ptml_round_trip(tmp_path_factory: Any, tree: ia.ProcessTree, label: str) -> None:
    path = tmp_path_factory.getbasetemp() / "tree.ptml"
    tree = tree.map_labels({"a": label})
    write_ptml(tree, path)
    assert read_ptml(path) == tree


def test_ptml_loops_with_alternatives(tmp_path: Path) -> None:
    path = tmp_path / "tree.ptml"
    trees = [
        ia.loop("a", "b", "c"),
        ia.loop("a", ia.xor("b", "c")),
        ia.loop("a", ia.loop("b", "c", ia.tau()), "d"),
        ia.loop("a"),
        ia.tau(),
        ia.seq("a"),
        ia.par("a", "b", "c"),
    ]
    for tree in trees:
        write_ptml(tree, path)
        assert read_ptml(path) == tree
        for loop in (e for e in ET.parse(path).iter("xorLoop")):
            edges = [
                e for e in ET.parse(path).iter("parentsNode") if e.get("sourceId") == loop.get("id")
            ]
            assert len(edges) == 3


PTML = """<ptml><processTree id="t" name="" root="r">
<xorLoop id="r" name=""/><manualTask id="b" name="work"/><manualTask id="d" name="fix"/>
<{exit} id="x" name="leave"/>
<parentsNode id="1" sourceId="r" targetId="b"/><parentsNode id="2" sourceId="r" targetId="d"/>
<parentsNode id="3" sourceId="r" targetId="x"/></processTree></ptml>"""


def test_ptml_of_other_tools() -> None:
    assert read_ptml(doc(PTML.format(exit="automaticTask"))) == ia.loop("work", "fix")
    visible = read_ptml(doc(PTML.format(exit="manualTask")))
    assert visible == ia.seq(ia.loop("work", "fix"), "leave")


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("</ptml>", "", "not well-formed"),
        ("<xorLoop", "<or", "operator <or> has no counterpart"),
        ('targetId="x"', 'targetId="zz"', "unknown node 'zz'"),
        ('targetId="x"', 'targetId="r"', "reached twice"),
        ('root="r"', 'root="q"', "unknown node 'q'"),
        ("processTree", "tree", "no <processTree>"),
        ("ptml>", "pnml>", "not a PTML file"),
        ('sourceId="r"', 'sourceId="b"', "a loop needs"),
    ],
)
def test_malformed_ptml(old: str, new: str, message: str) -> None:
    text = PTML.format(exit="automaticTask")
    assert old in text
    with pytest.raises(ia.ParseError, match=message):
        read_ptml(doc(text.replace(old, new)))
    with pytest.raises(TypeError, match="ProcessTree"):
        write_ptml("a", "x.ptml")  # type: ignore[arg-type]


def test_deep_trees(tmp_path: Path) -> None:
    tree = ia.ProcessTree.leaf("a")
    for _ in range(400):
        tree = ia.seq(tree, "b")
    write_ptml(tree, tmp_path / "deep.ptml")
    assert str(read_ptml(tmp_path / "deep.ptml")) == str(tree)


def test_token_counts_of_other_tools() -> None:
    text = FOREIGN.format(first="start").replace("<text>2</text>", "<text>Default,2</text>")
    assert read_pnml(doc(text)).arcs == read_pnml(doc(FOREIGN.format(first="start"))).arcs


def test_bottomless_xml() -> None:
    deep = "<x>" * 100_000 + "</x>" * 100_000
    with pytest.raises(ia.ParseError, match="BytesIO"):
        ia.read_xes(
            doc(f"<log><trace><event>{deep.replace('x>', 'string>')}</event></trace></log>")
        )
    with pytest.raises(ia.ParseError, match="BytesIO"):
        read_pnml(doc(f"<pnml>{deep}</pnml>"))
