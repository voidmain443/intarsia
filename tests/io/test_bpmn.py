"""read_bpmn and write_bpmn: BPMN 2.0 XML as modeling tools write and read it."""

from __future__ import annotations

import gzip
import io
import itertools
import re
import tempfile
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from hypothesis import given, settings

import intarsia as ia
from intarsia.convert import to_bpmn, to_petri
from intarsia.io._bpmn import read_bpmn, write_bpmn
from intarsia.models import loop, par, seq, tau, xor
from intarsia.models.bpmn import BPMN, BPMNFlow, BPMNNode
from intarsia.testing import strategies as ist

MODEL = "http://www.omg.org/spec/BPMN/20100524/MODEL"
DI = "http://www.omg.org/spec/BPMN/20100524/DI"
DC = "http://www.omg.org/spec/DD/20100524/DC"
OMGDI = "http://www.omg.org/spec/DD/20100524/DI"
NESTED = seq("register", xor(par("approve", "notify"), "reject", tau()), loop("pack", "repack"))


def parse(text: str, **options: str) -> BPMN:
    return read_bpmn(io.BytesIO(text.encode("utf-8")), **options)


def wrap(body: str, prefix: str = "") -> str:
    """A definitions element around ``body``, with or without a namespace prefix."""
    p = f"{prefix}:" if prefix else ""
    xmlns = f"xmlns:{prefix}" if prefix else "xmlns"
    return f'<?xml version="1.0" encoding="UTF-8"?><{p}definitions {xmlns}="{MODEL}">{body}</{p}definitions>'


RICH = BPMN(
    [
        BPMNNode("s", "start", "order received", "message", "Sales"),
        BPMNNode("check", "task", "check stock", "serviceTask", "Sales"),
        BPMNNode("g", "inclusive", "what to do?"),
        BPMNNode("a", "task", "ship", "userTask", "Warehouse"),
        BPMNNode("b", "task", "invoice", "sendTask", "Finance"),
        BPMNNode("j", "inclusive"),
        BPMNNode("wait", "intermediate", "wait 2 days", "catch:timer"),
        BPMNNode("sub", "task", "collapsed", "subProcess"),
        BPMNNode("ev", "event_based"),
        BPMNNode("m1", "intermediate", "paid", "catch:message"),
        BPMNNode("m2", "intermediate", "", "throw"),
        BPMNNode("x", "exclusive"),
        BPMNNode("e", "end", "done"),
    ],
    [
        BPMNFlow("f1", "s", "check"),
        BPMNFlow("f2", "check", "g"),
        BPMNFlow("f3", "g", "a", "in stock"),
        BPMNFlow("f4", "g", "b"),
        BPMNFlow("f5", "a", "j"),
        BPMNFlow("f6", "b", "j"),
        BPMNFlow("f7", "j", "wait"),
        BPMNFlow("f8", "wait", "sub"),
        BPMNFlow("f9", "sub", "ev"),
        BPMNFlow("f10", "ev", "m1"),
        BPMNFlow("f11", "ev", "m2"),
        BPMNFlow("f12", "m1", "x"),
        BPMNFlow("f13", "m2", "x"),
        BPMNFlow("f14", "x", "e"),
    ],
    name="Order to cash",
)


# ---------------------------------------------------------------- round trips


@pytest.mark.parametrize(
    "model",
    [
        to_bpmn(NESTED),
        to_bpmn(ia.discover.dfg(ia.EventLog.from_text("abcd*3, acbd*2, aed"))),
        to_bpmn(seq("주문 접수", xor('배송 <빠른> & "안전"', "주문 취소 'x'"))),
        to_bpmn(tau()),
        RICH,
        BPMN(),
    ],
    ids=["tree", "dfg", "hangul", "empty process", "rich", "nothing"],
)
def test_round_trip(tmp_path: Path, model: BPMN) -> None:
    path = tmp_path / "model.bpmn"
    write_bpmn(model, path)
    back = read_bpmn(path)
    assert back == model
    assert back.name == model.name
    assert back.nodes == model.nodes
    assert back.flows == model.flows


@settings(deadline=None, max_examples=50)
@given(ist.process_trees(max_leaves=6, activities=["a", "나", "<c & d>", 'e "f"', " g "]))
def test_round_trip_of_any_tree(tree: ia.ProcessTree) -> None:
    model = to_bpmn(tree)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "m.bpmn"
        write_bpmn(model, path)
        assert read_bpmn(path) == model


def test_writing_is_deterministic_and_plain(tmp_path: Path) -> None:
    model = to_bpmn(NESTED)
    write_bpmn(model, tmp_path / "a.bpmn")
    write_bpmn(model, tmp_path / "b.bpmn")
    data = (tmp_path / "a.bpmn").read_bytes()
    assert data == (tmp_path / "b.bpmn").read_bytes()
    assert data.startswith(b'<?xml version="1.0" encoding="UTF-8"?>\n<definitions ')
    assert data.endswith(b"</definitions>\n")
    assert b"\r" not in data


def test_the_diagram_part_places_every_shape_and_edge(tmp_path: Path) -> None:
    model = to_bpmn(NESTED)
    write_bpmn(model, tmp_path / "m.bpmn")
    root = ET.parse(tmp_path / "m.bpmn").getroot()
    plane = root.find(f"{{{DI}}}BPMNDiagram/{{{DI}}}BPMNPlane")
    assert plane is not None
    assert plane.get("bpmnElement") == root.find(f"{{{MODEL}}}process").get("id")  # type: ignore[union-attr]
    shapes = {
        s.get("bpmnElement"): s.find(f"{{{DC}}}Bounds") for s in plane.findall(f"{{{DI}}}BPMNShape")
    }
    edges = {
        e.get("bpmnElement"): e.findall(f"{{{OMGDI}}}waypoint")
        for e in plane.findall(f"{{{DI}}}BPMNEdge")
    }
    assert set(shapes) == {node.id for node in model.nodes}
    assert set(edges) == {flow.id for flow in model.flows}
    for node in model.nodes:
        bounds = shapes[node.id]
        assert bounds is not None
        size = (float(bounds.get("width", 0)), float(bounds.get("height", 0)))
        assert size == (
            (100.0, 80.0) if node.is_task else (50.0, 50.0) if node.is_gateway else (36.0, 36.0)
        )
        assert float(bounds.get("x", -1)) >= 0
        assert float(bounds.get("y", -1)) >= 0
    for flow in model.flows:
        points = [(float(p.get("x", 0)), float(p.get("y", 0))) for p in edges[flow.id]]
        assert len(points) >= 2
        for (x1, y1), (x2, y2) in itertools.pairwise(points):
            assert x1 == x2 or y1 == y2
        for (x, y), key in ((points[0], flow.source), (points[-1], flow.target)):
            b = shapes[key]
            assert b is not None
            left, top = float(b.get("x", 0)), float(b.get("y", 0))
            assert left - 0.11 <= x <= left + float(b.get("width", 0)) + 0.11
            assert top - 0.11 <= y <= top + float(b.get("height", 0)) + 0.11
    ids = [element.get("id") for element in root.iter() if element.get("id")]
    assert len(ids) == len(set(ids))


def test_layout_can_be_left_out_or_turned(tmp_path: Path) -> None:
    model = to_bpmn(NESTED)
    write_bpmn(model, tmp_path / "bare.bpmn", layout=False)
    assert b"BPMNDiagram" not in (tmp_path / "bare.bpmn").read_bytes()
    assert read_bpmn(tmp_path / "bare.bpmn") == model
    write_bpmn(model, tmp_path / "down.bpmn", direction="TB")
    assert read_bpmn(tmp_path / "down.bpmn") == model
    assert (tmp_path / "down.bpmn").read_bytes() != (tmp_path / "bare.bpmn").read_bytes()


def test_ids_that_xml_does_not_allow_are_replaced(tmp_path: Path) -> None:
    model = BPMN(
        [("1 start", "start"), ("주문", "task", "주문"), ("end", "end")],
        [BPMNFlow("a b", "1 start", "주문"), BPMNFlow("f", "주문", "end")],
    )
    write_bpmn(model, tmp_path / "m.bpmn")
    back = read_bpmn(tmp_path / "m.bpmn")
    assert back.activities == ("주문",)
    assert (back.n_nodes, back.n_flows) == (3, 2)
    assert to_petri(back) == to_petri(back)
    assert [node.kind for node in back.nodes] == ["start", "task", "end"]


def test_compressed_files_and_the_generic_reader(tmp_path: Path) -> None:
    model = to_bpmn(NESTED)
    write_bpmn(model, tmp_path / "m.bpmn.gz")
    with gzip.open(tmp_path / "m.bpmn.gz") as handle:
        assert handle.read().startswith(b"<?xml")
    assert read_bpmn(tmp_path / "m.bpmn.gz") == model
    ia.write(model, tmp_path / "n.bpmn")
    assert ia.read(tmp_path / "n.bpmn") == model
    assert ia.io.read_bpmn(tmp_path / "n.bpmn") == model
    with pytest.raises(TypeError, match="BPMN"):
        write_bpmn(NESTED, tmp_path / "x.bpmn")  # type: ignore[arg-type]


# ---------------------------------------------------------------- files of other tools


def test_prefixes_and_namespaces_in_any_form() -> None:
    body = (
        '<{p}process id="P" name="Claims"><{p}startEvent id="s"/>'
        '<{p}userTask id="t" name="  check \n claim "/><{p}endEvent id="e"/>'
        '<{p}sequenceFlow id="f1" sourceRef="s" targetRef="t"/>'
        '<{p}sequenceFlow id="f2" sourceRef="t" targetRef="e" name="ok"/></{p}process>'
    )
    plain = parse(wrap(body.format(p="")))
    for prefix in ("bpmn", "bpmn2", "semantic", "x"):
        assert parse(wrap(body.format(p=prefix + ":"), prefix)) == plain
    assert plain.name == "Claims"
    # a literal line break in an attribute is a space to every XML parser; nothing else changes
    assert plain.node("t") == BPMNNode("t", "task", "  check   claim ", "userTask")
    assert plain.flow("f2").name == "ok"


def test_everything_that_routes_no_tokens_is_ignored() -> None:
    text = wrap(
        '<collaboration id="c"><participant id="pt" name="Insurer" processRef="P"/></collaboration>'
        '<process id="P"><documentation>about</documentation>'
        '<extensionElements><x:thing xmlns:x="urn:x" id="zzz"/></extensionElements>'
        '<laneSet id="ls"><lane id="l1" name="Clerk"><flowNodeRef>s</flowNodeRef><flowNodeRef>t</flowNodeRef></lane>'
        '<lane id="l2" name="Boss"><flowNodeRef>e</flowNodeRef></lane></laneSet>'
        '<dataObject id="d"/><dataObjectReference id="dr" dataObjectRef="d"/>'
        '<textAnnotation id="ta"><text>note</text></textAnnotation>'
        '<association id="as" sourceRef="t" targetRef="ta"/>'
        '<startEvent id="s"><outgoing>f1</outgoing></startEvent>'
        '<task id="t" name="check"><incoming>f1</incoming><outgoing>f2</outgoing>'
        '<dataOutputAssociation id="doa"><targetRef>dr</targetRef></dataOutputAssociation></task>'
        '<endEvent id="e"/>'
        '<sequenceFlow id="f1" sourceRef="s" targetRef="t"/>'
        '<sequenceFlow id="f2" sourceRef="t" targetRef="e">'
        "<conditionExpression>${amount &gt; 10}</conditionExpression></sequenceFlow>"
        "</process>"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = parse(text)
    assert model.name == "Insurer"
    assert [(node.id, node.lane) for node in model.nodes] == [
        ("s", "Clerk"),
        ("t", "Clerk"),
        ("e", "Boss"),
    ]
    assert model.lanes == ("Clerk", "Boss")
    assert model.n_flows == 2


def test_kinds_and_triggers_are_kept() -> None:
    text = wrap(
        '<process id="P"><startEvent id="s"><timerEventDefinition/></startEvent>'
        '<eventBasedGateway id="g"/>'
        '<intermediateCatchEvent id="c" name="reply"><messageEventDefinition/></intermediateCatchEvent>'
        '<intermediateThrowEvent id="t"/>'
        '<callActivity id="call" name="bill" calledElement="other"/>'
        '<subProcess id="sub" name="collapsed"/>'
        '<inclusiveGateway id="o"/><exclusiveGateway id="x"/><parallelGateway id="p"/>'
        '<endEvent id="e"><errorEventDefinition/></endEvent>'
        '<sequenceFlow sourceRef="s" targetRef="g"/><sequenceFlow sourceRef="g" targetRef="c"/>'
        '<sequenceFlow sourceRef="g" targetRef="t"/><sequenceFlow sourceRef="c" targetRef="call"/>'
        '<sequenceFlow sourceRef="t" targetRef="sub"/><sequenceFlow sourceRef="call" targetRef="x"/>'
        '<sequenceFlow sourceRef="sub" targetRef="x"/><sequenceFlow sourceRef="x" targetRef="e"/>'
        "</process>"
    )
    model = parse(text)
    found = {node.id: (node.kind, node.subtype) for node in model.nodes}
    assert found == {
        "s": ("start", "timer"),
        "g": ("event_based", ""),
        "c": ("intermediate", "catch:message"),
        "t": ("intermediate", "throw"),
        "call": ("task", "callActivity"),
        "sub": ("task", "subProcess"),
        "o": ("inclusive", ""),
        "x": ("exclusive", ""),
        "p": ("parallel", ""),
        "e": ("end", "error"),
    }
    assert [flow.id for flow in model.flows][:2] == ["flow1", "flow2"]


SUBPROCESS = (
    '<process id="P"><startEvent id="s"/><task id="a" name="a"/>'
    '<subProcess id="sub" name="handle">'
    '<startEvent id="ss"/><task id="b" name="b"/><task id="c" name="c"/><endEvent id="se"/>'
    '<sequenceFlow id="i1" sourceRef="ss" targetRef="b"/>'
    '<sequenceFlow id="i2" sourceRef="b" targetRef="c"/>'
    '<sequenceFlow id="i3" sourceRef="c" targetRef="se"/>'
    "</subProcess>"
    '<endEvent id="e"/>'
    '<sequenceFlow id="f1" sourceRef="s" targetRef="a"/>'
    '<sequenceFlow id="f2" sourceRef="a" targetRef="sub"/>'
    '<sequenceFlow id="f3" sourceRef="sub" targetRef="e"/></process>'
)


def test_an_expanded_subprocess_is_taken_apart_with_a_warning() -> None:
    with pytest.warns(UserWarning, match="subprocess 'handle' was taken apart"):
        model = parse(wrap(SUBPROCESS))
    assert model.problems() == ()
    assert model.activities == ("a", "b", "c")
    assert "sub" not in model
    assert ia.convert.to_tree(model) == seq("a", "b", "c")


def test_a_subprocess_with_several_entries_is_refused() -> None:
    text = SUBPROCESS.replace('<startEvent id="ss"/>', '<startEvent id="ss"/><startEvent id="s2"/>')
    with pytest.raises(ia.ParseError, match="2 start and 1 end events"):
        parse(wrap(text))


def test_degradations_warn() -> None:
    terminate = wrap(
        '<process id="P"><startEvent id="s"/><endEvent id="e" name="stop"><terminateEventDefinition/>'
        '</endEvent><sequenceFlow sourceRef="s" targetRef="e"/></process>'
    )
    with pytest.warns(UserWarning, match="terminate end event 'stop'"):
        assert parse(terminate).node("e").subtype == "terminate"
    looping = wrap(
        '<process id="P"><startEvent id="s"/><task id="t" name="t"><multiInstanceLoopCharacteristics/>'
        '</task><endEvent id="e"/><sequenceFlow sourceRef="s" targetRef="t"/>'
        '<sequenceFlow sourceRef="t" targetRef="e"/></process>'
    )
    with pytest.warns(UserWarning, match="multi-instance marker of 't' is ignored"):
        parse(looping)


def test_several_processes() -> None:
    text = wrap(
        '<process id="A" name="first"><startEvent id="s"/><endEvent id="e"/>'
        '<sequenceFlow sourceRef="s" targetRef="e"/></process>'
        '<process id="B" name="second"><startEvent id="s2"/><task id="t" name="t"/><endEvent id="e2"/>'
        '<sequenceFlow sourceRef="s2" targetRef="t"/><sequenceFlow sourceRef="t" targetRef="e2"/></process>'
        '<process id="C"/>'
    )
    with pytest.warns(UserWarning, match="holds 2 processes; only 'first' was read"):
        first = parse(text)
    assert first.name == "first"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert parse(text, process="B").activities == ("t",)
        assert parse(text, process="second").activities == ("t",)
    with pytest.raises(ia.ParseError, match="no process 'D'"):
        parse(text, process="D")


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            '<task id="t"/><boundaryEvent id="b" name="late" attachedToRef="t"/>',
            "boundary event 'late'",
        ),
        ('<complexGateway id="c" name="odd"/>', "complex gateway 'odd'"),
        (
            '<subProcess id="x" name="on error" triggeredByEvent="true"><startEvent id="q"/></subProcess>',
            "event subprocess",
        ),
        (
            '<task id="t"/><sequenceFlow id="f" sourceRef="t" targetRef="nowhere"/>',
            "unknown node 'nowhere'",
        ),
        (
            '<task id="t"/><choreographyTask id="ch"/><sequenceFlow id="f" sourceRef="t" targetRef="ch"/>',
            "a <choreographyTask> element",
        ),
        ('<task id="t"/><sequenceFlow id="f" sourceRef="t"/>', "lacks sourceRef or targetRef"),
        ('<task id="t"/><task id="t"/>', "used twice"),
        ("<task/>", "has no id"),
        (
            '<startEvent id="s"/><task id="t"/><sequenceFlow id="f" sourceRef="t" targetRef="s"/>',
            "not describe a valid",
        ),
    ],
)
def test_what_has_no_counterpart_is_an_error(body: str, message: str) -> None:
    with pytest.raises(ia.ParseError, match=message):
        parse(wrap(f'<process id="P">{body}</process>'))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "not well-formed"),
        ("<definitions", "not well-formed"),
        ("not xml at all", "not well-formed"),
        ("<pnml/>", "expected <definitions>, found <pnml>"),
        (f'<definitions xmlns="{MODEL}"/>', "no <process>"),
    ],
)
def test_other_files_are_named_as_such(text: str, message: str) -> None:
    with pytest.raises(ia.ParseError, match=message):
        parse(text)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises((FileNotFoundError, ia.ParseError)):
        read_bpmn(tmp_path / "nothing.bpmn")


# ---------------------------------------------------------------- hostile input


@pytest.mark.parametrize(
    "text",
    [
        # entity expansion ("billion laughs")
        '<?xml version="1.0"?><!DOCTYPE d [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;">'
        '<!ENTITY c "&b;&b;&b;&b;&b;&b;&b;&b;">]>'
        f'<definitions xmlns="{MODEL}"><process id="P"><task id="t" name="&c;"/></process></definitions>',
        # an external entity that names a local file
        '<?xml version="1.0"?><!DOCTYPE d [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
        f'<definitions xmlns="{MODEL}"><process id="P"><task id="t" name="&x;"/></process></definitions>',
        # an external document type
        '<?xml version="1.0"?><!DOCTYPE definitions SYSTEM "http://example.invalid/bpmn.dtd">'
        f'<definitions xmlns="{MODEL}"><process id="P"/></definitions>',
        # a parameter entity
        '<?xml version="1.0"?><!DOCTYPE d [<!ENTITY % p SYSTEM "http://example.invalid/p.dtd"> %p;]>'
        f'<definitions xmlns="{MODEL}"><process id="P"/></definitions>',
    ],
    ids=["expansion", "external entity", "external dtd", "parameter entity"],
)
def test_document_type_declarations_are_refused(text: str) -> None:
    with pytest.raises(ia.ParseError, match="declares a document type"):
        parse(text)


def test_an_undefined_entity_is_an_error_not_a_lookup() -> None:
    text = f'<definitions xmlns="{MODEL}"><process id="P"><task id="t" name="&nope;"/></process></definitions>'
    with pytest.raises(ia.ParseError, match="not well-formed"):
        parse(text)


# ---------------------------------------------------------------- damaged files


def test_deep_nesting_is_a_parse_error_not_a_recursion_error() -> None:
    for tag in ("subProcess", "extensionElements", "x"):
        deep = f"<{tag} id='n'>" * 50_000 + f"</{tag}>" * 50_000
        with pytest.raises(ia.ParseError, match="nested more than 200 levels"):
            parse(wrap(f'<process id="P">{deep}</process>'))
    nested = "".join(f'<subProcess id="s{i}">' for i in range(150)) + "</subProcess>" * 150
    with pytest.raises(ia.ParseError, match="0 start and 0 end events"):
        parse(wrap(f'<process id="P">{nested}</process>'))


@pytest.mark.parametrize(
    "value",
    ["9" * 6000, "1e999999", "-" + "0" * 5000, "\ud7a3" * 20_000, "NaN", "0x" + "f" * 5000],
    ids=["digits", "exponent", "zeros", "long text", "nan", "hex"],
)
def test_odd_values_are_text(value: str) -> None:
    text = wrap(
        f'<process id="P" name="{value}"><startEvent id="s"/><task id="t" name="{value}"/>'
        f'<endEvent id="e"/><sequenceFlow id="f1" sourceRef="s" targetRef="t" name="{value}"/>'
        '<sequenceFlow id="f2" sourceRef="t" targetRef="e"/></process>'
    )
    model = parse(text)
    assert model.node("t").name == value
    assert model.name == value


@pytest.mark.parametrize(
    "data",
    [
        b"\x00\x01\x02\xff\xfe",
        b"\xff\xfe<\x00d\x00",
        b'<?xml version="1.0" encoding="no-such-encoding"?><definitions/>',
        b"<definitions><process id='P'><task id='t' name='\xff\xff'/></process></definitions>",
        b"<definitions>" + b"<a>" * 10 + b"</definitions>",
        b"\x1f\x8b\x08\x00broken gzip",
    ],
    ids=["binary", "utf16 stub", "unknown encoding", "bad utf8", "unbalanced", "bad gzip"],
)
def test_bytes_that_are_no_bpmn_end_in_a_parse_error(data: bytes) -> None:
    with pytest.raises(ia.ParseError):
        read_bpmn(io.BytesIO(data))


def test_write_bpmn_names_what_to_do_with_another_model(tmp_path: Path) -> None:
    with pytest.raises(ia.PieceError, match=r"to_bpmn\(model\)"):
        write_bpmn(ia.seq("a", "b"), tmp_path / "x.bpmn")  # type: ignore[arg-type]
    assert not (tmp_path / "x.bpmn").exists()


def test_the_target_namespace_claims_no_domain_and_is_not_read(tmp_path: Path) -> None:
    model = to_bpmn(NESTED)
    write_bpmn(model, tmp_path / "m.bpmn")
    text = (tmp_path / "m.bpmn").read_text(encoding="utf-8")
    root = ET.fromstring(text)
    assert root.get("targetNamespace") == "urn:intarsia:bpmn"
    addresses = set(re.findall(r"https?://[^\"\s]+", text))
    assert addresses == {MODEL, DI, DC, OMGDI}  # the standard name spaces and nothing else
    # files of earlier builds and of other tools, whatever they declare, read the same
    for foreign in (
        "http://intarsia.dev/bpmn",
        "http://bpmn.io/schema/bpmn",
        "http://www.signavio.com/bpmn20",
        "",
    ):
        other = text.replace('targetNamespace="urn:intarsia:bpmn"', f'targetNamespace="{foreign}"')
        assert other != text
        back = read_bpmn(io.BytesIO(other.encode("utf-8")))
        assert back == model
        assert back.nodes == model.nodes
    without = text.replace(' targetNamespace="urn:intarsia:bpmn"', "")
    assert read_bpmn(io.BytesIO(without.encode("utf-8"))) == model
