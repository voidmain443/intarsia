"""BPMN 2.0 XML: the exchange format of process modeling tools."""

from __future__ import annotations

import warnings
import xml.etree.ElementTree as ET
from typing import IO, Any, Literal
from xml.parsers import expat

from intarsia._version import __version__
from intarsia.core import ModelError, ParseError, PieceError
from intarsia.io._files import PathLike, describe, open_input, open_output, xml_text
from intarsia.io._models import _ids
from intarsia.models.bpmn import BPMN, BPMNFlow, BPMNNode, Kind

__all__ = ["read_bpmn", "write_bpmn"]

_MODEL = "http://www.omg.org/spec/BPMN/20100524/MODEL"
_BPMNDI = "http://www.omg.org/spec/BPMN/20100524/DI"
_DC = "http://www.omg.org/spec/DD/20100524/DC"
_DI = "http://www.omg.org/spec/DD/20100524/DI"
# A URN, not an http address: the project owns no domain, and a file must not name one.
_TARGET = "urn:intarsia:bpmn"

_TASKS = frozenset(
    {
        "task",
        "userTask",
        "serviceTask",
        "scriptTask",
        "manualTask",
        "sendTask",
        "receiveTask",
        "businessRuleTask",
        "callActivity",
    }
)
_SUBPROCESSES = frozenset({"subProcess", "transaction", "adHocSubProcess"})
_GATEWAYS: dict[str, Kind] = {
    "exclusiveGateway": "exclusive",
    "parallelGateway": "parallel",
    "inclusiveGateway": "inclusive",
    "eventBasedGateway": "event_based",
}
_GATEWAY_TAGS = {kind: tag for tag, kind in _GATEWAYS.items()}
_TRIGGERS = (
    "message",
    "timer",
    "error",
    "escalation",
    "cancel",
    "compensate",
    "conditional",
    "link",
    "signal",
    "terminate",
)
_MAX_DEPTH = 200  # nested subprocesses of real models stay far below this
_STANDARD = {"task": (100.0, 80.0), "event": (36.0, 36.0), "gateway": (50.0, 50.0)}


# ---------------------------------------------------------------------- writing


def _number(value: float) -> str:
    text = f"{value:.1f}"
    return text[:-2] if text.endswith(".0") else text


def write_bpmn(
    model: BPMN,
    path: PathLike,
    /,
    *,
    layout: bool = True,
    direction: Literal["LR", "TB", "RL", "BT"] = "LR",
) -> None:
    """Write a BPMN model as BPMN 2.0 XML, laid out, so that modeling tools can open it.

    The file holds the process (``<process>`` with its events, tasks, gateways and
    sequence flows; lanes if the model has any) and, unless ``layout=False``, the diagram
    interchange part (``<bpmndi:BPMNDiagram>``): a position and size for every shape and
    the waypoints of every flow, computed by intarsia's own layout with the customary sizes
    (tasks 100 × 80, events 36, gateways 50). The same model always gives the same bytes.

    Ids that are not valid XML names are replaced by generated ones (``n0``, ``n1``, ...).

    Parameters
    ----------
    model
        The model to write.
    path
        Target file; a name ending in ``.gz`` is compressed.
    layout
        Include the diagram interchange part. Without it most tools show nothing, or lay
        the diagram out themselves.
    direction
        Flow direction of the layout: ``"LR"`` (customary), ``"TB"``, ``"RL"``, ``"BT"``.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import intarsia as ia
    >>> from intarsia.io import read_bpmn, write_bpmn
    >>> model = ia.convert.to_bpmn(ia.seq("register", ia.xor("pay", "reject")))
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "claims.bpmn"
    ...     write_bpmn(model, path)
    ...     read_bpmn(path) == model
    True
    """
    if not isinstance(model, BPMN):
        raise PieceError(
            f"write_bpmn expects a BPMN model, got {type(model).__name__}. Convert a tree, a "
            "DFG or a Petri net first: intarsia.convert.to_bpmn(model)."
        )
    ids = _ids([*(node.id for node in model.nodes), *(flow.id for flow in model.flows)])
    used = set(ids.values())

    def fresh(name: str) -> str:
        while name in used:
            name += "_"
        used.add(name)
        return name

    definitions, process = fresh("definitions"), fresh("process")

    def attributes(**values: str) -> str:
        return "".join(f' {key}="{xml_text(value)}"' for key, value in values.items() if value)

    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<definitions xmlns="{_MODEL}" xmlns:bpmndi="{_BPMNDI}" xmlns:dc="{_DC}" '
        f'xmlns:di="{_DI}" id="{definitions}" targetNamespace="{_TARGET}" '
        f'exporter="intarsia" exporterVersion="{xml_text(__version__)}">',
        f'  <process id="{process}"{attributes(name=model.name)} isExecutable="false">',
    ]
    if model.lanes:
        out.append(f'    <laneSet id="{fresh("laneSet")}">')
        for number, lane in enumerate(model.lanes, start=1):
            out.append(f'      <lane id="{fresh(f"lane{number}")}"{attributes(name=lane)}>')
            out.extend(
                f"        <flowNodeRef>{ids[node.id]}</flowNodeRef>"
                for node in model.nodes
                if node.lane == lane
            )
            out.append("      </lane>")
        out.append("    </laneSet>")
    for node in model.nodes:
        trigger = ""
        if node.kind == "task":
            tag = node.subtype if node.subtype in _TASKS | _SUBPROCESSES else "task"
        elif node.is_gateway:
            tag = _GATEWAY_TAGS[node.kind]
        elif node.kind == "intermediate":
            way, _, trigger = node.subtype.partition(":")
            tag = "intermediateCatchEvent" if way == "catch" else "intermediateThrowEvent"
        else:
            tag, trigger = f"{node.kind}Event", node.subtype
        inner = [f"<incoming>{ids[flow.id]}</incoming>" for flow in model.incoming(node)]
        inner += [f"<outgoing>{ids[flow.id]}</outgoing>" for flow in model.outgoing(node)]
        if trigger in _TRIGGERS:
            inner.append(f'<{trigger}EventDefinition id="{fresh(ids[node.id] + "_trigger")}"/>')
        head = f'    <{tag} id="{ids[node.id]}"{attributes(name=node.name)}'
        if inner:
            out.append(head + ">")
            out.extend("      " + line for line in inner)
            out.append(f"    </{tag}>")
        else:
            out.append(head + "/>")
    for flow in model.flows:
        out.append(
            f'    <sequenceFlow id="{ids[flow.id]}" sourceRef="{ids[flow.source]}" '
            f'targetRef="{ids[flow.target]}"{attributes(name=flow.name)}/>'
        )
    out.append("  </process>")
    if layout and model.nodes:
        out.extend(_interchange(model, ids, process, fresh, direction))
    out.append("</definitions>\n")
    content = "\n".join(out).encode("utf-8")
    with open_output(path) as handle:
        handle.write(content)


def _interchange(
    model: BPMN, ids: dict[str, str], process: str, fresh: Any, direction: Any
) -> list[str]:
    """The ``BPMNDiagram`` element: shapes with bounds, edges with waypoints."""
    from intarsia.plot._bpmn import bpmn_layout  # the layout needs text sizes from intarsia.viz
    from intarsia.viz import measure_text

    shapes: dict[str, tuple[float, float]] = {}
    boxes: dict[str, tuple[float, float]] = {}
    labels: dict[str, tuple[float, float]] = {}
    for node in model.nodes:
        size = _STANDARD["task" if node.is_task else "gateway" if node.is_gateway else "event"]
        shapes[node.id] = boxes[node.id] = size
        if node.name and not node.is_task:  # the name sits under the shape
            extent = measure_text(node.name, size=11.0)
            width, height = min(extent.width, 120.0) + 4.0, extent.height + 2.0
            labels[node.id] = (width, height)
            boxes[node.id] = (max(size[0], width), size[1] + 2 * (height + 5.0))
    placed = bpmn_layout(
        model, shapes=shapes, boxes=boxes, direction=direction, node_sep=30.0, rank_sep=50.0
    )
    margin = 40.0
    out = [
        f'  <bpmndi:BPMNDiagram id="{fresh("diagram")}">',
        f'    <bpmndi:BPMNPlane id="{fresh("plane")}" bpmnElement="{process}">',
    ]
    for node in model.nodes:
        box = placed.nodes[node.id]
        marker = ' isMarkerVisible="true"' if node.kind == "exclusive" else ""
        out.append(
            f'      <bpmndi:BPMNShape id="{fresh(ids[node.id] + "_di")}" '
            f'bpmnElement="{ids[node.id]}"{marker}>'
        )
        out.append(
            f'        <dc:Bounds x="{_number(box.left + margin)}" y="{_number(box.top + margin)}" '
            f'width="{_number(box.width)}" height="{_number(box.height)}"/>'
        )
        if node.id in labels:
            width, height = labels[node.id]
            # beside the lower corner of a gateway, where a flow may leave; under an event
            left = box.x - width - 6.0 if node.is_gateway else box.x - width / 2
            out.append(
                "        <bpmndi:BPMNLabel>"
                f'<dc:Bounds x="{_number(left + margin)}" '
                f'y="{_number(box.bottom + 5.0 + margin)}" width="{_number(width)}" '
                f'height="{_number(height)}"/></bpmndi:BPMNLabel>'
            )
        out.append("      </bpmndi:BPMNShape>")
    for flow in model.flows:
        out.append(
            f'      <bpmndi:BPMNEdge id="{fresh(ids[flow.id] + "_di")}" '
            f'bpmnElement="{ids[flow.id]}">'
        )
        out.extend(
            f'        <di:waypoint x="{_number(x + margin)}" y="{_number(y + margin)}"/>'
            for x, y in placed.flows[flow.id]
        )
        out.append("      </bpmndi:BPMNEdge>")
    out += ["    </bpmndi:BPMNPlane>", "  </bpmndi:BPMNDiagram>"]
    return out


# ---------------------------------------------------------------------- reading


def _no_doctype(*_: Any) -> None:
    """Stop at a document type declaration.

    A BPMN file needs none. Refusing it means that no entity is ever defined, so nothing
    can be expanded (the "billion laughs") and nothing can be fetched from outside.
    """
    raise ParseError(
        "the file declares a document type (<!DOCTYPE ...>). BPMN files do not need one, "
        "and intarsia does not read it, because it can define entities that expand without "
        "bound or point outside the file. Remove the declaration to read the file."
    )


def _qualified(name: str) -> str:
    return "{" + name if "}" in name else name


def _local(element: ET.Element) -> str:
    tag = element.tag
    return tag.rpartition("}")[2] if isinstance(tag, str) else ""


def _parse(source: Any) -> ET.Element:
    with open_input(source) as handle:
        data = handle.read()
    # The standard library's expat, driven directly: the only way to refuse a document
    # type declaration before any of it is processed.
    builder = ET.TreeBuilder()
    parser = expat.ParserCreate(None, "}")
    parser.buffer_text = True
    parser.StartDoctypeDeclHandler = _no_doctype
    parser.EntityDeclHandler = _no_doctype
    depth = 0

    def start(tag: str, attributes: dict[str, str]) -> None:
        nonlocal depth
        depth += 1
        if depth > _MAX_DEPTH:
            raise ParseError(
                f"elements are nested more than {_MAX_DEPTH} levels deep, which no BPMN "
                "modeler writes; the file is damaged or was not made to be read"
            )
        builder.start(
            _qualified(tag), {_qualified(key): value for key, value in attributes.items()}
        )

    def end(tag: str) -> None:
        nonlocal depth
        depth -= 1
        builder.end(_qualified(tag))

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = builder.data
    try:
        parser.Parse(data, True)
        root: ET.Element = builder.close()
    except ParseError as exc:
        raise ParseError(f"{describe(source)}: {exc}") from None
    except (expat.ExpatError, AssertionError, LookupError, ValueError, RecursionError) as exc:
        raise ParseError(f"{describe(source)} is not well-formed XML: {exc}") from None
    if _local(root) != "definitions":
        raise ParseError(
            f"{describe(source)} is not a BPMN 2.0 file: expected <definitions>, found "
            f"<{_local(root)}>"
        )
    return root


class _Reader:
    """Collects the nodes and flows of one process, taking subprocesses apart."""

    def __init__(self, where: str) -> None:
        self.where = where
        self.nodes: dict[str, BPMNNode] = {}
        self.flows: list[tuple[str, str, str, str]] = []
        self.entry: dict[str, str] = {}  # a flattened subprocess: where a flow into it goes
        self.exit: dict[str, str] = {}
        self.seams: list[str] = []
        self.foreign: dict[str, str] = {}  # ids of elements intarsia does not understand
        self.notes: list[str] = []

    def fail(self, message: str) -> ParseError:
        return ParseError(f"{self.where}: {message}")

    def key(self, element: ET.Element) -> str:
        value = element.get("id")
        if not value:
            raise self.fail(f"a <{_local(element)}> element has no id")
        if value in self.nodes or value in self.entry:
            raise self.fail(f"the id {value!r} is used twice")
        return value

    def add(self, element: ET.Element, kind: Kind, subtype: str = "") -> None:
        key = self.key(element)
        self.nodes[key] = BPMNNode(key, kind, element.get("name") or "", subtype)

    def trigger(self, element: ET.Element) -> str:
        found = [
            _local(child).removesuffix("EventDefinition")
            for child in element
            if _local(child).endswith("EventDefinition")
        ]
        return found[0] if len(found) == 1 else "multiple" if found else ""

    def scope(self, holder: ET.Element) -> None:
        """Read the flow elements directly inside a process or subprocess."""
        for element in holder:
            tag = _local(element)
            name = element.get("name") or element.get("id") or ""
            if tag == "sequenceFlow":
                source, target = element.get("sourceRef"), element.get("targetRef")
                if not source or not target:
                    raise self.fail(f"sequence flow {name!r} lacks sourceRef or targetRef")
                self.flows.append(
                    (
                        element.get("id") or "",
                        source,
                        target,
                        element.get("name") or "",
                    )
                )
            elif tag in _TASKS:
                self.add(element, "task", "" if tag == "task" else tag)
                self.repeats(element, name)
            elif tag in _GATEWAYS:
                self.add(element, _GATEWAYS[tag])
            elif tag == "startEvent":
                self.add(element, "start", self.trigger(element))
            elif tag == "endEvent":
                trigger = self.trigger(element)
                self.add(element, "end", trigger)
                if trigger == "terminate":
                    self.notes.append(
                        f"the terminate end event {name!r} is read as a plain end event: it "
                        "ends its own path, not the whole case"
                    )
            elif tag in ("intermediateCatchEvent", "intermediateThrowEvent"):
                way = "catch" if tag == "intermediateCatchEvent" else "throw"
                trigger = self.trigger(element)
                self.add(element, "intermediate", f"{way}:{trigger}" if trigger else way)
            elif tag in _SUBPROCESSES:
                self.subprocess(element, tag, name)
            elif tag == "boundaryEvent":
                raise self.fail(
                    f"the boundary event {name!r} interrupts or accompanies the activity it is "
                    "attached to. intarsia has no counterpart for that, and leaving it out would "
                    "give a different process. Remodel it with a gateway after the activity."
                )
            elif tag == "complexGateway":
                raise self.fail(
                    f"the complex gateway {name!r} is not supported: its behaviour is defined "
                    "by an expression, not by the diagram"
                )
            elif element.get("id"):
                self.foreign[element.get("id") or ""] = tag

    def repeats(self, element: ET.Element, name: str) -> None:
        for child in element:
            if _local(child) in ("standardLoopCharacteristics", "multiInstanceLoopCharacteristics"):
                self.notes.append(
                    f"the loop or multi-instance marker of {name!r} is ignored: the activity "
                    "is read as happening once each time it is reached"
                )

    def subprocess(self, element: ET.Element, tag: str, name: str) -> None:
        inner = [c for c in element if _local(c) in _TASKS | _SUBPROCESSES | set(_GATEWAYS)]
        events = [c for c in element if _local(c).endswith("Event")]
        if element.get("triggeredByEvent", "false").lower() == "true":
            raise self.fail(
                f"the event subprocess {name!r} starts on its own when its event occurs; intarsia "
                "has no counterpart for that"
            )
        if not inner and not events:  # collapsed: one step
            self.add(element, "task", tag)
            self.repeats(element, name)
            return
        starts = [c for c in events if _local(c) == "startEvent"]
        ends = [c for c in events if _local(c) == "endEvent"]
        if len(starts) != 1 or len(ends) != 1:
            raise self.fail(
                f"the subprocess {name!r} has {len(starts)} start and {len(ends)} end events. "
                "intarsia takes a subprocess apart into the surrounding process, which is exact "
                "only with one start and one end event."
            )
        key = self.key(element)
        self.repeats(element, name)
        self.scope(element)
        for inside, table in ((starts[0], self.entry), (ends[0], self.exit)):
            seam = inside.get("id") or ""
            self.nodes[seam] = BPMNNode(seam, "intermediate", "", "throw")
            self.seams.append(seam)
            table[key] = seam
        self.notes.append(
            f"the subprocess {name!r} was taken apart: its steps are now part of the "
            "surrounding process"
        )

    def model(self, name: str, lanes: dict[str, str]) -> BPMN:
        taken = {flow[0] for flow in self.flows if flow[0]} | set(self.nodes)
        flows: list[BPMNFlow] = []
        number = 0
        for key, source, target, label in self.flows:
            for end in (source, target):
                if end not in self.nodes and end not in self.entry:
                    kind = self.foreign.get(end)
                    if kind is None:
                        raise self.fail(f"sequence flow {key!r} refers to the unknown node {end!r}")
                    raise self.fail(
                        f"sequence flow {key!r} is connected to {end!r}, a <{kind}> element, "
                        "which intarsia does not support"
                    )
            while not key:
                number += 1
                if f"flow{number}" not in taken:
                    key = f"flow{number}"
                    taken.add(key)
            flows.append(
                BPMNFlow(key, self.exit.get(source, source), self.entry.get(target, target), label)
            )
        nodes = dict(self.nodes)
        for seam in self.seams:  # a seam with one flow in and one flow out disappears
            ins = [flow for flow in flows if flow.target == seam]
            outs = [flow for flow in flows if flow.source == seam]
            if len(ins) == 1 and len(outs) == 1 and ins[0] is not outs[0]:
                joined = BPMNFlow(
                    ins[0].id, ins[0].source, outs[0].target, ins[0].name or outs[0].name
                )
                flows = [joined if f is ins[0] else f for f in flows if f is not outs[0]]
                del nodes[seam]
        placed = [
            BPMNNode(n.id, n.kind, n.name, n.subtype, lanes.get(n.id, "")) for n in nodes.values()
        ]
        try:
            return BPMN(placed, flows, name=name)
        except ModelError as exc:
            raise self.fail(f"the file does not describe a valid BPMN process: {exc}") from None


def read_bpmn(path: PathLike | IO[bytes], /, *, process: str | None = None) -> BPMN:
    """Read a BPMN 2.0 XML file as written by modeling tools.

    Namespaces and prefixes may take any form. The layout stored in the file is not read:
    intarsia lays a diagram out itself when it draws or writes it. Names are kept exactly as
    the file gives them, a line break that a modeler put into a label included; use
    :meth:`~intarsia.models.BPMN.map_labels` to make them match the activities of a log.

    ==========================================  ==========================================
    in the file                                 in the model
    ==========================================  ==========================================
    start, end event                            ``start``, ``end``; trigger in ``subtype``
    task, user / service / script / manual /    ``task``; the element name in ``subtype``
    send / receive / business rule task,
    call activity, collapsed subprocess
    exclusive, parallel, inclusive,             the gateway kinds
    event-based gateway
    intermediate catch / throw event            ``intermediate`` (a silent step)
    sequence flow                               flow; a condition is not evaluated
    lane                                        ``lane`` of its nodes
    expanded subprocess                         taken apart into the process (**warning**)
    terminate end event                         plain end event (**warning**)
    loop / multi-instance marker                ignored (**warning**)
    further processes, message flows            not read (**warning**)
    data objects, annotations, associations,    ignored: they do not route tokens
    documentation, extensions, the layout
    boundary event, event subprocess,           ``ParseError``
    complex gateway, any other element
    that a sequence flow is connected to
    ==========================================  ==========================================

    Parameters
    ----------
    path
        The file, or a file object opened in binary mode; may be gzip-compressed.
    process
        Id or name of the process to read from a file that holds several. By default the
        first process that has flow elements.

    Raises
    ------
    ParseError
        If the file is not BPMN 2.0 XML, declares a document type, refers to unknown
        nodes, or uses an element without a counterpart (see the table).

    Warns
    -----
    UserWarning
        For every degradation marked in the table.

    Examples
    --------
    A file as a modeler writes it, with a prefix and a typed task:

    >>> import pathlib, tempfile
    >>> import intarsia as ia
    >>> text = '''<?xml version="1.0" encoding="UTF-8"?>
    ... <bpmn:definitions xmlns:bpmn="http://www.omg.org/spec/BPMN/20100524/MODEL">
    ...   <bpmn:process id="claims" name="Claims">
    ...     <bpmn:startEvent id="received"/>
    ...     <bpmn:userTask id="check" name="check claim"/>
    ...     <bpmn:exclusiveGateway id="ok"/>
    ...     <bpmn:serviceTask id="pay" name="pay"/>
    ...     <bpmn:endEvent id="done"/>
    ...     <bpmn:sequenceFlow id="f1" sourceRef="received" targetRef="check"/>
    ...     <bpmn:sequenceFlow id="f2" sourceRef="check" targetRef="ok"/>
    ...     <bpmn:sequenceFlow id="f3" sourceRef="ok" targetRef="pay" name="accepted"/>
    ...     <bpmn:sequenceFlow id="f4" sourceRef="ok" targetRef="done" name="rejected"/>
    ...     <bpmn:sequenceFlow id="f5" sourceRef="pay" targetRef="done"/>
    ...   </bpmn:process>
    ... </bpmn:definitions>'''
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "claims.bpmn"
    ...     _ = path.write_text(text, encoding="utf-8")
    ...     model = ia.io.read_bpmn(path)
    >>> model
    BPMN('Claims': 2 tasks · 1 gateway · 5 flows)
    >>> model.node("check").subtype, model.flow("f3").name
    ('userTask', 'accepted')
    >>> sorted(ia.convert.reachability_graph(ia.convert.to_petri(model)).traces(max_length=3))
    [('check claim',), ('check claim', 'pay')]
    """
    root = _parse(path)
    where = describe(path)
    processes = [element for element in root if _local(element) == "process"]
    if not processes:
        raise ParseError(f"{where} contains no <process>")
    busy = [p for p in processes if any(_local(c) != "documentation" for c in p)] or processes
    if process is None:
        chosen = busy[0]
    else:
        named = [p for p in processes if process in (p.get("id"), p.get("name"))]
        if not named:
            known = ", ".join(repr(p.get("name") or p.get("id")) for p in processes)
            raise ParseError(f"{where} has no process {process!r}; it has {known}")
        chosen = named[0]
    reader = _Reader(where)
    reader.scope(chosen)
    lanes: dict[str, str] = {}
    for lane in chosen.iter():
        if _local(lane) == "lane":
            inner = any(_local(c) == "childLaneSet" for c in lane)
            for ref in lane:
                if _local(ref) == "flowNodeRef" and ref.text and not inner:
                    lanes[ref.text.strip()] = lane.get("name") or lane.get("id") or ""
    name = chosen.get("name") or ""
    for element in root.iter():
        if _local(element) == "participant" and element.get("processRef") == chosen.get("id"):
            name = name or element.get("name") or ""
    model = reader.model(name, lanes)
    notes = list(reader.notes)
    if len(busy) > 1 and process is None:
        others = ", ".join(repr(p.get("name") or p.get("id")) for p in busy if p is not chosen)
        shown = chosen.get("name") or chosen.get("id")
        notes.append(
            f"the file holds {len(busy)} processes; only {shown!r} "
            f"was read (others: {others}; choose with process=...). Message flows between "
            "processes are not read"
        )
    for note in notes:
        warnings.warn(f"{where}: {note}", stacklevel=2)
    return model
