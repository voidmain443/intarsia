"""Process models in files: PNML (Petri nets) and PTML (process trees)."""

from __future__ import annotations

import re
import warnings
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator
from typing import IO, Any

from intarsia.core import ModelError, ParseError, PieceError
from intarsia.io._files import PathLike, describe, open_input, open_output, reader, xml_text
from intarsia.io._writer import writer
from intarsia.models import Operator, PetriNet, ProcessTree, loop, seq, tau, xor

__all__ = ["read_pnml", "read_ptml", "write_pnml", "write_ptml"]

_NET_TYPE = "http://www.pnml.org/version-2009/grammar/pnmlcoremodel"
_PNML = "http://www.pnml.org/version-2009/grammar/pnml"
_INVISIBLE = "$invisible$"
_ID = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")


def _local(element: ET.Element) -> str:
    return element.tag.rpartition("}")[2]


def _children(element: ET.Element, name: str) -> Iterator[ET.Element]:
    return (c for c in element if _local(c) == name)


def _descendants(element: ET.Element, name: str) -> Iterator[ET.Element]:
    return (c for c in element.iter() if _local(c) == name)


def _parse(source: Any, root_name: str, what: str) -> ET.Element:
    with open_input(source) as handle:
        try:
            root = ET.parse(handle).getroot()
        except (ET.ParseError, LookupError) as exc:  # LookupError: unknown encoding
            raise ParseError(f"{describe(source)} is not well-formed XML: {exc}") from None
    if _local(root) != root_name:
        raise ParseError(
            f"{describe(source)} is not a {what} file: expected <{root_name}>, found "
            f"<{_local(root)}>"
        )
    return root


def _text(element: ET.Element, label: str) -> str | None:
    """The ``<label><text>...</text></label>`` annotation of a PNML element."""
    for holder in _children(element, label):
        for text in _children(holder, "text"):
            return (text.text or "").strip()
    return None


def _attribute(element: ET.Element, name: str) -> str:
    value = element.get(name)
    if not value:
        raise ParseError(f"a <{_local(element)}> element has no {name!r} attribute")
    return value


def _number(text: str | None, default: int, what: str) -> int:
    if not text:
        return default
    found = re.fullmatch(r"(?:Default,)?\s*([0-9]{1,18})", text)  # PIPE writes "Default,1"
    if not found:
        shown = text if len(text) <= 40 else text[:37] + "..."
        raise ParseError(f"{what}: {shown!r} is not a number of tokens")
    return int(found.group(1))


# ---------------------------------------------------------------------- PNML


def _ids(names: Iterable[str]) -> dict[str, str]:
    """An XML id for every node: its name if that is a valid id, else a generated one."""
    names = list(names)
    used = {n for n in names if _ID.fullmatch(n)}
    out: dict[str, str] = {}
    number = 0
    for name in names:
        if name in used:
            out[name] = name
            continue
        while f"n{number}" in used:
            number += 1
        out[name] = f"n{number}"
        number += 1
    return out


@writer
def write_pnml(net: PetriNet, path: PathLike, /) -> None:
    """Write a Petri net, with its initial and final marking, as PNML.

    Silent transitions carry the ``$invisible$`` mark and the final marking the
    ``finalmarkings`` element that ProM and other process mining tools use.

    Parameters
    ----------
    net
        The net to write.
    path
        Target file.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import intarsia as ia
    >>> from intarsia.io import read_pnml, write_pnml
    >>> net = ia.PetriNet(
    ...     ["start", "end"],
    ...     ["pay", ("skip", None)],
    ...     [("start", "pay"), ("pay", "end"), ("start", "skip"), ("skip", "end")],
    ...     initial_marking=["start"],
    ...     final_marking=["end"],
    ... )
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "net.pnml"
    ...     write_pnml(net, path)
    ...     read_pnml(path) == net
    True
    """
    if not isinstance(net, PetriNet):
        raise PieceError(f"write_pnml expects a PetriNet, got {type(net).__name__}")
    ids = _ids([*(p.name for p in net.places), *(t.name for t in net.transitions)])
    used = set(ids.values())
    net_id, page_id = "net", "page"
    while net_id in used:
        net_id += "_"
    while page_id in used:
        page_id += "_"

    def label(tag: str, text: str) -> str:
        return f"<{tag}><text>{xml_text(text)}</text></{tag}>"

    def original(**values: str) -> str:
        inner = " ".join(f'{k}="{xml_text(v)}"' for k, v in values.items())
        return f'<toolspecific tool="intarsia" version="1"><node {inner}/></toolspecific>'

    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<pnml xmlns="{_PNML}">',
        f'<net id="{net_id}" type="{_NET_TYPE}">{label("name", net.name)}',
        f'<page id="{page_id}">',
    ]
    for place in net.places:
        tokens = net.initial_marking[place]
        marking = label("initialMarking", str(tokens)) if tokens else ""
        extra = original(name=place.name) if ids[place.name] != place.name else ""
        out.append(
            f'<place id="{ids[place.name]}">{label("name", place.name)}{marking}{extra}</place>'
        )
    for transition in net.transitions:
        name, text = transition.name, transition.label
        if text is None:
            shown = name
            extra = f'<toolspecific tool="ProM" version="6.4" activity="{_INVISIBLE}"/>'
        else:
            shown, extra = text, ""
        if ids[name] != name or (text is not None and (text != text.strip() or not text)):
            extra += original(name=name, **({} if text is None else {"label": text}))
        out.append(f'<transition id="{ids[name]}">{label("name", shown)}{extra}</transition>')
    arc_ids = _arc_ids(used | {net_id, page_id})
    for (source, target), weight in net.arcs.items():
        out.append(
            f'<arc id="{next(arc_ids)}" source="{ids[source.name]}" target="{ids[target.name]}">'
            f"{label('inscription', str(weight))}</arc>"
        )
    out.append("</page>")
    if net.final_marking:
        out.append("<finalmarkings><marking>")
        for place in net.places:  # tools expect every place to be listed
            out.append(
                f'<place idref="{ids[place.name]}"><text>{net.final_marking[place]}</text></place>'
            )
        out.append("</marking></finalmarkings>")
    out.append("</net>")
    out.append("</pnml>\n")
    content = "\n".join(out).encode("utf-8")
    with open_output(path) as handle:
        handle.write(content)


def _arc_ids(used: set[str]) -> Iterator[str]:
    number = 0
    while True:
        if f"arc{number}" not in used:
            yield f"arc{number}"
        number += 1


@reader
def read_pnml(path: PathLike | IO[bytes], /) -> PetriNet:
    """Read a Petri net from a PNML file.

    Nets drawn on several pages are joined. Places and transitions are named by their PNML
    id; places by their name if all place names in the file are distinct. A transition is
    silent if it has no name or is marked ``$invisible$``.

    Parameters
    ----------
    path
        The file, or a file object opened in binary mode.

    Returns
    -------
    PetriNet
        With the initial and final marking of the file. A marking the file does not state
        is empty.

    Raises
    ------
    ParseError
        If the file is not PNML, refers to unknown nodes, or uses inhibitor or reset arcs.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import intarsia as ia
    >>> net = ia.PetriNet(["p", "q"], ["pay"], [("p", "pay"), ("pay", "q")], initial_marking=["p"])
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "net.pnml"
    ...     ia.io.write_pnml(net, path)
    ...     ia.io.read_pnml(path).initial_marking
    Marking({p: 1})
    """
    root = _parse(path, "pnml", "PNML")
    net_element = next(_children(root, "net"), None)
    if net_element is None:
        raise ParseError(f"{describe(path)} contains no <net>")
    finals = list(_descendants(root, "finalmarkings"))
    in_final = {id(p) for f in finals for p in _descendants(f, "place")}
    places = [p for p in _descendants(net_element, "place") if id(p) not in in_final]
    transitions = list(_descendants(net_element, "transition"))
    if not places and not transitions:
        raise ParseError(f"{describe(path)} contains a net without places and transitions")

    name_of: dict[str, str] = {}
    label_of: dict[str, str | None] = {}
    originals = {id(e): _original(e) for e in (*places, *transitions)}
    texts = [_text(p, "name") or "" for p in places]
    transition_names = {originals[id(t)].get("name") or t.get("id") for t in transitions}
    readable = (
        len(set(texts)) == len(texts) and "" not in texts and transition_names.isdisjoint(texts)
    )
    for element, text in zip(places, texts, strict=True):
        key = _attribute(element, "id")
        name_of[key] = originals[id(element)].get("name") or (text if readable else key)
    for element in transitions:
        key = _attribute(element, "id")
        original = originals[id(element)]
        name_of[key] = original.get("name") or key
        silent = any(t.get("activity") == _INVISIBLE for t in _children(element, "toolspecific"))
        label_of[key] = None if silent else original.get("label", _text(element, "name") or None)
    for kind in ("referencePlace", "referenceTransition"):  # stand-ins on other pages
        refs = {_attribute(e, "id"): _attribute(e, "ref") for e in _descendants(net_element, kind)}
        for key in refs:
            target, hops = refs[key], 0
            while target in refs and hops <= len(refs):
                target, hops = refs[target], hops + 1
            if target not in name_of:
                raise ParseError(f"{describe(path)}: {kind} {key!r} refers to unknown {target!r}")
            name_of[key] = name_of[target]

    def resolve(key: str, what: str) -> str:
        if key not in name_of:
            raise ParseError(f"{describe(path)}: {what} refers to the unknown node {key!r}")
        return name_of[key]

    try:
        net = PetriNet(name=_text(net_element, "name") or "")
        for element in places:
            net.add_place(name_of[_attribute(element, "id")])
        for element in transitions:
            key = _attribute(element, "id")
            net.add_transition(name_of[key], label=label_of[key])
        weights: dict[tuple[str, str], int] = {}
        for arc in _descendants(net_element, "arc"):
            kind = (_text(arc, "arctype") or "normal").lower()
            if kind != "normal":
                raise ParseError(f"{describe(path)}: arcs of type {kind!r} are not supported")
            source = resolve(_attribute(arc, "source"), "an arc")
            target = resolve(_attribute(arc, "target"), "an arc")
            weight = _number(
                _text(arc, "inscription"),
                1,
                f"the inscription of the arc from {source!r} to {target!r}",
            )
            weights[source, target] = weights.get((source, target), 0) + weight
        for (source, target), weight in weights.items():
            net.add_arc(source, target, weight)
        net.initial_marking = {
            name_of[_attribute(p, "id")]: _number(
                _text(p, "initialMarking"), 0, f"the initial marking of {_attribute(p, 'id')!r}"
            )
            for p in places
        }
        markings = []
        for marking in (m for f in finals for m in _children(f, "marking")):
            tokens = {}
            for place in _children(marking, "place"):
                tokens_text = next((t.text for t in _children(place, "text")), "1")
                marked = resolve(_attribute(place, "idref"), "the final marking")
                tokens[marked] = _number(
                    (tokens_text or "").strip(), 0, f"the final marking of {marked!r}"
                )
            markings.append(tokens)
        if markings:
            net.final_marking = markings[0]
            if len(markings) > 1:
                warnings.warn(
                    f"{describe(path)} has {len(markings)} final markings; only the first is used",
                    stacklevel=3,
                )
    except ModelError as exc:
        raise ParseError(f"{describe(path)} does not describe a valid Petri net: {exc}") from None
    return net


def _original(element: ET.Element) -> dict[str, str]:
    """Name and label stored by :func:`write_pnml` where PNML cannot hold them."""
    for tool in _children(element, "toolspecific"):
        if tool.get("tool") == "intarsia":
            for node in _children(tool, "node"):
                return dict(node.attrib)
    return {}


# ---------------------------------------------------------------------- PTML

_REDO = "redo alternatives"
_TAGS = {Operator.SEQUENCE: "sequence", Operator.XOR: "xor", Operator.PARALLEL: "and"}


@writer
def write_ptml(tree: ProcessTree, path: PathLike, /) -> None:
    """Write a process tree as PTML, the format of ProM.

    PTML loops have exactly three children (body, redo, exit): the exit is written as a
    silent step, and several redo parts as a choice between them.

    Parameters
    ----------
    tree
        The tree to write.
    path
        Target file.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import intarsia as ia
    >>> from intarsia.io import read_ptml, write_ptml
    >>> tree = ia.seq("a", ia.loop("b", "c"), ia.xor("d", ia.tau()))
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "tree.ptml"
    ...     write_ptml(tree, path)
    ...     print(read_ptml(path))
    ->('a', *('b', 'c'), X('d', tau))
    """
    if not isinstance(tree, ProcessTree):
        raise PieceError(f"write_ptml expects a ProcessTree, got {type(tree).__name__}")
    nodes: list[str] = []
    edges: list[str] = []

    def add(tag: str, name: str, parent: str | None) -> str:
        key = f"n{len(nodes)}"
        nodes.append(f'<{tag} id="{key}" name="{xml_text(name)}"/>')
        if parent is not None:
            edges.append(f'<parentsNode id="e{len(edges)}" sourceId="{parent}" targetId="{key}"/>')
        return key

    stack: list[tuple[ProcessTree | None, str | None]] = [(tree, None)]
    pending: list[tuple[Any, str | None]] = stack
    while pending:
        node, parent = pending.pop()
        if isinstance(node, tuple):  # the alternatives of a loop's redo part
            key = add("xor", _REDO, parent)
            pending.extend((child, key) for child in reversed(node))
        elif node.operator is None:
            if node.label is None:
                add("automaticTask", "tau", parent)
            else:
                add("manualTask", node.label, parent)
        elif node.operator is Operator.LOOP:
            key = add("xorLoop", "", parent)
            body, *redo = node.children
            again = redo[0] if len(redo) == 1 else tuple(redo)
            pending.extend((child, key) for child in (tau(), again, body))
        else:
            key = add(_TAGS[node.operator], "", parent)
            pending.extend((child, key) for child in reversed(node.children))
    content = "\n".join(
        [
            '<?xml version="1.0" encoding="UTF-8"?>',
            "<ptml>",
            '<processTree id="tree" name="" root="n0">',
            *nodes,
            *edges,
            "</processTree>",
            "</ptml>\n",
        ]
    )
    with open_output(path) as handle:
        handle.write(content.encode("utf-8"))


@reader
def read_ptml(path: PathLike | IO[bytes], /) -> ProcessTree:
    """Read a process tree from a PTML file.

    A loop whose third (exit) child is not silent becomes a sequence of the loop and that
    child, which means the same.

    Parameters
    ----------
    path
        The file, or a file object opened in binary mode.

    Raises
    ------
    ParseError
        If the file is not PTML, is not a tree, or uses an operator without a counterpart
        in :class:`~intarsia.models.ProcessTree` (such as the inclusive choice ``or``).

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import intarsia as ia
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "tree.ptml"
    ...     ia.io.write_ptml(ia.par("a", "b"), path)
    ...     print(ia.io.read_ptml(path))
    +('a', 'b')
    """
    root = _parse(path, "ptml", "PTML")
    where = describe(path)
    holder = next(_children(root, "processTree"), None)
    if holder is None:
        raise ParseError(f"{where} contains no <processTree>")
    nodes: dict[str, ET.Element] = {}
    children: dict[str, list[str]] = {}
    for element in holder:
        if _local(element) == "parentsNode":
            children.setdefault(_attribute(element, "sourceId"), []).append(
                _attribute(element, "targetId")
            )
        elif element.get("id"):
            nodes[_attribute(element, "id")] = element
    start = holder.get("root", "")
    order, seen, stack = [], set(), [start]
    while stack:
        key = stack.pop()
        if key not in nodes:
            raise ParseError(f"{where}: the tree refers to the unknown node {key!r}")
        if key in seen:
            raise ParseError(f"{where} is not a tree: node {key!r} is reached twice")
        seen.add(key)
        order.append(key)
        stack.extend(children.get(key, ()))
    built: dict[str, ProcessTree] = {}
    for key in reversed(order):  # children before parents
        parts = [built[c] for c in children.get(key, ())]
        try:
            built[key] = _tree_node(nodes[key], parts)
        except (ModelError, ParseError) as exc:
            raise ParseError(f"{where}, node {key!r}: {exc}") from None
        # A choice written for the redo parts of one loop is taken apart again there.
        if _local(nodes[key]) == "xorLoop" and len(parts) >= 2:
            redo_key = children[key][1]
            element = nodes[redo_key]
            if _local(element) == "xor" and element.get("name") == _REDO:
                alternatives = [built[c] for c in children[redo_key]]
                built[key] = _loop(parts[0], alternatives, parts[2:])
    return built[start]


def _loop(body: ProcessTree, redo: list[ProcessTree], rest: list[ProcessTree]) -> ProcessTree:
    tree = loop(body, *redo)
    return seq(tree, *rest) if rest and not all(r.is_tau for r in rest) else tree


def _tree_node(element: ET.Element, parts: list[ProcessTree]) -> ProcessTree:
    kind = _local(element)
    if kind == "manualTask":
        return ProcessTree.leaf(element.get("name", ""))
    if kind == "automaticTask":
        return tau()
    if kind == "sequence":
        return seq(*parts)
    if kind in ("xor", "def"):
        return xor(*parts)
    if kind == "and":
        return ProcessTree(Operator.PARALLEL, None, tuple(parts))
    if kind in ("xorLoop", "defLoop"):
        if not 1 <= len(parts) <= 3:
            raise ParseError(f"a loop needs body, redo and exit, got {len(parts)} children")
        return _loop(parts[0], parts[1:2] or [tau()], parts[2:])
    raise ParseError(
        f"the operator <{kind}> has no counterpart in an intarsia process tree (sequence, xor, "
        "and, xorLoop)"
    )
