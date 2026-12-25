"""XES (IEEE 1849) event logs: streaming reader and writer.

The reader makes one pass over the file with ``expat`` and collects the raw attribute values
column by column; types are converted per column afterwards. No document tree is built.
"""

from __future__ import annotations

import json
import re
import warnings
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator
from typing import IO, Any
from xml.parsers import expat

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    AUTO,
    EventLog,
    ParseError,
    PieceError,
    Roles,
    SchemaError,
    is_missing,
    object_array,
    to_seconds,
)
from intarsia.core.log import MissingPolicy
from intarsia.core.roles import OptionalRoleArg, RoleArg
from intarsia.interop._columns import (
    Coded,
    build_log,
    normalize,
    to_timestamps,
)
from intarsia.io._csv import time_texts
from intarsia.io._files import PathLike, describe, open_input, open_output, reader, xml_text
from intarsia.io._writer import writer

__all__ = ["read_xes", "write_xes", "xes_header"]

_CASE = "case:concept:name"
_ACTIVITY = "concept:name"
_TIME = "time:timestamp"
_RESOURCE = "org:resource"
_META = "intarsia_columns"
_ATTRIBUTES = frozenset({"string", "date", "int", "float", "boolean", "id", "list", "container"})
_EXTENSIONS = {
    "concept": ("Concept", "http://www.xes-standard.org/concept.xesext"),
    "time": ("Time", "http://www.xes-standard.org/time.xesext"),
    "lifecycle": ("Lifecycle", "http://www.xes-standard.org/lifecycle.xesext"),
    "org": ("Organizational", "http://www.xes-standard.org/org.xesext"),
    "cost": ("Cost", "http://www.xes-standard.org/cost.xesext"),
    "semantic": ("Semantic", "http://www.xes-standard.org/semantic.xesext"),
    "identity": ("Identity", "http://www.xes-standard.org/identity.xesext"),
}


# ---------------------------------------------------------------------- values


def _boolean(text: str) -> bool:
    try:
        return {"true": True, "1": True, "false": False, "0": False}[text.strip().lower()]
    except KeyError:
        raise ValueError(text) from None


_CONVERT: dict[str, Callable[[str], Any]] = {
    "string": str,
    "id": str,
    "int": int,
    "float": float,
    "boolean": _boolean,
}


def _convert(kind: str, key: str, texts: list[Any]) -> NDArray[Any]:
    """The values of one attribute, all written with the same XES type."""
    if kind in ("list", "container"):
        return object_array(texts)
    if kind == "date":
        try:
            return to_timestamps(texts, outside="keep")
        except SchemaError as exc:
            raise ParseError(f"XES attribute {key!r}: {exc}") from None
    convert = _CONVERT[kind]
    if convert is str:
        return object_array(texts)
    try:
        return normalize([convert(t) for t in texts])
    except ValueError:
        for text in texts:
            try:
                convert(text)
            except ValueError:
                raise ParseError(
                    f"XES attribute {key!r}: {text!r} is not a valid {kind} value"
                ) from None
        raise  # pragma: no cover - one of them failed above


def _single(element: ET.Element) -> Any:
    """The value of one attribute element, nested attributes included."""
    kind = _local(element.tag)
    if kind in ("list", "container"):
        return _items(element)
    text = element.get("value", "")
    if kind not in _ATTRIBUTES:
        return text
    value = _convert(kind, element.get("key", ""), [text])[0]
    if isinstance(value, np.generic) and value.dtype.kind not in "Mm":
        value = value.item()
    children = {c.get("key", ""): _single(c) for c in element if _local(c.tag) in _ATTRIBUTES}
    return {element.get("key", "value"): value, **children} if children else value


def _items(element: ET.Element) -> tuple[Any, ...]:
    """The elements of a list, written directly or (IEEE 1849) inside ``<values>``."""
    holder = next((c for c in element if _local(c.tag) == "values"), element)
    return tuple(_single(c) for c in holder if _local(c.tag) in _ATTRIBUTES)


def _local(tag: str) -> str:
    return tag.rpartition("}")[2]


class _Columns:
    """Sparse columns under construction: for each key and type, rows and raw values."""

    def __init__(self) -> None:
        self.data: dict[tuple[str, str], tuple[list[int], list[Any]]] = {}

    def add(self, row: int, element: ET.Element, prefix: str = "") -> None:
        """Add one attribute the careful way: lists, nested attributes, missing parts."""
        kind = _local(element.tag)
        if kind not in _ATTRIBUTES:
            return
        key = element.get("key")
        if key is None:
            raise ParseError(f"a <{kind}> attribute has no key")
        key = prefix + key
        if kind in ("list", "container"):
            value: Any = _items(element)
        else:
            value = element.get("value")
            for child in element:  # nested attributes become columns "parent/child"
                self.add(row, child, key + "/")
        if value is not None:
            rows, values = self.data.setdefault((key, kind), ([], []))
            rows.append(row)
            values.append(value)

    def finish(self, n: int, keep: NDArray[np.bool_] | None) -> dict[str, NDArray[Any]]:
        """Dense, typed columns of length ``n`` (of the rows in ``keep``)."""
        by_key: dict[str, list[str]] = {}
        for key, tag in self.data:
            by_key.setdefault(key, []).append(tag)
        out: dict[str, NDArray[Any]] = {}
        for key, tags in by_key.items():
            if len(tags) == 1:
                rows, texts = self.data[key, tags[0]]
                values = _convert(_local(tags[0]), key, texts)
                if len(rows) == n and rows[0] == 0 and rows[-1] == n - 1 and len(set(rows)) == n:
                    column = values
                else:
                    codes = np.full(n, -1, dtype=np.int64)
                    codes[rows] = np.arange(len(rows))
                    column = normalize(Coded(values, codes))
            else:  # the same key with several types
                cells: list[Any] = [None] * n
                for tag in tags:
                    rows, texts = self.data[key, tag]
                    values = _convert(_local(tag), key, texts)
                    mixed = list(values) if values.dtype.kind in "Mm" else values.tolist()
                    for row, cell in zip(rows, mixed, strict=True):
                        cells[row] = cell
                column = normalize(cells)
            out[key] = column if keep is None else column[keep]
        return out


# ---------------------------------------------------------------------- reading


class _Log:
    """Everything found in a file."""

    def __init__(self) -> None:
        self.events = _Columns()
        self.traces = _Columns()
        self.n_events = 0
        self.first_event: list[int] = []
        self.lengths: list[int] = []
        self.header: dict[str, Any] = {
            "version": None,
            "attributes": {},
            "extensions": [],
            "globals": {"trace": {}, "event": {}},
            "classifiers": {},
        }


def _scan(source: Any) -> _Log:
    """Read the whole file in one pass.

    Nearly all elements of a log are plain attributes directly inside an event. Those go
    straight into their column. Anything else (nested attributes, lists, attributes of
    traces and of the log) is built as a small element tree first.
    """
    found = _Log()
    events, traces = found.events, found.traces
    slots = events.data
    n = 0  # complete events so far
    inside = 0  # events of the open trace
    in_event = in_trace = False
    plain: tuple[str, dict[str, str]] | None = None  # the open plain attribute
    tree: list[ET.Element] = []  # the open elements of a small tree
    root: ET.Element | None = None

    def start(tag: str, attrib: dict[str, str]) -> None:
        nonlocal plain, root, in_event, in_trace, inside
        if in_event and not tree:
            if plain is None:
                slot = slots.get((attrib.get("key", ""), tag))
                if slot is None or "value" not in attrib or "key" not in attrib:
                    if (
                        "value" not in attrib
                        or "key" not in attrib
                        or _local(tag) not in _ATTRIBUTES
                    ):
                        tree.append(ET.Element(tag, attrib))
                        return
                    slot = slots[attrib["key"], tag] = ([], [])
                slot[0].append(n)
                slot[1].append(attrib["value"])
                plain = (tag, attrib)
                return
            # The attribute has children, so it is not plain after all: take it back.
            rows, values = slots[plain[1]["key"], plain[0]]
            rows.pop()
            values.pop()
            tree.append(ET.Element(*plain))
            plain = None
        if tree:
            tree.append(ET.SubElement(tree[-1], tag, attrib))
        elif root is None:
            root = ET.Element(tag, attrib)
            if _local(tag) != "log":
                raise ParseError(
                    f"{describe(source)} is not an XES log: expected <log>, found <{_local(tag)}>"
                )
        else:
            role = _local(tag)
            if role == "event":
                in_event = True
            elif role == "trace" and not in_trace:
                in_trace, inside = True, 0
            else:
                tree.append(ET.Element(tag, attrib))

    def end(tag: str) -> None:
        nonlocal plain, n, inside, in_event, in_trace
        if plain is not None:
            plain = None
        elif tree:
            element = tree.pop()
            if tree:
                return
            if in_event:
                events.add(n, element)
            elif in_trace:
                traces.add(len(found.lengths), element)
            elif root is not None:
                root.append(element)
        elif in_event:
            in_event = False
            n += 1
            inside += 1
        elif in_trace:
            in_trace = False
            found.first_event.append(n - inside)
            found.lengths.append(inside)

    parser = expat.ParserCreate(None, "}")
    parser.StartElementHandler = start
    parser.EndElementHandler = end
    with open_input(source) as handle:
        try:
            while data := handle.read(1 << 18):
                parser.Parse(data, False)
            parser.Parse(b"", True)
        except (expat.ExpatError, LookupError) as exc:  # LookupError: unknown encoding
            raise ParseError(
                f"{describe(source)} is not well-formed XML: {exc}. The file may be damaged or "
                "cut off."
            ) from None
    assert root is not None  # a document without elements is not well-formed
    found.n_events = n
    _read_header(root, found.header)
    return found


def _read_header(root: ET.Element, header: dict[str, Any]) -> None:
    header["version"] = root.get("xes.version")
    for item in root:
        name = _local(item.tag)
        if name in _ATTRIBUTES:
            header["attributes"][item.get("key", "")] = _single(item)
        elif name == "extension":
            header["extensions"].append({k: item.get(k, "") for k in ("name", "prefix", "uri")})
        elif name == "global":
            header["globals"].setdefault(item.get("scope", "event"), {}).update(
                {c.get("key", ""): _single(c) for c in item if _local(c.tag) in _ATTRIBUTES}
            )
        elif name == "classifier" and item.get("scope", "event") == "event":
            header["classifiers"][item.get("name", "")] = item.get("keys", "")


def _classifier_keys(keys: str, known: dict[str, Any]) -> list[str]:
    """Split a classifier definition; keys with spaces are quoted, or matched greedily."""
    if "'" in keys or '"' in keys:
        return [a or b or c for a, b, c in re.findall(r"'([^']*)'|\"([^\"]*)\"|(\S+)", keys)]
    words, out = keys.split(), []
    while words:
        size = next((k for k in range(len(words), 1, -1) if " ".join(words[:k]) in known), 1)
        out.append(" ".join(words[:size]))
        del words[:size]
    return out


@reader
def xes_header(path: PathLike | IO[bytes], /) -> dict[str, Any]:
    """Read what an XES file says about itself, apart from its traces.

    Returns
    -------
    dict
        ``version``; ``attributes`` of the log; ``extensions``; ``globals`` (declared
        attributes with their defaults, by scope ``"trace"`` and ``"event"``); and
        ``classifiers`` as ``{name: keys}``, usable as ``read_xes(path, classifier=name)``.

    Examples
    --------
    >>> import io
    >>> from intarsia.io import xes_header
    >>> file = io.BytesIO(b'<log><string key="concept:name" value="demo"/></log>')
    >>> xes_header(file)["attributes"]
    {'concept:name': 'demo'}
    """
    header: dict[str, Any] = _scan(path).header
    header["attributes"].pop(_META, None)
    return header


@reader
def read_xes(
    path: PathLike | IO[bytes],
    /,
    *,
    activity: RoleArg = AUTO,
    timestamp: OptionalRoleArg = AUTO,
    start_timestamp: OptionalRoleArg = AUTO,
    resource: OptionalRoleArg = AUTO,
    classifier: str | None = None,
    missing: MissingPolicy = "error",
) -> EventLog:
    """Read an event log from an XES file (``.xes`` or ``.xes.gz``).

    Event attributes become event columns under their XES key, trace attributes become
    case attributes under ``case:<key>``, and the trace name ``case:concept:name`` is the
    case id. Attributes nested in another attribute become columns ``parent/child``, lists
    become tuples. Files written by :func:`write_xes` get their original column names and
    types back.

    Parameters
    ----------
    path
        The file, or a file object opened in binary mode.
    activity, timestamp, start_timestamp, resource
        Attribute keys of the roles; by default ``concept:name``, ``time:timestamp``,
        ``start_timestamp`` and ``org:resource``, each if present.
    classifier
        Name of a classifier defined in the file. The activity is then the combination of
        its attributes, joined by ``+``, in a column with the name of the classifier.
    missing
        ``"error"`` or ``"drop"``: what to do with events without activity or timestamp.

    Returns
    -------
    EventLog

    Raises
    ------
    ParseError
        If the file is not well-formed XES.

    Warns
    -----
    UserWarning
        If traces without events are left out (a log has none), or if several traces share
        a name, in which case the later ones are renamed ``name#2``, ``name#3``, ...

    Examples
    --------
    >>> import io
    >>> import intarsia as ia
    >>> xes = '''<log><trace><string key="concept:name" value="c1"/>
    ...   <event><string key="concept:name" value="register"/>
    ...     <date key="time:timestamp" value="2024-01-01T09:00:00.000+09:00"/></event>
    ... </trace></log>'''
    >>> log = ia.read_xes(io.BytesIO(xes.encode()))
    >>> log.case_ids, log.to_traces(), log.timestamps
    (array(['c1'], dtype='<U2'), [('register',)], \
array(['2024-01-01T00:00:00.000000000'], dtype='datetime64[ns]'))
    """
    found = _scan(path)
    lengths = np.array(found.lengths, dtype=np.int64)
    n_traces = lengths.shape[0]
    first = np.array(found.first_event, dtype=np.int64)
    total = int(lengths.sum())
    rows = np.repeat(first - (np.cumsum(lengths) - lengths), lengths) + np.arange(total)
    keep = None
    if total != found.n_events:  # events outside of any trace belong to no case
        keep = np.zeros(found.n_events, dtype=bool)
        keep[rows] = True
    events = found.events.finish(found.n_events, keep)
    traces = found.traces.finish(n_traces, None)
    meta = _metadata(found.header["attributes"].get(_META))
    names = _trace_names(traces.pop(_ACTIVITY, None), n_traces)
    if (lengths == 0).any():
        warnings.warn(
            f"{int((lengths == 0).sum())} of {n_traces} traces have no events and are left "
            "out: every case of a log has at least one event",
            stacklevel=3,
        )

    columns: dict[str, Any] = {}
    case_name, case_kind = meta["case"]
    ids = names
    if case_kind in ("i", "u"):
        try:
            kind_of_id = np.int64 if case_kind == "i" else np.uint64
            ids = np.array([int(v) for v in names.tolist()], dtype=kind_of_id)
        except (ValueError, OverflowError):
            ids = names
    index = np.repeat(np.arange(n_traces), lengths)
    columns[case_name] = ids[index]
    for key, (name, kind) in meta["events"].items():
        found_values = events.pop(key, None)
        columns[name] = _restore(found_values, kind, total)
    columns.update({k: v for k, v in events.items() if k not in columns})
    attributes = []
    for key, (name, kind) in meta["cases"].items():
        columns[name] = _restore(traces.pop(key, None), kind, n_traces)[index]
        attributes.append(name)
    for key, values in traces.items():
        name = f"case:{key}"
        if name not in columns:
            columns[name] = values[index]
            attributes.append(name)

    stored = meta["roles"]
    if classifier is not None:
        activity = _classify(columns, found.header["classifiers"], classifier, meta["events"])

    def role(given: Any, stored_as: str, *defaults: str) -> Any:
        if given is not AUTO:
            return given
        if stored is not None:
            return stored.get(stored_as)
        return next((key for key in defaults if key in columns), None)

    chosen = role(activity, "activity", _ACTIVITY)
    if chosen is None and total == 0:
        chosen = _ACTIVITY
        columns.setdefault(_ACTIVITY, np.empty(0, dtype="<U1"))
    if chosen is None:
        raise SchemaError(
            f"{describe(path)}: the events have no 'concept:name' attribute. Name the attribute "
            f"that holds the activity, e.g. read_xes(path, activity={next(iter(events), '...')!r})."
            f" Event attributes: {[c for c in columns if c != case_name]}"
        )
    start = role(start_timestamp, "start_timestamp", "start_timestamp")
    time = role(timestamp, "timestamp", _TIME)
    return build_log(
        columns,
        case=case_name,
        activity=chosen,
        timestamp=time,
        start_timestamp=start if time is not None else None,
        resource=role(resource, "resource", _RESOURCE),
        case_attributes=attributes,
        missing=missing,
        constructor="read_xes",
        objects=[
            n for n, kind in (*meta["events"].values(), *meta["cases"].values()) if kind == "O"
        ],
    )


def _metadata(raw: Any) -> dict[str, Any]:
    """Column names and types stored by :func:`write_xes`; neutral values if there are none."""
    neutral: dict[str, Any] = {"case": (_CASE, "U"), "events": {}, "cases": {}, "roles": None}
    try:
        data = json.loads(raw)
        meta = {
            "case": tuple(data["case"]),
            "events": {k: (n, t) for k, (n, t) in data["events"].items()},
            "cases": {k: (n, t) for k, (n, t) in data["cases"].items()},
            "roles": Roles(**data["roles"]).as_dict(),
        }
    except (TypeError, ValueError, KeyError, AttributeError):
        return neutral
    return meta


def _restore(values: NDArray[Any] | None, kind: str, n: int) -> NDArray[Any]:
    """Give a column the type it had when it was written."""
    empty = {"f": "float64", "M": "datetime64[ns]", "m": "timedelta64[ns]", "U": "<U1"}
    if values is None:
        if kind in "iub" or kind not in "fMmUO" or (kind == "U" and n):
            kind = "O" if n else kind
        if kind in "fMmO":
            missing: Any = {"f": np.nan, "O": None}.get(kind, "NaT")
            return np.full(n, missing, dtype=empty.get(kind, "object"))
        return np.empty(n, dtype={"i": "int64", "u": "uint64", "b": "bool"}.get(kind, "<U1"))
    values = normalize(values)
    have = values.dtype.kind
    if kind == "m" and have in "if":
        nanos = np.rint(np.nan_to_num(values.astype(np.float64)) * 1e9).astype(np.int64)
        out = nanos.astype("timedelta64[ns]")
        out[np.isnan(values.astype(np.float64))] = np.timedelta64("NaT", "ns")
        return out
    if kind == "u" and have == "i":
        return values.astype(np.uint64)
    return values


def _trace_names(names: NDArray[Any] | None, n: int) -> NDArray[Any]:
    """One distinct name per trace."""
    if names is None:
        return object_array([str(i) for i in range(n)])
    texts = [None if v is None else str(v) for v in names.tolist()]
    if len(set(texts)) == n and None not in texts:
        return object_array(texts)
    seen: dict[str, int] = {}
    taken = {t for t in texts if t is not None}
    out: list[str] = []
    repeated = 0
    for i, text in enumerate(texts):
        base = text if text is not None else f"trace {i}"
        count = seen[base] = seen.get(base, 0) + 1
        name = base
        if count > 1 or (text is None and name in taken):
            repeated += text is not None
            while name in taken:
                name = f"{base}#{count}"
                count += 1
            taken.add(name)
        out.append(name)
    if repeated:
        warnings.warn(
            f"{repeated} traces repeat the name of an earlier trace; they are kept apart as "
            "'name#2', 'name#3', ...",
            stacklevel=3,
        )
    return object_array(out)


def _classify(
    columns: dict[str, Any], classifiers: dict[str, str], name: str, renamed: dict[str, Any]
) -> str:
    if name not in classifiers:
        raise SchemaError(
            f"the file defines no classifier {name!r}; it has {sorted(classifiers) or 'none'}"
        )
    known = {**columns, **renamed}
    keys = [
        renamed[k][0] if k in renamed else k for k in _classifier_keys(classifiers[name], known)
    ]
    absent = [k for k in keys if k not in columns]
    if absent or not keys:
        raise SchemaError(
            f"classifier {name!r} uses the attributes {keys}, but the events have no {absent}"
        )
    if keys == [name]:
        return name
    parts = [
        ["" if is_missing(v) else str(v) for v in normalize(columns[k]).tolist()] for k in keys
    ]
    target = name
    while target in columns:
        target += " (classifier)"
    columns[target] = ["+".join(p) for p in zip(*parts, strict=True)]
    return target


# ---------------------------------------------------------------------- writing


def _tag(kind: str, key: str, text: str) -> str:
    return f'<{kind} key="{xml_text(key)}" value="{xml_text(text)}"/>'


def _float_text(value: float) -> str:
    return {float("inf"): "INF", float("-inf"): "-INF"}.get(value) or repr(value)


def _object_tag(key: str, value: Any) -> str:
    """One attribute whose XES type follows from the Python type of the value."""
    if is_missing(value):
        return ""
    if isinstance(value, bool):
        return _tag("boolean", key, "true" if value else "false")
    if isinstance(value, int) and -(2**63) <= value < 2**63:
        return _tag("int", key, str(value))
    if isinstance(value, float):
        return _tag("float", key, _float_text(value))
    if isinstance(value, tuple | list):
        inner = "".join(_object_tag("item", v) for v in value)
        return f'<list key="{xml_text(key)}"><values>{inner}</values></list>'
    if isinstance(value, dict):
        inner = "".join(_object_tag(str(k), v) for k, v in value.items())
        return f'<list key="{xml_text(key)}"><values>{inner}</values></list>'
    column = normalize([value])
    if column.dtype.kind == "M":
        return _tag("date", key, time_texts(column)[0] + "+00:00")
    return _tag("string", key, str(value))


def _tags(key: str, arr: NDArray[Any]) -> list[str]:
    """The attribute elements of a column, ``""`` where the value is missing."""
    kind = arr.dtype.kind
    head = f' key="{xml_text(key)}" value="'
    if kind == "M":
        return [f'<date{head}{t}+00:00"/>' if t else "" for t in time_texts(arr)]
    if kind == "m":
        arr, kind = to_seconds(arr), "f"
    values = arr.tolist()
    if kind in "iu":
        return [f'<int{head}{v}"/>' for v in values]
    if kind == "f":
        return ["" if v != v else f'<float{head}{_float_text(v)}"/>' for v in values]
    if kind == "b":
        table: dict[Any, str] = {
            True: f'<boolean{head}true"/>',
            False: f'<boolean{head}false"/>',
        }
    elif kind == "U":
        table = {v: f'<string{head}{xml_text(v)}"/>' for v in set(values)}
    else:
        return [_object_tag(key, v) for v in values]
    return list(map(table.__getitem__, values))


def _keys(names: list[str], reserved: dict[str, str], taken: set[str], cut: str) -> dict[str, str]:
    """XES keys for column names: standard keys for roles, else the name, made unique."""
    out = dict(reserved)
    used = {*reserved.values(), *taken}
    for name in names:
        if name in out:
            continue
        base = name.removeprefix(cut) or name or "column"
        key, count = base, 2
        while key in used:
            key, count = f"{base}_{count}", count + 1
        used.add(key)
        out[name] = key
    return out


def _chunks(offsets: NDArray[np.int64], size: int) -> Iterator[tuple[int, int]]:
    """Ranges of cases with about ``size`` events each."""
    at, last = 0, offsets.shape[0] - 1
    while at < last:
        to = int(np.searchsorted(offsets, offsets[at] + size, side="right")) - 1
        to = min(max(to, at + 1), last)
        yield at, to
        at = to


@writer
def write_xes(log: EventLog, path: PathLike, /) -> None:
    """Write an event log as standard XES (IEEE 1849), compressed if named ``.xes.gz``.

    The case id becomes the trace's ``concept:name``; activity, timestamp and resource
    become ``concept:name``, ``time:timestamp`` and ``org:resource``. Other columns are
    event attributes and case attributes are trace attributes, typed by their values.
    Missing values are left out. Timestamps are written in UTC (``+00:00``).

    The original column names and types are kept in one additional log attribute,
    ``intarsia_columns``, which other tools ignore, so ``read_xes`` restores an equal log.

    Parameters
    ----------
    log
        The log to write.
    path
        Target file.

    Raises
    ------
    SchemaError
        If a text contains control characters, which XML cannot represent.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("reg check pay*2, reg reject", start="2024-01-01")
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "log.xes.gz"
    ...     ia.write_xes(log, path)
    ...     ia.read_xes(path).equals(log)
    True
    """
    if not isinstance(log, EventLog):
        raise PieceError(f"write_xes expects an EventLog, got {type(log).__name__}")
    roles = log.roles
    reserved = {roles.activity: _ACTIVITY}
    if roles.timestamp is not None:
        reserved[roles.timestamp] = _TIME
    if roles.resource is not None:
        reserved[roles.resource] = _RESOURCE
    names = [n for n in log.columns if n != roles.case]
    # A column that merely looks like a standard one must not pose as it.
    event_keys = _keys(names, reserved, {_ACTIVITY, _TIME, _RESOURCE}, "")
    case_keys = _keys(list(log.case_columns), {}, {_ACTIVITY}, "case:")
    meta = {
        "version": 1,
        "case": [roles.case, log.case_ids.dtype.kind],
        "events": {event_keys[n]: [n, log[n].dtype.kind] for n in names},
        "cases": {case_keys[n]: [n, log.case_attr(n).dtype.kind] for n in log.case_columns},
        "roles": roles.as_dict(),
    }
    used = {k.partition(":")[0] for k in (*event_keys.values(), *case_keys.values()) if ":" in k}
    head = [
        '<?xml version="1.0" encoding="UTF-8"?>\n',
        '<log xes.version="1849-2016" xes.features="nested-attributes" '
        'xmlns="http://www.xes-standard.org/">\n',
    ]
    for prefix, (name, uri) in _EXTENSIONS.items():
        if prefix in used | {"concept"}:
            head.append(f'\t<extension name="{name}" prefix="{prefix}" uri="{uri}"/>\n')
    head.append(f'\t<global scope="trace">{_tag("string", _ACTIVITY, "UNKNOWN")}</global>\n')
    time = _tag("date", _TIME, "1970-01-01T00:00:00.000+00:00") if roles.timestamp else ""
    head.append(f'\t<global scope="event">{_tag("string", _ACTIVITY, "UNKNOWN")}{time}</global>\n')
    head.append(f'\t<classifier name="Activity" keys="{_ACTIVITY}"/>\n')
    if "lifecycle:transition" in event_keys.values():
        head.append(
            f'\t<classifier name="Activity and lifecycle" keys="{_ACTIVITY} '
            'lifecycle:transition"/>\n'
        )
    head.append(f"\t{_tag('string', _META, json.dumps(meta, ensure_ascii=False))}\n")

    # Fail on text that XML cannot hold before the target file is touched.
    for name in (*log.columns, *log.case_columns):
        arr = log[name] if name in log else log.case_attr(name)
        if name == roles.case:
            arr = log.case_ids
        elif name == roles.activity:
            arr = np.array(log.activities, dtype=object)
        if arr.dtype.kind in "UO":
            for value in {v for v in arr.tolist() if isinstance(v, str)}:
                xml_text(value)

    with open_output(path) as handle:
        handle.write("".join(head).encode("utf-8"))
        offsets = log.offsets
        for lo, hi in _chunks(offsets, 1 << 16):
            a, b = int(offsets[lo]), int(offsets[hi])
            parts = [_tags(event_keys[n], log[n][a:b]) for n in names]
            events = ["\t\t<event>" + "".join(p) + "</event>\n" for p in zip(*parts, strict=True)]
            ids = log.case_ids[lo:hi].astype(str)
            tops = [
                _tags(_ACTIVITY, ids),
                *(_tags(case_keys[n], log.case_attr(n)[lo:hi]) for n in log.case_columns),
            ]
            cuts = (offsets[lo : hi + 1] - a).tolist()
            out = [
                f"\t<trace>{''.join(top)}\n{''.join(events[cuts[i] : cuts[i + 1]])}\t</trace>\n"
                for i, top in enumerate(zip(*tops, strict=True))
            ]
            handle.write("".join(out).encode("utf-8"))
        handle.write(b"</log>\n")
