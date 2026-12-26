"""Reading and writing OCEL 2.0 files."""

from __future__ import annotations

import gzip
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

import intarsia as ia

o = ia.ocel
NAMES = [
    "log.json",
    "log.jsonocel",
    "log.json.gz",
    "log.xml",
    "log.xmlocel",
    "log.xml.gz",
    "log.sqlite",
    "log.db",
]


@pytest.fixture
def rich() -> o.OCEL:
    """Every attribute type, gaps, awkward names, changes, qualifiers, orphans."""
    return o.OCEL.from_tables(
        events={
            "event_id": ["e1", "e 2", "é3"],
            "activity": ["주문 접수", 'a/b & <c> "q"', "주문 접수"],
            "timestamp": ["2024-01-01T09:00:00.123456789", "2024-01-02", "1969-12-31T23:59:59"],
            "ok": [True, None, False],
            "count": [1, None, 2**60],
            "ratio": [0.1, 1e300, None],
            "due": np.array(["2024-02-01T10:00", "NaT", "2024-02-02"], dtype="datetime64[ns]"),
            "note": ["  spaced ", "line\nbreak\ttab", ""],
            "select": ["reserved", None, None],
        },
        objects={
            "object_id": ["o1", "o2", "lonely"],
            "object_type": ["주문", "주문", "Lager & Co"],
            "price": [1.5, None, 3.0],
        },
        relations={
            "event_id": ["e1", "e1", "e 2"],
            "object_id": ["o1", "o1", "o2"],
            "qualifier": ["a", "b", ""],
        },
        object_relations={
            "source_id": ["o1", "o1"],
            "target_id": ["lonely", "o2"],
            "qualifier": ["in", ""],
        },
        object_changes=[
            {"object_id": "o1", "attribute": "price", "timestamp": "2024-01-05", "value": 2.5},
            {
                "object_id": "o2",
                "attribute": "price",
                "timestamp": "2024-01-06T00:00:00.5",
                "value": 9.0,
            },
        ],
    )


@pytest.mark.parametrize("name", NAMES)
def test_round_trip(rich: o.OCEL, tmp_path: Path, name: str) -> None:
    empty = o.OCEL.from_event_table({"activity": [], "timestamp": []}, objects=[])
    for ocel in (rich, o.datasets.order_management(n_orders=15), empty):
        path = tmp_path / name
        o.write(ocel, path)
        back = o.read(path)
        assert back == ocel
        assert back.fingerprint() == ocel.fingerprint()
        assert [p.name for p in tmp_path.iterdir()] == [name]  # no temporary files left


def test_dispatch_errors(rich: o.OCEL, tmp_path: Path) -> None:
    with pytest.raises(ia.SchemaError, match="cannot tell the OCEL format"):
        o.write(rich, tmp_path / "log.csv")
    with pytest.raises(ia.SchemaError, match="cannot tell"):
        o.read(tmp_path / "log.sqlite.gz")
    for name in ("no.json", "no.xml", "no.sqlite"):
        with pytest.raises(FileNotFoundError):
            o.read(tmp_path / name)
    with pytest.raises(ia.PieceError, match="expects an OCEL"):
        o.write("x", tmp_path / "log.json")


def _json(tmp_path: Path, **changes: object) -> Path:
    """A small file laid out as in the specification."""
    data = {
        "eventTypes": [{"name": "Pay", "attributes": [{"name": "n", "type": "integer"}]}],
        "objectTypes": [{"name": "Order", "attributes": [{"name": "price", "type": "float"}]}],
        "events": [
            {
                "id": "e1", "type": "Pay", "time": "2024-01-01T09:00:00+09:00",
                "attributes": [{"name": "n", "value": "7"}],
                "relationships": [{"objectId": "o1", "qualifier": "for"}],
            }
        ],
        "objects": [
            {
                "id": "o1", "type": "Order",
                "attributes": [
                    {"name": "price", "time": "1970-01-01T00:00:00Z", "value": 1},
                    {"name": "price", "time": "2024-01-02T00:00:00Z", "value": 2.5},
                ],
            }
        ],
    }  # fmt: skip
    path = tmp_path / "x.json"
    path.write_text(json.dumps({**data, **changes}), encoding="utf-8")
    return path


def test_json_as_specified(tmp_path: Path) -> None:
    ocel = o.read(_json(tmp_path))
    assert ocel.timestamps.tolist() == [1704067200 * 10**9]  # converted to UTC
    assert ocel.event_attr("n").tolist() == [7]  # text converted to the declared type
    assert ocel.objects["price"].tolist() == [1.0]
    assert ocel.object_attr("price").tolist() == [2.5]
    assert ocel.relations["qualifier"].tolist() == ["for"]


def test_json_errors(tmp_path: Path) -> None:
    event = {"id": "e1", "type": "Pay", "time": "2024-01-01", "attributes": [], "relationships": []}
    link = {"objectId": "ghost", "qualifier": ""}
    with pytest.raises(ia.ParseError, match="'Refund' is used but not declared"):
        o.read(_json(tmp_path, events=[{**event, "type": "Refund"}]))
    ghost = _json(tmp_path, events=[{**event, "relationships": [link]}])
    with pytest.raises(ia.ParseError, match="ghost.*dangling='drop'"):
        o.read(ghost)
    assert o.read(ghost, dangling="drop").n_relations == 0
    with pytest.raises(ia.ParseError, match="event id 'e1' occurs more than once"):
        o.read(_json(tmp_path, events=[event, event]))
    with pytest.raises(ia.ParseError, match="event times"):
        o.read(_json(tmp_path, events=[{**event, "time": "soon"}]))
    with pytest.raises(ia.ParseError, match="event number 1: no id"):
        o.read(_json(tmp_path, events=[{"type": "Pay", "time": "2024-01-01"}]))
    with pytest.raises(ia.ParseError, match="event number 1|does not follow"):
        o.read(_json(tmp_path, events=[3]))
    path = tmp_path / "bad.json"
    for text, message in (
        ("{", "not valid JSON"),
        ("[]", "not an OCEL JSON"),
        ("{}", "not an OCEL JSON"),
    ):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ia.ParseError, match=message):
            o.read(path)


def test_json_version_1(tmp_path: Path) -> None:
    data = {
        "ocel:global-log": {"ocel:version": "1.0"},
        "ocel:events": {
            "e1": {
                "ocel:activity": "pay", "ocel:timestamp": "2024-01-01T00:00:00",
                "ocel:omap": ["o1"], "ocel:vmap": {"n": 1},
            }
        },
        "ocel:objects": {"o1": {"ocel:type": "order", "ocel:ovmap": {"price": 2.0}}},
    }  # fmt: skip
    path = tmp_path / "old.jsonocel"
    path.write_text(json.dumps(data), encoding="utf-8")
    ocel = o.read(path)
    assert (ocel.n_events, ocel.object_types, ocel.n_relations) == (1, ("order",), 1)
    assert ocel.object_attr("price").tolist() == [2.0]


XML = """<?xml version="1.0"?>
<log>
 <object-types><object-type name="Order"><attributes><attribute name="paid" type="boolean"/></attributes></object-type></object-types>
 <event-types><event-type name="Pay"><attributes/></event-type></event-types>
 <objects>
  <object id="o1" type="Order">
   <attributes><attribute name="paid" time="1970-01-01T00:00:00Z">0</attribute><attribute name="paid" time="2024-01-02T00:00:00Z">1</attribute></attributes>
   <objects><relationship object-id="o2" qualifier="next"/></objects>
  </object>
  <object id="o2" type="Order"/>
 </objects>
 <events>
  <event id="e1" type="Pay" time="2024-01-01T00:00:00Z"><attributes/><objects><relationship object-id="o1" {key}="q"/></objects></event>
 </events>
</log>"""


@pytest.mark.parametrize("key", ["qualifier", "relationship"])  # PDF and website differ
def test_xml_as_specified(tmp_path: Path, key: str) -> None:
    path = tmp_path / "x.xml"
    path.write_text(XML.replace("{key}", key), encoding="utf-8")
    ocel = o.read(path)
    assert ocel.object_attr("paid").tolist() == [True, None]
    assert ocel.objects["paid"].tolist() == [False, None]
    assert ocel.object_relations["target_id"].tolist() == ["o2"]
    assert ocel.relations["qualifier"].tolist() == ["q"]


def test_xml_errors(tmp_path: Path) -> None:
    path = tmp_path / "x.xml"
    for text, message in (
        ("<log>", "not valid XML"),
        ("<html/>", "root element is <html>"),
        ("<log><trace/></log>", "read_xes"),
        (XML.replace("object-id", "id"), "no 'object-id'"),
    ):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ia.ParseError, match=message):
            o.read(path)
    bad = o.OCEL.from_event_table({"activity": ["a\x01"], "timestamp": ["2024"]}, objects=[])
    with pytest.raises(ia.SchemaError, match="XML cannot represent"):
        o.write(bad, tmp_path / "bad.xml")
    assert not (tmp_path / "bad.xml").exists()


def test_failed_write_keeps_the_old_file(tmp_path: Path) -> None:
    path = tmp_path / "x.sqlite"
    path.write_bytes(b"precious")
    table = {"activity": ["a"], "timestamp": ["2024"], "Price": [1], "price": [2]}
    with pytest.raises(ia.SchemaError, match="differs from .* only by case"):
        o.write(o.OCEL.from_event_table(table, objects=[]), path)
    assert path.read_bytes() == b"precious"
    assert len(list(tmp_path.iterdir())) == 1
    with pytest.raises(ia.ParseError, match="not a readable OCEL 2.0 database"):
        o.read(path)


@pytest.mark.parametrize("name", ["ocel_id", "ocel:activity"])
def test_sqlite_refuses_names_of_the_format(tmp_path: Path, name: str) -> None:
    ocel = o.OCEL.from_tables(
        events={"event_id": ["e"], "activity": ["a"], "timestamp": ["2024"]},
        objects={"object_id": ["x"], "object_type": ["T"], name: [1]},
    )
    with pytest.raises(ia.SchemaError, match="cannot be a SQLite column"):
        o.write(ocel, tmp_path / "x.sqlite")
    o.write(ocel, tmp_path / "x.json")
    assert o.read(tmp_path / "x.json") == ocel


def test_sqlite_layout_and_sparse_tables(rich: o.OCEL, tmp_path: Path) -> None:
    path = tmp_path / "x.sqlite"
    o.write(rich, path)
    with closing(sqlite3.connect(path)) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {
            "event", "object", "event_map_type", "object_map_type", "event_object", "object_object",
        } <= tables  # fmt: skip
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        db.execute("DROP TABLE event_object")
        db.commit()
    with pytest.raises(ia.ParseError, match="no table 'event_object'"):
        o.read(path)


def test_sqlite_object_table_without_times(tmp_path: Path) -> None:
    """Other writers leave out ``ocel_time`` for types that never change, and echo columns."""
    path = tmp_path / "x.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript(
            """
            CREATE TABLE event (ocel_id TEXT, ocel_type TEXT);
            CREATE TABLE object (ocel_id TEXT, ocel_type TEXT);
            CREATE TABLE event_map_type (ocel_type TEXT, ocel_type_map TEXT);
            CREATE TABLE object_map_type (ocel_type TEXT, ocel_type_map TEXT);
            CREATE TABLE event_object (ocel_event_id TEXT, ocel_object_id TEXT, ocel_qualifier TEXT);
            CREATE TABLE object_object (ocel_source_id TEXT, ocel_target_id TEXT, ocel_qualifier TEXT);
            CREATE TABLE event_Pay (ocel_id TEXT, ocel_time TIMESTAMP, "ocel:activity" TEXT);
            CREATE TABLE object_Item (ocel_id TEXT, price REAL);
            INSERT INTO event VALUES ('e1', 'Pay');
            INSERT INTO object VALUES ('i1', 'Item');
            INSERT INTO event_map_type VALUES ('Pay', 'Pay');
            INSERT INTO object_map_type VALUES ('Item', 'Item');
            INSERT INTO event_object VALUES ('e1', 'i1', NULL);
            INSERT INTO event_Pay VALUES ('e1', '2024-01-01 00:00:00', 'Pay');
            INSERT INTO object_Item VALUES ('i1', 2.5);
            """
        )
        db.commit()
    ocel = o.read(path)
    assert ocel.objects["price"].tolist() == [2.5]
    assert ocel.object_changes.n_rows == 0
    assert ocel.event_attributes == ()


def test_gzip_is_really_compressed(rich: o.OCEL, tmp_path: Path) -> None:
    o.write(rich, tmp_path / "x.json.gz")
    assert "eventTypes" in json.loads(gzip.decompress((tmp_path / "x.json.gz").read_bytes()))


@pytest.mark.parametrize("name", ["x.json", "x.json.gz", "x.xml", "x.xml.gz", "x.sqlite"])
@pytest.mark.parametrize("content", [b"", b"hello", b"\x00\xff" * 50, b"\x1f\x8b\x08\x00broken"])
def test_damaged_files_are_parse_errors(tmp_path: Path, name: str, content: bytes) -> None:
    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises(ia.ParseError, match=name.replace(".", r"\.")):
        o.read(path)


def test_cut_off_files_are_parse_errors(rich: o.OCEL, tmp_path: Path) -> None:
    for name in ("x.json", "x.json.gz", "x.xml", "x.xml.gz", "x.sqlite"):
        path = tmp_path / name
        o.write(rich, path)
        path.write_bytes(path.read_bytes()[:-200])
        with pytest.raises(ia.ParseError):
            o.read(path)


def test_hostile_json(tmp_path: Path) -> None:
    path = tmp_path / "x.json"
    path.write_text("[" * 200_000 + "]" * 200_000, encoding="utf-8")
    with pytest.raises(ia.ParseError, match="nested too deeply"):
        o.read(path)
    path.write_text('{"events": [], "objects": [], "x": ' + "9" * 6000 + "}", encoding="utf-8")
    with pytest.raises(ia.ParseError, match="number cannot be read"):
        o.read(path)


@pytest.mark.parametrize("value", [None, True, [], {}, [1], 2.0**60, "\x00", -1, "", 1e400])
def test_odd_values_never_leak_other_errors(tmp_path: Path, value: object) -> None:
    """Put an odd value in every place of a valid file."""
    good = json.loads(_json(tmp_path).read_text(encoding="utf-8"))

    def places(node: object, path: tuple[object, ...] = ()) -> list[tuple[object, ...]]:
        inner = node.items() if isinstance(node, dict) else ()
        inner = enumerate(node) if isinstance(node, list) else inner
        return [path, *(p for k, v in inner for p in places(v, (*path, k)))]

    for *parents, last in places(good)[1:]:
        data = json.loads(json.dumps(good))
        node = data
        for key in parents:
            node = node[key]
        node[last] = value
        path = tmp_path / "odd.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        message = ""
        try:
            o.read(path)
        except ia.ParseError as exc:
            message = str(exc)
        assert message.count("odd.json") == bool(message)


def test_bad_option_is_not_a_parse_error(tmp_path: Path) -> None:
    for name in ("x.json", "x.xml", "x.sqlite"):
        o.write(o.datasets.order_management(n_orders=2), tmp_path / name)
        with pytest.raises(ia.OptionError, match="dangling"):
            o.read(tmp_path / name, dangling="ignore")
