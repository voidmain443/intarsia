"""XES: hand-written fixtures and round trips."""

from __future__ import annotations

import gzip
import io
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given

import intarsia as ia
from intarsia.io import read_xes, write_xes, xes_header
from intarsia.testing import assert_log_equal
from intarsia.testing import strategies as ist

from .conftest import rich_logs

FULL = """<?xml version="1.0" encoding="UTF-8" ?>
<!-- a comment -->
<log xes.version="1849-2016" xes.features="nested-attributes" xmlns="http://www.xes-standard.org/">
  <extension name="Concept" prefix="concept" uri="http://www.xes-standard.org/concept.xesext"/>
  <extension name="Cost" prefix="cost" uri="http://www.xes-standard.org/cost.xesext"/>
  <global scope="trace"><string key="concept:name" value="__INVALID__"/></global>
  <global scope="event">
    <string key="concept:name" value="__INVALID__"/>
    <string key="lifecycle:transition" value="complete"/>
  </global>
  <classifier name="Both" keys="concept:name lifecycle:transition"/>
  <classifier name="Quoted" keys="'concept:name' 'my key'"/>
  <classifier name="Spaces" keys="concept:name my key"/>
  <classifier name="Broken" keys="nope"/>
  <string key="concept:name" value="보험 청구"/>
  <string key="source" value="synthetic"><string key="system" value="demo"/></string>
  <trace>
    <string key="concept:name" value="case &amp; 1"/>
    <int key="amount" value="100"/>
    <boolean key="vip" value="true"/>
    <event>
      <string key="concept:name" value="접수"/>
      <string key="lifecycle:transition" value="start"/>
      <string key="org:resource" value="Kim"/>
      <date key="time:timestamp" value="2024-01-01T09:00:00.000+09:00"/>
      <float key="cost:total" value="1.5"/>
      <id key="identity:id" value="6a2f41a3-c54c-fce8-32d2-0324e1c32e22"/>
      <string key="my key" value="x"/>
      <list key="cost:drivers"><values>
        <string key="driver" value="labour"><float key="cost:amount" value="1.0"/></string>
        <string key="driver" value="paper"/>
      </values></list>
    </event>
    <event>
      <string key="concept:name" value="접수"/>
      <string key="lifecycle:transition" value="complete"/>
      <date key="time:timestamp" value="2024-01-01T01:00:00Z"/>
      <float key="cost:total" value="2"/>
      <string key="my key" value="y"><int key="depth" value="2"><boolean key="deep" value="false"/></int></string>
    </event>
  </trace>
  <trace>
    <string key="concept:name" value="case 0"/>
    <event>
      <date key="time:timestamp" value="2023-12-31T23:00:00.5-01:00"/>
      <string key="concept:name" value="종료"/>
      <string key="lifecycle:transition" value="complete"/>
      <int key="count" value="7"/>
    </event>
  </trace>
</log>
"""


def xes(text: str) -> io.BytesIO:
    return io.BytesIO(text.encode("utf-8"))


def test_everything_in_one_file() -> None:
    log = read_xes(xes(FULL))
    assert log.case_ids.tolist() == ["case & 1", "case 0"]
    assert log.to_traces() == [("접수", "접수"), ("종료",)]
    assert log.roles == ia.Roles(
        "case:concept:name", "concept:name", "time:timestamp", None, "org:resource"
    )
    assert log.timestamps.astype(str).tolist() == [
        "2024-01-01T00:00:00.000000000",
        "2024-01-01T01:00:00.000000000",
        "2024-01-01T00:00:00.500000000",
    ]
    assert log.case_attr("case:amount").tolist()[0] == 100
    assert np.isnan(log.case_attr("case:amount")[1])
    assert log.case_attr("case:vip").tolist() == [True, None]
    assert log["org:resource"].tolist() == ["Kim", None, None]
    assert log["cost:total"].tolist()[:2] == [1.5, 2.0]
    assert log["cost:drivers"][0] == ({"driver": "labour", "cost:amount": 1.0}, "paper")
    assert log["my key"].tolist() == ["x", "y", None]
    assert log["my key/depth"].tolist()[1] == 2
    assert log["my key/depth/deep"].tolist() == [None, False, None]


def test_header() -> None:
    header = xes_header(xes(FULL))
    assert header["version"] == "1849-2016"
    assert header["attributes"]["concept:name"] == "보험 청구"
    assert header["attributes"]["source"] == {"source": "synthetic", "system": "demo"}
    assert header["extensions"][1]["prefix"] == "cost"
    assert header["globals"]["event"]["lifecycle:transition"] == "complete"
    assert header["classifiers"]["Both"] == "concept:name lifecycle:transition"


def test_classifiers() -> None:
    log = read_xes(xes(FULL), classifier="Both")
    assert log.roles.activity == "Both"
    assert log.to_traces()[0] == ("접수+start", "접수+complete")
    for name in ("Quoted", "Spaces"):
        assert read_xes(xes(FULL), classifier=name).to_traces()[0] == ("접수+x", "접수+y")
    with pytest.raises(ia.SchemaError, match="no classifier 'x'"):
        read_xes(xes(FULL), classifier="x")
    with pytest.raises(ia.SchemaError, match="nope"):
        read_xes(xes(FULL), classifier="Broken")


def test_other_roles() -> None:
    log = read_xes(xes(FULL), activity="lifecycle:transition", timestamp=None, resource=None)
    assert log.activities == ("complete", "start")
    assert not log.has_timestamps
    with pytest.raises(ia.SchemaError, match="not a column"):
        read_xes(xes(FULL), activity="nope")


def test_old_and_unusual_documents() -> None:
    old = """<log><trace><event><string key="concept:name" value="a"/>
      <list key="l"><string key="k" value="1"/></list>
      <container key="c"><int key="k" value="1"/></container>
      <int key="mixed" value="1"/><unknown key="u" value="1"/></event>
      <event><string key="concept:name" value="b"/><string key="mixed" value="one"/></event>
      </trace></log>"""
    log = read_xes(xes(old))
    assert log.case_ids.tolist() == ["0"]
    assert not log.has_timestamps
    assert log["l"].tolist() == [("1",), None]
    assert log["c"].tolist() == [(1,), None]
    assert log["mixed"].tolist() == [1, "one"]
    assert "u" not in log


def test_events_outside_traces_belong_to_no_case() -> None:
    a = '<event><string key="concept:name" value="{}"/></event>'
    text = f"<log>{a.format('x')}<trace>{a.format('a')}{a.format('b')}</trace>{a.format('y')}</log>"
    assert read_xes(xes(text)).to_traces() == [("a", "b")]


def test_repeated_names_and_empty_traces() -> None:
    event = '<event><string key="concept:name" value="a"/></event>'
    name = '<string key="concept:name" value="{}"/>'
    text = (
        "<log>"
        + "".join(
            f"<trace>{name.format(n) if n else ''}{event}</trace>" for n in ("x", "x", "x#2", None)
        )
        + "</log>"
    )
    with pytest.warns(UserWarning, match="1 traces repeat"):
        log = read_xes(xes(text))
    assert log.n_cases == 4
    assert {"x", "x#2", "x#3"} <= set(log.case_ids.tolist())
    text = f"<log><trace>{name.format('gone')}</trace><trace>{name.format('here')}{event}</trace></log>"
    with pytest.warns(UserWarning, match="1 of 2 traces have no events"):
        assert read_xes(xes(text)).case_ids.tolist() == ["here"]


def test_missing_values() -> None:
    text = """<log><trace><event><string key="concept:name" value="a"/>
      <date key="time:timestamp" value="2024-01-01T00:00:00Z"/></event>
      <event><string key="concept:name" value="b"/></event></trace></log>"""
    with pytest.raises(ia.MissingValueError, match="missing='drop'"):
        read_xes(xes(text))
    assert read_xes(xes(text), missing="drop").to_traces() == [("a",)]


@pytest.mark.parametrize(
    ("text", "error", "message"),
    [
        ("", ia.ParseError, "not well-formed"),
        ("<log><trace>", ia.ParseError, "not well-formed"),
        ("case,activity\n1,a\n", ia.ParseError, "not well-formed"),
        ("<?xml version='1.0' encoding='foo'?><log/>", ia.ParseError, "unknown encoding"),
        ("<html/>", ia.ParseError, "expected <log>, found <html>"),
        ('<log><trace><event><string value="a"/></event></trace></log>', ia.ParseError, "no key"),
        (
            '<log><trace><event><int key="n" value="x"/></event></trace></log>',
            ia.ParseError,
            "'n': 'x' is not a valid int",
        ),
        (
            '<log><trace><event><boolean key="n" value="maybe"/></event></trace></log>',
            ia.ParseError,
            "not a valid boolean",
        ),
        (
            '<log><trace><event><date key="time:timestamp" value="yesterday"/></event></trace></log>',
            ia.ParseError,
            "'time:timestamp'.*yesterday",
        ),
        (
            '<log><trace><event><string key="name" value="a"/></event></trace></log>',
            ia.SchemaError,
            r"read_xes\(path, activity='name'\)",
        ),
    ],
)
def test_malformed_files(text: str, error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        read_xes(xes(text))


def test_damaged_gzip(tmp_path: Path) -> None:
    path = tmp_path / "log.xes.gz"
    path.write_bytes(gzip.compress(FULL.encode())[:-200])
    with pytest.raises(ia.ParseError, match="damaged gzip"):
        read_xes(path)
    with pytest.raises(FileNotFoundError, match="no such file"):
        read_xes(tmp_path / "nope.xes")
    with pytest.raises(IsADirectoryError):
        read_xes(tmp_path)


# ------------------------------------------------------------------ writing


def _round_trip(log: ia.EventLog, folder: Path, name: str = "log.xes") -> ia.EventLog:
    write_xes(log, folder / name)
    return read_xes(folder / name)


@given(rich_logs())
def test_round_trip_of_awkward_logs(tmp_path_factory: Any, log: ia.EventLog) -> None:
    assert_log_equal(_round_trip(log, tmp_path_factory.getbasetemp()), log)


@given(ist.event_logs(attributes=True))
def test_round_trip(tmp_path_factory: Any, log: ia.EventLog) -> None:
    assert_log_equal(_round_trip(log, tmp_path_factory.getbasetemp(), "l.xes.gz"), log)


def test_round_trip_of_every_column_type(tmp_path: Path) -> None:
    n = 3
    columns = {
        "case_id": [1, 1, 2],
        "activity": ["a", "b", "a"],
        "concept:name": ["poses", "as", "activity"],
        "time:timestamp": ["not", "a", "time"],
        "wait": np.array([1, "NaT", 3], dtype="m8[ns]"),
        "u": np.array([1, 2, 2**64 - 1], dtype=np.uint64),
        "far": np.array(["9999-12-31", "NaT", "0001-01-01"], dtype="M8[us]"),
        "tags": np.array([("x", 1), None, ("y",)], dtype=object),
        "mixed": np.array([1, "x", 2.5], dtype=object),
        "texts": np.array(["p", "q", "r"], dtype=object),
        "none": np.array([None] * n, dtype=object),
        "nan": np.full(n, np.nan),
        "nat": np.full(n, np.datetime64("NaT", "ns")),
        "inf": [1.0, np.inf, -np.inf],
        "case:x": [1, 1, 2],
        "x": [5, 5, 6],
        "": ["empty", "column", "name"],
    }
    log = ia.EventLog.from_columns(
        columns, case="case_id", activity="activity", timestamp=None, start_timestamp=None,
        resource=None, case_attributes=["case:x", "x"],
    )  # fmt: skip
    assert_log_equal(_round_trip(log.drop_columns("u"), tmp_path), log.drop_columns("u"))


def test_all_roles_survive(tmp_path: Path) -> None:
    log = ia.EventLog.from_columns(
        {"k": [1], "what": ["a"], "end": ["2024-01-02"], "begin": ["2024-01-01"], "who": ["x"]},
        case="k", activity="what", timestamp="end", start_timestamp="begin", resource="who",
    )  # fmt: skip
    assert_log_equal(_round_trip(log, tmp_path), log)


def test_file_is_standard(tmp_path: Path) -> None:
    log = ia.EventLog.from_columns(
        {
            "order": ["o1", "o1"],
            "step": ["a<b", "c\n\"d\""],
            "at": ["2024-01-01", "2024-01-02"],
            "who": ["kim", None],
            "lifecycle:transition": ["start", "complete"],
            "cost:total": [1.5, 2.0],
            "country": ["KR", "KR"],
        },
        case="order", activity="step", timestamp="at", resource="who", case_attributes=["country"],
    )  # fmt: skip
    write_xes(log, tmp_path / "log.xes")
    ns = {"x": "http://www.xes-standard.org/"}
    root = ET.parse(tmp_path / "log.xes").getroot()
    assert root.tag == "{http://www.xes-standard.org/}log"
    assert root.get("xes.version")
    order = [child.tag.rpartition("}")[2] for child in root]
    ranks = ["extension", "global", "classifier", "string", "trace"]
    assert [ranks.index(t) for t in order] == sorted(ranks.index(t) for t in order)
    prefixes = {e.get("prefix") for e in root.findall("x:extension", ns)}
    assert prefixes == {"concept", "time", "org", "lifecycle", "cost"}
    trace = root.find("x:trace", ns)
    assert trace is not None
    assert [(e.get("key"), e.get("value")) for e in trace.findall("x:string", ns)] == [
        ("concept:name", "o1"),
        ("country", "KR"),
    ]
    first, second = trace.findall("x:event", ns)
    assert {e.get("key"): e.get("value") for e in first} == {
        "concept:name": "a<b",
        "time:timestamp": "2024-01-01T00:00:00+00:00",
        "org:resource": "kim",
        "lifecycle:transition": "start",
        "cost:total": "1.5",
    }
    assert "org:resource" not in {e.get("key") for e in second}


def test_edited_by_another_tool(tmp_path: Path) -> None:
    write_xes(ia.EventLog.from_text("ab, a"), tmp_path / "log.xes")
    text = (tmp_path / "log.xes").read_text(encoding="utf-8")
    added = text.replace('value="b"/>', 'value="b"/><string key="new" value="1"/>')
    assert read_xes(xes(added))["new"].tolist() == [None, "1", None]
    lines = [line for line in text.splitlines() if "intarsia_columns" not in line]
    plain = read_xes(xes("\n".join(lines)))
    assert plain.roles.case == "case:concept:name"
    assert plain.case_ids.tolist() == ["0", "1"]
    assert plain.to_traces() == [("a", "b"), ("a",)]
    damaged = text.replace("&quot;version&quot;", "version")
    assert read_xes(xes(damaged)).roles.case == "case:concept:name"


def test_control_characters_are_refused_before_writing(tmp_path: Path) -> None:
    log = ia.EventLog.from_traces([["fine", "bell\x07"]])
    with pytest.raises(ia.SchemaError, match="XML files cannot hold"):
        write_xes(log, tmp_path / "log.xes")
    assert not (tmp_path / "log.xes").exists()
    with pytest.raises(TypeError, match="EventLog"):
        write_xes([["a"]], tmp_path / "log.xes")  # type: ignore[arg-type]


def test_gzip_output_is_reproducible(tmp_path: Path) -> None:
    log = ia.EventLog.from_text("ab, a", start="2024-01-01")
    write_xes(log, tmp_path / "a.xes.gz")
    write_xes(log, tmp_path / "b.xes.gz")
    assert (tmp_path / "a.xes.gz").read_bytes() == (tmp_path / "b.xes.gz").read_bytes()
    assert (tmp_path / "a.xes.gz").read_bytes()[:2] == b"\x1f\x8b"


def test_reading_does_not_keep_the_document_in_memory(tmp_path: Path) -> None:
    import tracemalloc

    log = ia.EventLog.from_variants({tuple("abcdefghij"): 3000}, start="2024-01-01")
    path = tmp_path / "log.xes"
    write_xes(log, path)

    def peak(parse: Any) -> int:
        tracemalloc.start()
        parse(path)
        top = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return top

    assert peak(read_xes) < peak(ET.parse)  # although it returns all columns


def test_attributes_that_turn_out_to_have_children() -> None:
    # The reader first takes every attribute of an event for a plain one.
    text = """<log><trace><event><string key="concept:name" value="a"/>
      <string key="k" value="plain"/></event>
      <event><string key="concept:name" value="b"/>
      <string key="k" value="outer"><int key="n" value="1"/><string key="k" value="in"/></string>
      <int key="late" value="3"/></event></trace>
      <foo><event><string key="concept:name" value="lost"/></event></foo></log>"""
    log = read_xes(xes(text))
    assert log.to_traces() == [("a", "b")]
    assert log["k"].tolist() == ["plain", "outer"]
    assert log["k/k"].tolist() == [None, "in"]
    assert log["late"].tolist()[1] == 3
