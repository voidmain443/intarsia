"""Ids that are large integers keep their value and never merge."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import intarsia as ia

o = ia.ocel
HUGE = [2**63, 2**63 + 1, 2**60 + 1, 2**60 + 2]
GAPS = [2**53 + 1, None, 2**53, None]
BASE = {"activity": ["a"] * 4, "timestamp": ["2024-01-01"] * 4}


def ids(table: Any) -> list[str]:
    return o.OCEL.from_event_table(table, objects=["o"]).object_ids.tolist()


def text(values: list[int | None]) -> list[str]:
    return sorted(str(v) for v in values if v is not None)


@pytest.mark.parametrize("values", [HUGE, GAPS, [2**63, -1, 2**60 + 1, None]])
def test_plain_python_input(values: list[int | None]) -> None:
    assert sorted(ids({**BASE, "o": values})) == text(values)
    records = [{"activity": "a", "timestamp": "2024", "o": v} for v in values]
    assert sorted(ids(records)) == text(values)
    assert sorted(ids({**BASE, "o": [[v] for v in values]})) == text(values)


def test_event_ids_and_separate_tables() -> None:
    ocel = o.OCEL.from_tables(
        events={"event_id": HUGE, **BASE},
        objects={"object_id": HUGE, "object_type": ["T"] * 4},
        relations={"event_id": HUGE, "object_id": HUGE},
    )
    assert sorted(ocel.event_ids.tolist()) == sorted(ocel.object_ids.tolist()) == text(HUGE)
    assert ocel.n_relations == 4
    assert o.select_objects(ocel, ids=2**63 + 1).n_events == 1


@pytest.mark.parametrize("kind", ["Int64", "int64[pyarrow]", object])
def test_pandas_integers_with_gaps(kind: Any) -> None:
    pd = pytest.importorskip("pandas")
    if "pyarrow" in str(kind):
        pytest.importorskip("pyarrow")
    assert ids(pd.DataFrame({**BASE, "o": pd.array(GAPS, dtype=kind)})) == text(GAPS)


def test_polars_and_arrow_integers_with_gaps() -> None:
    pl = pytest.importorskip("polars")
    assert ids(pl.DataFrame({**BASE, "o": GAPS})) == text(GAPS)
    pa = pytest.importorskip("pyarrow")
    assert ids(pa.table({**BASE, "o": GAPS})) == text(GAPS)


def test_floats_that_may_have_lost_digits_are_refused() -> None:
    assert ids({**BASE, "o": np.array([1.0, np.nan, 2.0, 2.0])}) == ["1", "2"]
    with pytest.raises(ia.SchemaError, match="column 'o'.*too large to be exact"):
        ids({**BASE, "o": np.array([2.0**53, np.nan, 1.0, 2.0])})


@pytest.mark.parametrize("values", [GAPS, [2**53 + 1, float("nan"), 3, 4]])
def test_attributes_keep_their_digits(values: list[Any]) -> None:
    ocel = o.OCEL.from_event_table({**BASE, "ticket": values}, objects=[])
    shown = ocel.event_attr("ticket").tolist()
    assert shown == [v if isinstance(v, int) else None for v in values]


@pytest.mark.parametrize("suffix", ["json", "xml", "sqlite"])
def test_round_trip(tmp_path: Path, suffix: str) -> None:
    table = {**BASE, "id": HUGE, "o": HUGE, "ticket": GAPS}
    ocel = o.OCEL.from_event_table(table, objects=["o"], event_id="id")
    o.write(ocel, tmp_path / f"x.{suffix}")
    assert o.read(tmp_path / f"x.{suffix}") == ocel


def _json(path: Path, *values: str) -> Path:
    events = [
        f'{{"id": {v}, "type": "a", "time": "2024", "relationships": [{{"objectId": {v}}}]}}'
        for v in values
    ]
    objects = [f'{{"id": {v}, "type": "T"}}' for v in values]
    data = f'{{"events": [{", ".join(events)}], "objects": [{", ".join(objects)}]}}'
    json.loads(data)
    path.write_text(data, encoding="utf-8")
    return path


def test_json_numbers(tmp_path: Path) -> None:
    path = tmp_path / "x.json"
    ocel = o.read(_json(path, *map(str, HUGE)))
    assert sorted(ocel.event_ids.tolist()) == sorted(ocel.object_ids.tolist()) == text(HUGE)
    assert o.read(_json(path, "1.0", "2")).object_ids.tolist() == ["1", "2"]
    with pytest.raises(ia.ParseError, match="event number 1.*too large to be exact"):
        o.read(_json(path, "9223372036854775809.0", "9223372036854775810.0"))
    with pytest.raises(ia.ParseError, match="more than once"):
        o.read(_json(path, "1", '"1"'))


def _database(path: Path, kind: str, values: list[Any]) -> Path:
    with closing(sqlite3.connect(path)) as db:
        db.executescript(
            f"""
            CREATE TABLE event (ocel_id {kind}, ocel_type TEXT);
            CREATE TABLE object (ocel_id {kind}, ocel_type TEXT);
            CREATE TABLE event_map_type (ocel_type TEXT, ocel_type_map TEXT);
            CREATE TABLE object_map_type (ocel_type TEXT, ocel_type_map TEXT);
            CREATE TABLE event_object (ocel_event_id TEXT, ocel_object_id TEXT, ocel_qualifier TEXT);
            CREATE TABLE object_object (ocel_source_id TEXT, ocel_target_id TEXT, ocel_qualifier TEXT);
            CREATE TABLE event_a (ocel_id {kind}, ocel_time TIMESTAMP);
            CREATE TABLE object_T (ocel_id {kind});
            INSERT INTO event_map_type VALUES ('a', 'a');
            INSERT INTO object_map_type VALUES ('T', 'T');
            """
        )
        for v in values:
            db.execute("INSERT INTO event VALUES (?, 'a')", (v,))
            db.execute("INSERT INTO object VALUES (?, 'T')", (v,))
            db.execute("INSERT INTO event_a VALUES (?, '2024-01-01')", (v,))
            db.execute("INSERT INTO object_T VALUES (?)", (v,))
            db.execute("INSERT INTO event_object VALUES (?, ?, NULL)", (str(v), str(v)))
        db.commit()
    return path


def test_sqlite_numbers(tmp_path: Path) -> None:
    # Integer ids in one table and the same ids as text in another belong together.
    ocel = o.read(_database(tmp_path / "a.db", "INTEGER", [2**60 + 1, 2**60 + 2]))
    assert (ocel.n_relations, ocel.object_ids.tolist()) == (2, text([2**60 + 1, 2**60 + 2]))
    ocel = o.read(_database(tmp_path / "b.db", "TEXT", [str(v) for v in HUGE]))
    assert sorted(ocel.event_ids.tolist()) == text(HUGE)
    # SQLite itself turns such integers into floats in an INTEGER column: nothing to save.
    with pytest.raises(ia.ParseError, match="too large to be exact"):
        o.read(_database(tmp_path / "c.db", "INTEGER", [str(2**63), str(2**63 + 1)]))
