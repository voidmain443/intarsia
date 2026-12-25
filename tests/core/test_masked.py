"""A masked entry of a ``numpy.ma.MaskedArray`` is a missing value, everywhere."""

from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import pytest

import intarsia as ia
from intarsia.core import as_column, factorize, is_missing, unmasked

MASK = [False, False, True]
BIG = 2**63


def _masked(kind: str) -> np.ma.MaskedArray[Any, Any]:
    data: Any = {
        "int64": np.array([7, 2**62 + 1, 9], dtype=np.int64),
        "uint64": np.array([7, BIG, 9], dtype=np.uint64),
        "float": np.array([1.5, 2.5, 3.5]),
        "str": np.array(["x", "y", "z"]),
        "object": np.array(["x", 2, ("t",)], dtype=object),
        "bool": np.array([True, False, True]),
        "datetime": np.array(
            ["2024-01-01", "2024-01-02T03:04:05.123456789", "2024-01-03"], "M8[ns]"
        ),
        "timedelta": np.array([1, 2, 3], "m8[s]"),
    }[kind]
    return np.ma.array(data, mask=MASK)


# what the two kept entries and the masked one look like after conversion
WANT: dict[str, tuple[str, list[Any]]] = {
    "int64": ("O", [7, 2**62 + 1, None]),
    "uint64": ("O", [7, BIG, None]),
    "float": ("f", [1.5, 2.5, None]),
    "str": ("O", ["x", "y", None]),
    "object": ("O", ["x", 2, None]),
    "bool": ("O", [True, False, None]),
    "datetime": ("M", ["2024-01-01T00:00:00.000000000", "2024-01-02T03:04:05.123456789", None]),
    "timedelta": ("m", [1, 2, None]),
}
KINDS = list(WANT)


def _plain(arr: np.ndarray[Any, Any]) -> list[Any]:
    """Cells as comparable Python values, a missing one as None."""
    assert type(arr) is np.ndarray, type(arr)  # never a MaskedArray
    out: list[Any] = []
    for cell in arr.tolist() if arr.dtype.kind not in "Mm" else list(arr):
        assert cell is not np.ma.masked
        if is_missing(cell):
            out.append(None)
        elif isinstance(cell, np.datetime64):
            out.append(str(cell))
        elif isinstance(cell, np.timedelta64):
            out.append(int(cell.astype("m8[s]").astype(np.int64)))
        else:
            out.append(cell)
    return out


def _check(arr: np.ndarray[Any, Any], kind: str) -> None:
    dtype_kind, cells = WANT[kind]
    assert arr.dtype.kind == dtype_kind, (kind, arr.dtype)
    got = _plain(arr)
    assert got == cells
    assert [type(c) for c in got] == [type(c) for c in cells]  # 2**63 stays an int


def test_is_missing_knows_the_masked_constant() -> None:
    assert is_missing(np.ma.masked)
    assert is_missing(np.ma.array([1, 2], mask=[False, True])[1])
    assert not is_missing(np.ma.array([1, 2], mask=[False, True])[0])


@pytest.mark.parametrize("kind", KINDS)
def test_unmasked_and_as_column(kind: str) -> None:
    _check(unmasked(_masked(kind)), kind)
    _check(as_column(_masked(kind)), kind)


def test_unmasked_leaves_everything_else_alone() -> None:
    plain = np.array([1, 2])
    assert unmasked(plain) is plain
    values = [1, 2]
    assert unmasked(values) is values
    full = np.ma.array(np.array([1, BIG], dtype=np.uint64))  # nothing masked
    out = unmasked(full)
    assert type(out) is np.ndarray
    assert out.dtype == np.uint64
    assert out.tolist() == [1, BIG]
    assert np.shares_memory(out, full.data)
    source = _masked("float")
    unmasked(source)
    assert source.mask.tolist() == MASK  # the caller's array is not changed
    assert source.data.tolist() == [1.5, 2.5, 3.5]


def test_a_masked_constant_in_a_list_is_missing() -> None:
    assert as_column([1, np.ma.masked, 3]).tolist() == [1, None, 3]
    assert as_column(["a", np.ma.masked]).tolist() == ["a", None]
    assert ia.Table({"x": [BIG, np.ma.masked]})["x"].tolist() == [BIG, None]
    assert factorize(["a", np.ma.masked, "a"])[1].tolist() == [0, -1, 0]
    assert np.isnat(ia.to_datetime64(["2024-01-01", np.ma.masked])[1])
    log = ia.EventLog.from_columns(
        {"case_id": [1, 1, np.ma.masked], "activity": ["a", "b", "c"]}, missing="drop"
    )
    assert log.case_ids.tolist() == [1]
    assert log.n_events == 2


@pytest.mark.parametrize("kind", KINDS)
def test_factorize_gives_masked_entries_the_missing_code(kind: str) -> None:
    uniques, codes = factorize(_masked(kind))
    assert codes.tolist()[2] == -1
    assert sorted(codes.tolist()[:2]) == [0, 1]
    assert len(uniques) == 2
    assert not any(u is np.ma.masked for u in uniques)


@pytest.mark.parametrize("kind", KINDS)
def test_table_columns(kind: str) -> None:
    table = ia.Table({"x": _masked(kind), "n": [1, 2, 3]})
    _check(table["x"], kind)
    _check(ia.Table({"n": [1, 2, 3]}).with_column("x", _masked(kind))["x"], kind)
    records = table.to_records()
    assert all(r["x"] is not np.ma.masked for r in records)
    assert is_missing(records[2]["x"])
    assert "--" not in table.to_csv()
    assert "--" not in table.to_text().splitlines()[-1] or kind == "float"


@pytest.mark.parametrize("kind", KINDS)
def test_event_and_case_attributes(kind: str) -> None:
    log = ia.EventLog.from_columns(
        {"case_id": [1, 2, 3], "activity": ["a", "b", "c"], "x": _masked(kind)}
    )
    _check(log["x"], kind)
    built = ia.EventLog.from_records(
        [
            {"case_id": c, "activity": a, "x": x}
            for c, a, x in zip([1, 2, 3], "abc", _masked(kind), strict=True)
        ]
    )
    assert is_missing(_plain(built["x"])[2])
    assert _plain(built["x"])[:2] == WANT[kind][1][:2]

    base = ia.EventLog.from_columns({"case_id": [1, 2, 3], "activity": ["a", "b", "c"]})
    _check(base.with_column("x", _masked(kind))["x"], kind)
    with_attr = base.with_case_attr("x", _masked(kind))
    _check(with_attr.case_attr("x"), kind)

    for records in (log.to_records(), log.to_records(raw=True), with_attr.to_records()):
        assert all(r["x"] is not np.ma.masked for r in records)
        assert is_missing(records[2]["x"])
        assert records[1]["x"] is not None
    if kind == "uint64":
        assert log.to_records()[1]["x"] == BIG
        assert type(log.to_records()[1]["x"]) is int
    if kind == "datetime":
        assert log.to_records()[2]["x"] is None
        assert log.to_records()[0]["x"] == dt.datetime(2024, 1, 1)
        assert np.isnat(log.to_records(raw=True)[2]["x"])


@pytest.mark.parametrize(
    ("kind", "ids", "dtype"),
    [
        ("int64", [7, 2**62 + 1], "int64"),
        ("uint64", [7, BIG], "uint64"),
        ("float", ["1.5", "2.5"], "str"),
        ("str", ["x", "y"], "str"),
        ("datetime", ["2024-01-01T00:00:00.000000000", "2024-01-02T03:04:05.123456789"], "str"),
    ],
)
def test_masked_case_ids_follow_the_missing_rule(kind: str, ids: list[Any], dtype: str) -> None:
    columns = {"case_id": _masked(kind), "activity": ["a", "b", "c"]}
    with pytest.raises(ia.MissingValueError, match="1 of 3 events"):
        ia.EventLog.from_columns(columns)
    log = ia.EventLog.from_columns(columns, missing="drop")
    assert log.n_events == 2
    assert type(log.case_ids) is np.ndarray
    assert (log.case_ids.dtype.name if log.case_ids.dtype.kind != "U" else "str") == dtype
    assert log.case_ids.tolist() == ids  # exact: no float on the way, no '--', no 'None'
    assert [r["case_id"] for r in log.to_records()] == ids

    records = [{"case_id": c, "activity": a} for c, a in zip(_masked(kind), "abc", strict=True)]
    with pytest.raises(ia.MissingValueError):
        ia.EventLog.from_records(records)
    again = ia.EventLog.from_records(records, missing="drop")
    assert again.case_ids.tolist() == ids
    assert again.case_ids.dtype == log.case_ids.dtype


def test_masked_ids_keep_every_boundary_value() -> None:
    for value, dtype in ((2**63 - 1, "int64"), (2**63, "uint64"), (2**64 - 1, "uint64")):
        ids = np.ma.array(np.array([value, 5, 1], dtype=np.uint64), mask=[False, False, True])
        log = ia.EventLog.from_columns(
            {"case_id": ids, "activity": ["a", "b", "c"]}, missing="drop"
        )
        assert log.case_ids.dtype.name == dtype
        assert sorted(log.case_ids.tolist()) == [5, value]
        assert log.trace(case_id=value).activities == ("a",)


@pytest.mark.parametrize("kind", ["str", "int64", "object"])
def test_masked_activities_follow_the_missing_rule(kind: str) -> None:
    columns = {"case_id": [1, 1, 2], "activity": _masked(kind)}
    with pytest.raises(ia.MissingValueError, match="'activity'"):
        ia.EventLog.from_columns(columns)
    log = ia.EventLog.from_columns(columns, missing="drop")
    assert log.n_events == 2
    assert "--" not in log.activities
    assert "None" not in log.activities
    assert set(log.activities) == {str(v) for v in WANT[kind][1][:2]}


def test_masked_timestamps_follow_the_missing_rule() -> None:
    columns = {"case_id": [1, 1, 2], "activity": ["a", "b", "c"], "timestamp": _masked("datetime")}
    with pytest.raises(ia.MissingValueError, match="'timestamp'"):
        ia.EventLog.from_columns(columns)
    log = ia.EventLog.from_columns(columns, missing="drop")
    assert type(log.timestamps) is np.ndarray
    assert [str(t) for t in log.timestamps] == WANT["datetime"][1][:2]
    text = np.ma.array(["2024-01-01", "2024-01-02", "junk"], mask=MASK)
    assert not np.isnat(
        ia.EventLog.from_columns({**columns, "timestamp": text}, missing="drop").timestamps
    ).any()
    stamps = ia.to_datetime64(_masked("datetime"))
    assert type(stamps) is np.ndarray
    assert np.isnat(stamps).tolist() == MASK
    seconds = ia.to_datetime64(np.ma.array([0, 60, 99], mask=MASK), unit="s")
    assert np.isnat(seconds).tolist() == MASK
    assert str(seconds[1]) == "1970-01-01T00:01:00.000000000"


def test_from_traces_and_other_constructors() -> None:
    log = ia.EventLog.from_traces(
        [["a"], ["b"], ["c"]],
        case_ids=np.ma.array(np.array([1, BIG, 3], dtype=np.uint64), mask=[False, False, False]),
    )
    assert log.case_ids.dtype == np.uint64
    with pytest.raises(ia.IntarsiaError):
        ia.EventLog.from_traces([["a"], ["b"], ["c"]], case_ids=_masked("uint64"))
    table = ia.Table({"case_id": _masked("uint64"), "activity": ["a", "b", "c"]})
    assert table["case_id"].tolist() == [7, BIG, None]
