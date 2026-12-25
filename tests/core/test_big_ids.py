"""Case ids at the edge of int64: no id may change its value or merge with another."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pytest

import intarsia as ia
from intarsia.core import factorize, normalize_case_ids

BOUNDARIES = [2**63 - 1, 2**63, 2**64 - 1, 2**64]


def _columns(ids: Any) -> dict[str, Any]:
    return {"case_id": ids, "activity": ["a", "b", "c"]}


def _python_ints(value: int) -> ia.EventLog:
    return ia.EventLog.from_columns(_columns([value, value, value - 1]))


def _object_array(value: int) -> ia.EventLog:
    return ia.EventLog.from_columns(_columns(np.array([value, value, value - 1], dtype=object)))


def _uint64(value: int) -> ia.EventLog:
    return ia.EventLog.from_columns(_columns(np.array([value, value, value - 1], dtype=np.uint64)))


def _records(value: int) -> ia.EventLog:
    return ia.EventLog.from_records(
        [
            {"case_id": c, "activity": a}
            for c, a in zip([value, value, value - 1], "abc", strict=True)
        ]
    )


def _traces(value: int) -> ia.EventLog:
    return ia.EventLog.from_traces([["a", "b"], ["c"]], case_ids=[value, value - 1])


def _pandas(value: int) -> ia.EventLog:
    pd = pytest.importorskip("pandas")
    dtype = "uint64" if value < 2**64 else object
    return ia.as_log(
        pd.DataFrame(
            {
                "case_id": pd.Series([value, value, value - 1], dtype=dtype),
                "activity": ["a", "b", "c"],
            }
        )
    )


def _polars(value: int) -> ia.EventLog:
    pl = pytest.importorskip("polars")
    if value >= 2**64:
        pytest.skip("polars has no integer type that holds 2**64")
    return ia.as_log(
        pl.DataFrame(
            {
                "case_id": pl.Series([value, value, value - 1], dtype=pl.UInt64),
                "activity": ["a", "b", "c"],
            }
        )
    )


def _arrow(value: int) -> ia.EventLog:
    pa = pytest.importorskip("pyarrow")
    if value >= 2**64:
        pytest.skip("Arrow has no integer type that holds 2**64")
    return ia.as_log(
        pa.table(
            {
                "case_id": pa.array([value, value, value - 1], type=pa.uint64()),
                "activity": ["a", "b", "c"],
            }
        )
    )


KINDS = {
    "python ints": _python_ints,
    "object array": _object_array,
    "uint64 array": _uint64,
    "records": _records,
    "from_traces": _traces,
    "pandas": _pandas,
    "polars": _polars,
    "arrow": _arrow,
}


@pytest.mark.parametrize("value", BOUNDARIES)
@pytest.mark.parametrize("kind", list(KINDS))
def test_integer_ids_keep_their_value(kind: str, value: int) -> None:
    if kind == "uint64 array" and value >= 2**64:
        pytest.skip("uint64 cannot hold 2**64")
    log = KINDS[kind](value)
    assert log.n_cases == 2
    assert sorted(int(i) for i in log.case_ids) == [value - 1, value]  # exact, never negative
    assert log.case_lengths.sum() == 3
    assert sorted(len(t) for t in log) == [1, 2]
    if value <= 2**63 - 1:
        assert log.case_ids.dtype == np.int64
    elif value <= 2**64 - 1:
        assert log.case_ids.dtype == np.uint64  # unsigned 64-bit hashes stay what they are
        assert log.case_ids.tolist() == [value - 1, value]  # sorted numerically
        assert log.to_records()[0]["case_id"] in (value - 1, value)
    else:
        assert log.case_ids.dtype.kind == "U"  # no 64-bit type holds it: decimal strings
        assert str(value) in log.case_ids.tolist()
    assert (
        log.trace(case_id=value).case_id == log.case_ids.tolist()[-1]
        or log.case_ids.dtype.kind == "U"
    )
    assert pickle.loads(pickle.dumps(log)) == log
    assert hash(log) == hash(KINDS[kind](value))
    assert log.trace(case_id=log.case_ids[0]).case_id == log.case_ids[0]
    assert ia.EventLog.from_records(log.to_records()) == log


@pytest.mark.parametrize("value", BOUNDARIES)
def test_whole_float_ids_keep_their_value(value: int) -> None:
    # float(2**63 - 1) and float(2**64 - 1) round to 2.0**63 and 2.0**64: the float *is* that number.
    ids = np.array([float(value), float(value), float(2**62)])
    log = ia.EventLog.from_columns(_columns(ids))
    assert log.n_cases == 2
    assert sorted(int(i) for i in log.case_ids) == [2**62, int(float(value))]
    assert log.case_ids.dtype == (np.uint64 if float(value) < 2.0**64 else np.dtype("U20"))


def test_float_ids_of_two_to_the_63_and_64_do_not_merge() -> None:
    log = ia.EventLog.from_columns(_columns(np.array([2.0**63, 2.0**63, 2.0**64])))
    assert log.n_cases == 2
    assert log.case_ids.tolist() == ["18446744073709551616", "9223372036854775808"]
    unsigned = ia.EventLog.from_columns(_columns(np.array([2.0**63, 2.0**63, 2.0**63 + 2048])))
    assert unsigned.case_ids.tolist() == [2**63, 2**63 + 2048]
    assert unsigned.case_ids.dtype == np.uint64
    small = ia.EventLog.from_columns(_columns(np.array([3.0, 3.0, -(2.0**63)])))
    assert small.case_ids.tolist() == [-(2**63), 3]  # the lowest int64 is in range
    assert small.case_ids.dtype == np.int64
    below = ia.EventLog.from_columns(_columns(np.array([3.0, 3.0, -(2.0**63) * 2])))
    assert below.case_ids.tolist() == ["-18446744073709551616", "3"]


def test_floats_that_are_not_whole_stay_what_they_are() -> None:
    log = ia.EventLog.from_columns(_columns(np.array([1.5, 1.5, 2.0])))
    assert log.case_ids.tolist() == ["1.5", "2.0"]
    with_inf = ia.EventLog.from_columns(_columns([float("inf"), float("inf"), 1.0]))
    assert with_inf.case_ids.tolist() == ["1.0", "inf"]


def test_ids_inside_int64_are_integers_for_every_integer_dtype() -> None:
    for dtype in (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64):
        top = min(np.iinfo(dtype).max, 2**63 - 1)
        log = ia.EventLog.from_columns(_columns(np.array([top, top, 0], dtype=dtype)))
        assert log.case_ids.dtype == np.int64
        assert log.case_ids.tolist() == [0, top]
    lowest = ia.EventLog.from_columns(
        _columns(np.array([-(2**63), -(2**63), 2**63 - 1], dtype=np.int64))
    )
    assert lowest.case_ids.tolist() == [-(2**63), 2**63 - 1]
    mixed = ia.EventLog.from_columns(_columns([-1, -1, 2**63]))  # no integer dtype holds both
    assert mixed.case_ids.tolist() == ["-1", "9223372036854775808"]


def test_unsigned_hashes_all_survive() -> None:
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 2**64, size=2000, dtype=np.uint64)
    log = ia.EventLog.from_columns({"case_id": ids, "activity": ["a"] * ids.shape[0]})
    assert log.n_cases == np.unique(ids).shape[0]
    assert {int(i) for i in log.case_ids} == {int(i) for i in ids}
    assert log.case_ids.dtype == np.uint64
    assert np.array_equal(log.case_ids, np.unique(ids))  # joins back to the source without a cast
    assert int((ids >= 2**63).sum()) > 500  # about half of them were at risk


def test_normalize_case_ids_boundaries() -> None:
    for value in BOUNDARIES:
        uniques, codes = factorize([value, 5, value])
        ids, remap = normalize_case_ids(uniques)
        assert [int(i) for i in ids[remap[codes]]] == [value, 5, value]
    assert normalize_case_ids([2**63, 5])[0].dtype == np.uint64
    assert normalize_case_ids([2**64 - 1])[0].tolist() == [2**64 - 1]
    assert normalize_case_ids([2**64, 5])[0].tolist() == ["18446744073709551616", "5"]
    ids, _ = normalize_case_ids([np.uint64(2**63), np.int64(-5)])
    assert ids.tolist() == ["-5", "9223372036854775808"]
    ids, _ = normalize_case_ids([2**63 - 1, -(2**63)])
    assert ids.dtype == np.int64


def test_other_integer_columns_are_not_narrowed() -> None:
    big = np.array([2**63 + 1, 2**64 - 1, 7], dtype=np.uint64)
    log = ia.EventLog.from_columns({**_columns([1, 1, 2]), "ref": big, "amount": [2**70, 1, 2]})
    assert log["ref"].dtype == np.uint64
    assert log["ref"].tolist() == big.tolist()
    assert log["amount"].tolist() == [2**70, 1, 2]  # an object column of exact Python ints
    assert log.to_records()[0]["ref"] == 2**63 + 1
    lifted = log.with_case_attr("hash", np.array([2**64 - 1, 2**63], dtype=np.uint64))
    assert lifted.case_attr("hash").tolist() == [2**64 - 1, 2**63]
    table = ia.Table({"id": big})
    assert table["id"].tolist() == big.tolist()
    assert table.sort("id")["id"].tolist() == sorted(big.tolist())
    for bad in (np.array([2**63], dtype=np.uint64), [2**64], np.array([2.0**63])):
        with pytest.raises(ia.SchemaError, match="outside the range"):
            ia.to_datetime64(bad, unit="ns")


def _log(ids: list[int], dtype: Any = None) -> ia.EventLog:
    return ia.EventLog.from_columns(
        {"case_id": np.array(ids, dtype=dtype) if dtype else ids, "activity": ["a"] * len(ids)}
    )


def test_concat_never_promotes_ids_to_float() -> None:
    signed, unsigned = _log([5, 2**63 - 1]), _log([2**63, 2**64 - 1])
    assert (signed.case_ids.dtype, unsigned.case_ids.dtype) == (np.int64, np.uint64)
    both = ia.concat([signed, unsigned])
    assert both.case_ids.dtype == np.uint64
    assert both.case_ids.tolist() == [5, 2**63 - 1, 2**63, 2**64 - 1]
    assert ia.concat([unsigned, signed]) == both
    negative = ia.concat([_log([-5, 7]), unsigned])  # no integer type holds -5 and 2**64 - 1
    assert sorted(negative.case_ids.tolist()) == sorted(["-5", "7", str(2**63), str(2**64 - 1)])
    assert ia.concat([unsigned, _log([2**63 + 5])]).case_ids.dtype == np.uint64
    with pytest.raises(ia.SchemaError, match="occurs in more than one log"):
        ia.concat([unsigned, _log([2**63])])
    keyed = ia.concat([unsigned, unsigned], keys=["x", "y"])
    assert f"x/{2**63}" in keyed.case_ids.tolist()
    text = ia.concat([unsigned, ia.EventLog.from_traces([["a"]], case_ids=["c1"])])
    assert sorted(text.case_ids.tolist()) == sorted([str(2**63), str(2**64 - 1), "c1"])


def test_lookup_and_operations_on_unsigned_ids_are_exact() -> None:
    log = _log([2**63, 2**63 + 1, 2**64 - 1, 3])
    assert log.case_ids.tolist() == [3, 2**63, 2**63 + 1, 2**64 - 1]
    for value in log.case_ids.tolist():
        assert log.trace(case_id=value).case_id == value
        assert log.trace(case_id=np.uint64(value)).case_id == value
    for absent in (2**63 + 2, -1, 2**64, 2**70, "3", 3.5, True):
        with pytest.raises(KeyError):
            log.trace(case_id=absent)
    signed = _log([3, 4])
    for absent in (2**63, 2**64, -(2**63) - 1, 5):
        with pytest.raises(KeyError):
            signed.trace(case_id=absent)
    assert signed.trace(case_id=3.0).case_id == 3
    kept = log.filter_cases(log.case_ids >= 2**63)
    assert kept.case_ids.tolist() == [2**63, 2**63 + 1, 2**64 - 1]
    assert kept.case_ids.dtype == np.uint64  # filtering never re-types the ids
    assert log.take_cases([3, 0]).case_ids.tolist() == [3, 2**64 - 1]
    assert log.sample(2, seed=1).case_ids.dtype == np.uint64
    assert log != _log([2**63, 2**63 + 1, 2**64 - 2, 3])
    assert log == _log([3, 2**64 - 1, 2**63 + 1, 2**63], dtype=object)
    assert log.fingerprint() != _log([2**63, 2**63 + 1, 2**64 - 2, 3]).fingerprint()
    tagged = log.with_case_attr("tier", {2**64 - 1: "gold", 3: "basic"})
    assert tagged.case_attr("tier").tolist() == ["basic", None, None, "gold"]
    parts = tagged.split_by("tier")
    assert parts["gold"].case_ids.tolist() == [2**64 - 1]
    assert log["case_id"].dtype == np.uint64
    assert log.to_columns()["case_id"].tolist() == log.case_ids.tolist()
    assert [r["case_id"] for r in log.to_records()] == log.case_ids.tolist()
    assert all(type(r["case_id"]) is int for r in log.to_records())
    from intarsia.testing import assert_log_equal

    assert_log_equal(log, pickle.loads(pickle.dumps(log)))
    with pytest.raises(AssertionError):
        assert_log_equal(log, _log([2**63, 2**63 + 1, 2**64 - 2, 3]))


def test_exports_keep_unsigned_ids() -> None:
    log = _log([2**63, 2**64 - 1, 3])
    pd = pytest.importorskip("pandas")
    frame = log.to_pandas()
    assert isinstance(frame, pd.DataFrame)
    assert frame["case_id"].tolist() == [3, 2**63, 2**64 - 1]
    assert str(frame["case_id"].dtype) == "uint64"
    assert ia.as_log(frame) == log
    pa = pytest.importorskip("pyarrow")
    arrow = log.to_arrow()
    assert arrow.schema.field("case_id").type == pa.uint64()
    assert ia.as_log(arrow) == log
    pl = pytest.importorskip("polars")
    polars = log.to_polars()
    assert polars["case_id"].dtype == pl.UInt64
    assert ia.as_log(polars) == log
