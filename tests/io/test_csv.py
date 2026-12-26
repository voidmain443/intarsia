"""CSV and TSV: all engines agree."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

import intarsia as ia
from intarsia.io import _csv as module
from intarsia.io import read_csv, write_csv
from intarsia.testing import assert_log_equal

from .conftest import rich_logs

for library in ("pandas", "polars", "pyarrow"):
    pytest.importorskip(library)
ENGINES = ("python", "polars", "pyarrow", "pandas")
every_engine = pytest.mark.parametrize("engine", ENGINES)


def csv(text: str, encoding: str = "utf-8") -> io.BytesIO:
    return io.BytesIO(text.encode(encoding))


ROLES: dict[str, Any] = {
    "case": "case",
    "activity": "what, exactly?",
    "timestamp": "when",
    "resource": "who",
    "case_attributes": ["티어"],
}


@given(rich_logs())
def test_round_trip_with_every_engine(tmp_path_factory: Any, log: ia.EventLog) -> None:
    path = tmp_path_factory.getbasetemp() / "log.csv"
    write_csv(log, path)
    logs = [read_csv(path, engine=engine, **ROLES) for engine in ENGINES]  # type: ignore[arg-type]
    for other in logs[1:]:
        assert_log_equal(other, logs[0])
    back = logs[0]
    for name in log.columns:
        a, b = back[name], log[name]
        if a.dtype.kind == b.dtype.kind:
            assert np.array_equal(a, b, equal_nan=a.dtype.kind in "fM"), name
        else:  # a column without any value has no type in a text file
            assert all(v is None for v in a.tolist()), name
    if back.case_attr("티어").dtype.kind == log.case_attr("티어").dtype.kind:
        assert back.case_attr("티어").tolist() == log.case_attr("티어").tolist()


@given(st.text('ab1,"\n\r ;', max_size=60))
@example(" ")
@example("a,b\n \n1,2")
def test_engines_agree_on_arbitrary_text(text: str) -> None:
    def attempt(engine: Any) -> Any:
        try:
            names, columns = module._parse(csv("x,y\n" + text), engine=engine, delimiter=",")
        except ia.IntarsiaError as error:
            return type(error), str(error)
        return names, [[v or "" for v in c] for c in columns]

    results = [attempt(engine) for engine in ENGINES]
    assert all(r == results[0] for r in results[1:])


@every_engine
def test_types(engine: Any) -> None:
    text = (
        "case_id,activity,timestamp,n,x,ok,code,phone,day,mixed,sparse,none,long\n"
        "007,1.0,2024-01-01T09:00:00+09:00,1,1.5,true,007,+82101,2024-01-01,1,,,92345678901234567890\n"
        "8,1e3,2024-01-01 01:00:00,-2,2,FALSE,010,+82102,2024-01-02,x,3,,92345678901234567891\n"
        "8,,2024-01-01 02:00:00,NULL,nan,True,011,+82103,NULL,NULL,,,1\n"
    )
    log = read_csv(csv(text), engine=engine, missing="drop")
    assert log.case_ids.tolist() == ["007", "8"]
    assert log.activities == ("1.0", "1e3")
    log = read_csv(csv(text.replace("8,,", "8,z,")), engine=engine)
    assert log.timestamps.astype("M8[h]").astype(str).tolist() == [
        "2024-01-01T00", "2024-01-01T01", "2024-01-01T02",
    ]  # fmt: skip
    kinds = {name: log[name].dtype.kind for name in log.columns}
    assert kinds == {
        "case_id": "U", "activity": "U", "timestamp": "M", "n": "f", "x": "f", "ok": "b",
        "code": "U", "phone": "U", "day": "M", "mixed": "U", "sparse": "f", "none": "O", "long": "U",
    }  # fmt: skip
    raw = read_csv(csv(text.replace("8,,", "8,z,")), engine=engine, infer_types=False)
    assert raw["n"].tolist() == ["1", "-2", "NULL"]
    assert raw.has_timestamps


@every_engine
@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|"])
def test_delimiter_is_found(engine: Any, delimiter: str) -> None:
    rows = [["case_id", "activity", "note"], ["1", "a", "x: y"], ["1", "b", "z"]]
    text = "\r\n".join(delimiter.join(r) for r in rows) + "\r\n"
    log = read_csv(csv(text), engine=engine)
    assert log.to_traces() == [("a", "b")]
    assert log["note"].tolist() == ["x: y", "z"]


@every_engine
def test_layout_details(engine: Any) -> None:
    want = ia.EventLog.from_traces([["a", "b"]], case_ids=[1])
    for text in (
        "case_id,activity\n1,a\n1,b",
        "\n\ncase_id,activity\n1,a\n\n1,b\n\n",
        "case_id,activity\n1,a\n,\n1,b\n,\n",
        '"case_id","activity"\r\n"1","a"\r\n"1","b"\r\n',
        "case_id,activity,\n1,a,\n1,b,\n",
        "case_id,activity\r1,a\r1,b\r",
    ):
        log = read_csv(csv(text), engine=engine)
        assert log.select_same if False else log.to_traces() == want.to_traces(), text
        assert log.case_ids.tolist() == [1]
    log = read_csv(csv("1,a\n1,b\n"), columns=["case_id", "activity"], engine=engine)
    assert_log_equal(log, want)
    short = read_csv(csv("case_id,activity,note\n1,a\n1,b,x\n"), engine=engine)
    assert short["note"].tolist() == [None, "x"]


@every_engine
def test_quoted_fields(engine: Any) -> None:
    text = 'case_id,activity\n1,"결제, ""카드"""\n1,"두\n줄"\n1,🚚\n'
    assert read_csv(csv(text), engine=engine).to_traces() == [('결제, "카드"', "두\n줄", "🚚")]
    inches = 'case_id,activity\n1,5" pipe\n1,"6"" pipe"\n'
    assert read_csv(csv(inches), engine=engine).to_traces() == [('5" pipe', '6" pipe')]
    literal = 'case_id,activity\n1,"a\n1,b\n'
    assert read_csv(csv(literal), quotechar=None, engine=engine).to_traces() == [('"a', "b")]
    with pytest.raises(ia.ParseError, match="quotechar=None"):
        read_csv(csv(literal), engine=engine)


def test_encodings() -> None:
    text = "case_id,activity\n1,접수\n"
    want = [("접수",)]
    for encoding in ("utf-8", "utf-8-sig", "utf-16"):
        assert read_csv(csv(text, encoding)).to_traces() == want
    with pytest.raises(ia.ParseError, match="encoding='cp949'"):
        read_csv(csv(text, "cp949"))
    for engine in ENGINES:
        assert read_csv(csv(text, "cp949"), encoding="cp949", engine=engine).to_traces() == want  # type: ignore[arg-type]
    with pytest.raises(ia.OptionError, match="unknown encoding"):
        read_csv(csv(text), encoding="klingon")


def test_timestamp_options() -> None:
    text = "case_id,activity,timestamp\n1,a,31.01.2024 10:00\n1,b,01.02.2024 10:00\n"
    log = read_csv(csv(text), timestamp_format="%d.%m.%Y %H:%M")
    assert log.to_traces() == [("a", "b")]
    with pytest.raises(ia.SchemaError, match="timestamp_format="):
        read_csv(csv(text))
    epoch = "case_id,activity,timestamp\n1,a,1706695200\n"
    assert str(read_csv(csv(epoch), unit="s").timestamps[0]).startswith("2024-01-31T10")
    compact = "case_id,activity,timestamp\n1,a,20240131\n"
    assert str(read_csv(csv(compact), timestamp_format="%Y%m%d").timestamps[0]).startswith(
        "2024-01-31"
    )


@pytest.mark.parametrize(
    ("text", "error", "message"),
    [
        ("", ia.ParseError, "is empty"),
        ("\n\n", ia.ParseError, "is empty"),
        ("a,b\n1,2\n", ia.SchemaError, r"read_csv\(data, case="),
        ("case_id,activity,activity\n", ia.SchemaError, "must be unique"),
        ("case_id,activity\n1,a\n1,a,b\n", ia.ParseError, "data row 2 has 3 fields"),
        ("case_id,activity\n1,\n", ia.MissingValueError, "missing='drop'"),
    ],
)
def test_malformed_files(text: str, error: type[Exception], message: str) -> None:
    for engine in ENGINES:
        with pytest.raises(error, match=message):
            read_csv(csv(text), engine=engine, delimiter=",")  # type: ignore[arg-type]


def test_options_are_checked() -> None:
    with pytest.raises(ValueError, match="engine must be"):
        read_csv(csv("a,b"), engine="excel")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="single character"):
        read_csv(csv("a,b"), delimiter="::")
    with pytest.raises(TypeError, match="mode 'rb'"):
        read_csv(io.StringIO("a,b"))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="path"):
        read_csv(5)  # type: ignore[arg-type]


def test_large_files_use_the_fast_path_and_agree(tmp_path: Path, monkeypatch: Any) -> None:
    log = ia.EventLog.from_variants({("a", "b, c", "d"): 20_000}, start="2024-01-01")
    write_csv(log, tmp_path / "log.csv")
    assert (tmp_path / "log.csv").stat().st_size > module._FAST_FROM
    calls = []
    fast = module._parse_fast
    monkeypatch.setattr(module, "_parse_fast", lambda *a: calls.append(a) or fast(*a))
    monkeypatch.setattr(module, "_parse_python", None)  # must not be needed
    assert_log_equal(read_csv(tmp_path / "log.csv"), log)
    assert len(calls) == 1


def test_very_long_fields() -> None:
    text = f"case_id,activity,note\n1,a,{'x' * 200_000}\n"
    assert len(read_csv(csv(text))["note"][0]) == 200_000


def test_writing(tmp_path: Path) -> None:
    log = ia.as_log(
        {
            "case_id": [1, 1],
            "activity": ["a", "b"],
            "ts": ["2024-01-01", "2024-01-01 00:00:00.5"],
            "ok": [True, None],
            "tags": [("x", "é"), None],
            "wait": np.array([1500, "NaT"], dtype="m8[ms]"),
            "tier": ["g", "g"],
        },
        case_attributes=["tier"],
    )
    write_csv(log, tmp_path / "log.tsv")
    assert (tmp_path / "log.tsv").read_text(encoding="utf-8").splitlines() == [
        "case_id\tactivity\tts\tok\ttags\twait\ttier",
        '1\ta\t2024-01-01T00:00:00.000\ttrue\t"[""x"", ""é""]"\t1.5\tg',
        "1\tb\t2024-01-01T00:00:00.500\t\t\t\tg",
    ]
    assert ia.read_csv(tmp_path / "log.tsv").n_events == 2
    write_csv(log, tmp_path / "log.csv.gz", case_attributes=False, encoding="utf-8-sig")
    assert "tier" not in ia.read_csv(tmp_path / "log.csv.gz")
    with pytest.raises(ia.SchemaError, match="cannot be written in ascii"):
        write_csv(ia.EventLog.from_traces([["접수"]]), tmp_path / "x.csv", encoding="ascii")
    write_csv(log.variants(), tmp_path / "variants.csv")
    assert (
        (tmp_path / "variants.csv").read_text(encoding="utf-8").startswith("variant,cases,share\n")
    )
    with pytest.raises(TypeError, match="EventLog or a Table"):
        write_csv([1], tmp_path / "x.csv")  # type: ignore[arg-type]


def test_empty_log(tmp_path: Path) -> None:
    empty = ia.EventLog.from_traces([], start="2024-01-01")
    write_csv(empty, tmp_path / "log.csv")
    for engine in ENGINES:
        assert_log_equal(read_csv(tmp_path / "log.csv", engine=engine), empty)  # type: ignore[arg-type]
