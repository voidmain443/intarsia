"""JSON Lines, Parquet, Arrow, JSON and the dispatching functions."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

import intarsia as ia
from intarsia.io import (
    load,
    read,
    read_arrow,
    read_jsonl,
    read_parquet,
    save,
    write,
    write_arrow,
    write_jsonl,
    write_parquet,
)
from intarsia.testing import assert_log_equal, assert_table_equal
from intarsia.testing import strategies as ist

from .conftest import petri_nets, rich_logs

pa = pytest.importorskip("pyarrow")
pl = pytest.importorskip("polars")

ROLES: dict[str, Any] = {
    "case": "case",
    "activity": "what, exactly?",
    "timestamp": "when",
    "resource": "who",
    "case_attributes": ["티어"],
}

# ------------------------------------------------------------------ JSON Lines


@given(rich_logs())
def test_jsonl_round_trip(tmp_path_factory: Any, log: ia.EventLog) -> None:
    path = tmp_path_factory.getbasetemp() / "log.jsonl"
    write_jsonl(log, path)
    back = read_jsonl(path, engine="python", **ROLES)
    assert_log_equal(read_jsonl(path, engine="pyarrow", **ROLES), back)
    for name in log.columns:
        if back[name].dtype.kind == log[name].dtype.kind:
            assert np.array_equal(back[name], log[name], equal_nan=log[name].dtype.kind in "fM")
        else:
            assert all(v is None for v in back[name].tolist())


VALUES = st.one_of(
    st.none(),
    st.integers(-(2**70), 2**70),
    st.floats(),
    st.booleans(),
    st.sampled_from(["", "x", "2024-01-01", "2024-01-01 10:00:00", "2024-01-01T10", "1", "한"]),
    st.lists(st.integers(), max_size=2),
    st.dictionaries(st.sampled_from("ab"), st.integers(0, 3)),
)


@given(st.lists(st.dictionaries(st.sampled_from(["x", "y"]), VALUES), min_size=1, max_size=5))
@example([{"x": 2**63}])
@example([{"x": 2**63 + 1}, {"x": 1.5}])
@example([{"x": 2**64}, {"x": None}])
def test_jsonl_engines_agree(rows: list[dict[str, Any]]) -> None:
    lines = [json.dumps({"case_id": 1, "activity": "a", **row}) for row in rows]
    data = "\n".join(lines).encode()
    slow = read_jsonl(io.BytesIO(data), engine="python")
    assert_log_equal(read_jsonl(io.BytesIO(data), engine="pyarrow"), slow)


def test_jsonl_layouts() -> None:
    want = ia.EventLog.from_traces([["a", "b"]], case_ids=["c"])
    one, two = '{"case_id": "c", "activity": "a"}', '{"case_id": "c", "activity": "b"}'
    for text in (
        f"{one}\n{two}\n",
        f"\n{one}\r\n\r\n{two}",
        f"[{one}, {two}]",
        f"\ufeff{one}\n{two}",
    ):
        assert_log_equal(read_jsonl(io.BytesIO(text.encode())), want)
    tricky = one.replace('"a"', '"a\u2028b"')
    assert read_jsonl(io.BytesIO(tricky.encode())).activities == ("a\u2028b",)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "is empty"),
        ('{"case_id": 1}\n{"case_id": ', "is not JSON"),
        ("[1, 2]", "expected an object"),
        ("[1, 2", "not valid JSON"),
        ('{"case_id": 1}, {"case_id": 2}\n', "is not JSON"),
    ],
)
def test_malformed_jsonl(text: str, message: str) -> None:
    for engine in ("python", "pyarrow"):
        with pytest.raises(ia.ParseError, match=message):
            read_jsonl(io.BytesIO(text.encode()), engine=engine)  # type: ignore[arg-type]


def test_large_jsonl(tmp_path: Path) -> None:
    log = ia.EventLog.from_variants({("a", "b", "c"): 10_000}, start="2024-01-01")
    write_jsonl(log, tmp_path / "log.jsonl.gz")
    assert_log_equal(read_jsonl(tmp_path / "log.jsonl.gz"), log)
    with pytest.raises(ValueError, match="engine"):
        read_jsonl(tmp_path / "log.jsonl.gz", engine="x")  # type: ignore[arg-type]
    write_jsonl(log.variants(), tmp_path / "v.jsonl")
    row = json.loads((tmp_path / "v.jsonl").read_text(encoding="utf-8"))
    assert row["variant"] == ["a", "b", "c"]
    with pytest.raises(TypeError):
        write_jsonl(1, tmp_path / "v.jsonl")  # type: ignore[arg-type]


# ------------------------------------------------------------------ Parquet, Arrow


@given(rich_logs())
def test_parquet_round_trip(tmp_path_factory: Any, log: ia.EventLog) -> None:
    folder = tmp_path_factory.getbasetemp()
    for writer in ("pyarrow", "polars"):
        write_parquet(log, folder / "log.parquet", engine=writer)  # type: ignore[arg-type]
        for reader in ("pyarrow", "polars"):
            assert_log_equal(read_parquet(folder / "log.parquet", engine=reader), log)  # type: ignore[arg-type]


@given(rich_logs())
def test_arrow_round_trip(tmp_path_factory: Any, log: ia.EventLog) -> None:
    path = tmp_path_factory.getbasetemp() / "log.arrow"
    write_arrow(log, path)
    assert_log_equal(read_arrow(path), log)
    assert_log_equal(read_arrow(path, engine="polars", **ROLES), log)
    write_arrow(log, path, engine="polars")
    assert_log_equal(read_arrow(path, **ROLES), log)


def test_arrow_stream_and_foreign_parquet(tmp_path: Path) -> None:
    table = pa.table({"session_id": ["s", "s"], "event": ["a", "b"], "ts": [1, 2]})
    with pa.ipc.new_stream(tmp_path / "s.arrow", table.schema) as writer:
        writer.write_table(table)
    for engine in ("pyarrow", "polars"):
        assert read_arrow(tmp_path / "s.arrow", unit="s", engine=engine).n_events == 2  # type: ignore[arg-type]
    pa.parquet = pytest.importorskip("pyarrow.parquet")
    pa.parquet.write_table(table, tmp_path / "f.parquet")
    assert read_parquet(tmp_path / "f.parquet", timestamp=None).to_traces() == [("a", "b")]
    with pytest.raises(ia.SchemaError, match="unit='s'"):
        read_parquet(tmp_path / "f.parquet")


def test_damaged_binary_files(tmp_path: Path) -> None:
    path = tmp_path / "bad.parquet"
    path.write_bytes(b"this is not parquet at all")
    for engine in ("pyarrow", "polars"):
        with pytest.raises(ia.ParseError, match="not a readable parquet"):
            read_parquet(path, engine=engine)  # type: ignore[arg-type]
        with pytest.raises(ia.ParseError, match="not a readable arrow"):
            read_arrow(path, engine=engine)  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        read_parquet(tmp_path / "nope.parquet")
    with pytest.raises(ValueError, match="engine"):
        read_parquet(path, engine="x")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="EventLog or a Table"):
        write_parquet(3, path)  # type: ignore[arg-type]


def test_parquet_needs_a_library() -> None:
    code = (
        "import sys\nsys.modules['pyarrow'] = sys.modules['polars'] = None\n"
        "import intarsia as ia\n"
        "try: ia.read_parquet('x.parquet')\n"
        "except ia.OptionalDependencyError as e: assert 'intarsia[arrow]' in str(e)\n"
        "else: raise SystemExit('no error')\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# ------------------------------------------------------------------ JSON


def test_json_round_trip_of_every_model(tmp_path: Path) -> None:
    log = ia.datasets.request_handling()
    dfg = ia.DFG.from_log(log)
    heuristics = ia.HeuristicsNet.from_dict(
        {
            "edges": [["a", "b", 3, 0.75]],
            "activity_counts": {"a": 3, "b": 3},
            "start_activities": {"a": 3},
            "end_activities": {"b": 3},
        }
    )
    table = ia.Table(
        {
            "variant": [("a", "b"), ("c",)],
            "n": [1, 2],
            "share": [0.5, np.nan],
            "at": np.array(["2024-01-01", "NaT"], dtype="M8[ns]"),
            "wait": np.array([5, "NaT"], dtype="m8[ns]"),
            "ok": [True, False],
            "label": ["한글", "x"],
        }
    )
    for obj in (dfg, heuristics, ia.seq("a", ia.loop("b"), ia.tau()), log):
        for name in ("o.json", "o.json.gz"):
            save(obj, tmp_path / name, indent=2)
            assert load(tmp_path / name) == obj
            assert type(load(tmp_path / name)) is type(obj)
    save(table, tmp_path / "t.json")
    back = load(tmp_path / "t.json")
    assert isinstance(back, ia.Table)
    assert_table_equal(back, table)
    assert [back[c].dtype for c in back.columns] == [table[c].dtype for c in table.columns]


@given(rich_logs())
def test_json_round_trip_of_logs(tmp_path_factory: Any, log: ia.EventLog) -> None:
    path = tmp_path_factory.getbasetemp() / "log.json"
    save(log, path)
    assert_log_equal(load(path), log)  # type: ignore[arg-type]


@given(petri_nets(), ist.process_trees())
def test_json_round_trip_of_nets_and_trees(
    tmp_path_factory: Any, net: ia.PetriNet, tree: ia.ProcessTree
) -> None:
    path = tmp_path_factory.getbasetemp() / "model.json"
    for model in (net, tree):
        save(model, path)
        assert load(path) == model


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{", "not valid JSON"),
        ("[]", "not written by"),
        ('{"type": "DFG"}', "not written by"),
        ('{"format": "intarsia", "type": "Future", "data": {}}', "newer version"),
        ('{"format": "intarsia", "type": "DFG", "data": {"edges": [1]}}', "damaged DFG"),
        ('{"format": "intarsia", "type": "ProcessTree", "data": {}}', "damaged ProcessTree"),
        ('{"format": "intarsia", "type": "Table", "data": null}', "damaged Table"),
    ],
)
def test_malformed_json(tmp_path: Path, text: str, message: str) -> None:
    (tmp_path / "x.json").write_text(text, encoding="utf-8")
    with pytest.raises(ia.ParseError, match=message):
        load(tmp_path / "x.json")
    with pytest.raises(TypeError, match="stores models"):
        save(3, tmp_path / "y.json")  # type: ignore[arg-type]


# ------------------------------------------------------------------ read, write


@pytest.mark.parametrize(
    "name",
    ["l.xes", "l.xes.gz", "L.CSV", "l.tsv.gz", "l.txt", "l.jsonl", "l.ndjson.gz", "l.parquet", "l.pq",
     "l.arrow", "l.feather", "l.ipc", "l.json", "l.json.gz"],
)  # fmt: skip
def test_dispatch_for_logs(tmp_path: Path, name: str) -> None:
    log = ia.EventLog.from_text("abc*2, ac", start="2024-01-01")
    write(log, tmp_path / name)
    assert_log_equal(read(tmp_path / name), log)  # type: ignore[arg-type]
    assert_log_equal(ia.as_log(str(tmp_path / name)), log)


def test_dispatch_for_models(tmp_path: Path) -> None:
    net = ia.PetriNet(["p"], ["t"], [("p", "t")], initial_marking=["p"])
    tree = ia.seq("a", "b")
    for obj, name in ((net, "n.pnml"), (net, "n.json"), (tree, "t.ptml"), (tree, "t.json.gz")):
        write(obj, tmp_path / name)
        assert read(tmp_path / name) == obj
    with pytest.raises(ia.SchemaError, match=r"\.pnml file holds a PetriNet, not a ProcessTree"):
        write(tree, tmp_path / "t.pnml")
    with pytest.raises(ia.SchemaError, match="holds a PetriNet, not an event log"):
        ia.as_log(tmp_path / "n.pnml")
    with pytest.raises(TypeError, match="unexpected options"):
        read(tmp_path / "n.json", case="x")
    with pytest.raises(ia.SchemaError, match="extension"):
        read(tmp_path / "x.docx")
    with pytest.raises(TypeError, match="expected a path"):
        read(io.BytesIO())  # type: ignore[arg-type]
    write(ia.EventLog.from_text("a"), tmp_path / "l.xes")
    with pytest.raises(ia.SchemaError, match="its trace"):
        ia.as_log(tmp_path / "l.xes", case="x")


def test_foreign_json_is_event_data(tmp_path: Path) -> None:
    (tmp_path / "e.json").write_text(
        '[{"order": 1, "step": "a"}, {"order": 1, "step": "b"}]', encoding="utf-8"
    )
    log = read(tmp_path / "e.json", case="order", activity="step")
    assert isinstance(log, ia.EventLog)
    assert log.to_traces() == [("a", "b")]


def test_object_columns_survive_filtering_and_storage(tmp_path: Path) -> None:
    log = ia.as_log(
        {
            "case_id": [1, 1, 2],
            "activity": ["a", "b", "a"],
            "who": ["x", None, "y"],
            "ok": [True, None, False],
        }
    ).filter_events([True, False, True])
    assert log["who"].dtype == object  # although no value is missing any more
    for name in ("l.xes", "l.parquet", "l.arrow", "l.json"):
        write(log, tmp_path / name)
        assert_log_equal(read(tmp_path / name), log)  # type: ignore[arg-type]
    assert_log_equal(ia.as_log(log.to_arrow()), log)


# ------------------------------------------------------------------ exact integers

BIG = (2**63 - 1, 2**63, 2**64 - 1, 2**53 + 1)


def test_large_files_keep_large_integers() -> None:
    # Above 1 MB pyarrow splits the file, and pyarrow reads integers beyond int64 as floats.
    first = 2**63 + 1
    lines = "".join(
        json.dumps({"case_id": "c", "activity": "a", "ref": first + i, "pad": "x" * 60}) + "\n"
        for i in range(12_000)
    ).encode()
    assert len(lines) > 1 << 20
    back = read_jsonl(io.BytesIO(lines))
    assert back["ref"].tolist() == [first + i for i in range(12_000)]


@pytest.mark.parametrize("name", ["l.xes", "l.csv", "l.jsonl", "l.parquet", "l.arrow", "l.json"])
@pytest.mark.parametrize("engine", ["pyarrow", "polars"])
def test_large_integers_in_every_format(tmp_path: Path, name: str, engine: str) -> None:
    values = np.array(BIG, dtype=np.uint64)
    log = ia.as_log({"case_id": ["c"] * 4, "activity": list("abcd"), "ref": values})
    options = {"engine": engine} if name in ("l.parquet", "l.arrow") else {}
    write(log, tmp_path / name, **options)
    back = read(tmp_path / name, **options)["ref"].tolist()  # type: ignore[index]
    assert [int(v) for v in back] == list(BIG)  # a CSV file has no type beyond int64: text


def test_large_integers_next_to_fractions() -> None:
    rows = [{"case_id": 1, "activity": "a", "x": v} for v in (2**63 + 1, 2**63 + 2, 1.5, None)]
    text = "\n".join(map(json.dumps, rows)).encode()
    for engine in ("python", "pyarrow"):
        log = read_jsonl(io.BytesIO(text), engine=engine)  # type: ignore[arg-type]
        assert log["x"].tolist() == [2**63 + 1, 2**63 + 2, 1.5, None]


@pytest.mark.parametrize("deep", ["[" * 200_000, '{"a":' * 200_000, "[" * 1_500_000])
def test_bottomless_json(tmp_path: Path, deep: str) -> None:
    path = tmp_path / "deep.json"
    path.write_text(deep, encoding="utf-8")
    for reader in (read_jsonl, load, ia.as_log):
        with pytest.raises(ia.ParseError, match=r"deep\.json"):
            reader(path)  # type: ignore[operator]


@pytest.mark.parametrize("name", ["l.xes", "l.csv", "l.jsonl", "l.parquet", "l.arrow", "l.json"])
@pytest.mark.parametrize(
    "ids",
    [[2**63 - 1, 2**63, 2**64 - 1], [2**63 - 1], [2**63], [2**64 - 1], [-1, 2**63], [2**63, 2**64]],
)
def test_large_case_ids_in_every_format(tmp_path: Path, name: str, ids: list[int]) -> None:
    log = ia.EventLog.from_columns({"case_id": ids, "activity": ["a"] * len(ids)})
    assert sorted(int(v) for v in log.case_ids) == ids
    write(log, tmp_path / name)
    assert_log_equal(read(tmp_path / name), log)  # type: ignore[arg-type]
    assert_log_equal(ia.as_log(log.to_records()), log)
    for frame in (log.to_pandas(), log.to_polars(), log.to_arrow()):
        assert_log_equal(ia.as_log(frame), log)


def test_masked_columns_are_written_as_gaps(tmp_path: Path) -> None:
    gap = [False, True]
    log = ia.EventLog.from_columns(
        {
            "case_id": [1, 1],
            "activity": ["a", "b"],
            "cost": np.ma.array([1.5, 2.5], mask=gap),
            "team": np.ma.array(["x", "y"], mask=gap),
            "ref": np.ma.array([2**60 + 1, 7], mask=gap),
        }
    )
    write(log, tmp_path / "l.csv")
    assert (tmp_path / "l.csv").read_text(encoding="utf-8").splitlines() == [
        "case_id,activity,cost,team,ref",
        "1,a,1.5,x,1152921504606846977",
        "1,b,,,",
    ]
    write(log, tmp_path / "l.jsonl")
    rows = [
        json.loads(line) for line in (tmp_path / "l.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert rows == [
        {"case_id": 1, "activity": "a", "cost": 1.5, "team": "x", "ref": 2**60 + 1},
        {"case_id": 1, "activity": "b", "cost": None, "team": None, "ref": None},
    ]
