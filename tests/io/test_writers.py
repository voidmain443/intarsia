"""Writers as pipeline steps, object-centric logs, and what ``save`` keeps."""

from __future__ import annotations

import copy
import inspect
import io
import pickle
from pathlib import Path
from typing import Any

import pytest

import intarsia as ia
from intarsia.io import load, read, save, write
from intarsia.testing import assert_log_equal

pytest.importorskip("pyarrow")

LOG = ia.EventLog.from_text("abc*3, ac*2, b", start="2024-01-01")
NET = ia.PetriNet(["p"], ["t"], [("p", "t")], initial_marking=["p"])
TREE = ia.seq("a", ia.xor("b", "c"))
WRITERS: dict[str, tuple[Any, str]] = {
    "write_csv": (LOG, "x.csv"),
    "write_jsonl": (LOG, "x.jsonl"),
    "write_xes": (LOG, "x.xes"),
    "write_parquet": (LOG, "x.parquet"),
    "write_arrow": (LOG, "x.arrow"),
    "write_pnml": (NET, "x.pnml"),
    "write_ptml": (TREE, "x.ptml"),
    "write_bpmn": (ia.convert.to_bpmn(TREE), "x.bpmn"),
    "save": (TREE, "x.json"),
    "write": (LOG, "x.csv"),
}


def test_every_writer_is_covered_and_paired() -> None:
    names = {n for n in ia.io.__all__ if n.startswith("write") or n == "save"}
    assert names == set(WRITERS)
    pairs = {"load" if n == "save" else n.replace("write", "read") for n in names}
    assert pairs <= set(ia.io.__all__)
    others = {"read_columns", "read_log", "xes_header"}
    assert set(ia.io.__all__) == names | pairs | others


@pytest.mark.parametrize("name", WRITERS)
def test_all_forms_write_the_same_file(name: str, tmp_path: Path) -> None:
    writer = getattr(ia.io, name)
    subject, file = WRITERS[name]
    forms: list[Any] = [
        lambda p: writer(subject, p),
        lambda p: writer(subject, str(p)),
        lambda p: writer(subject, path=p),
        lambda p: subject | writer(p),
        lambda p: subject | writer(str(p)),
        lambda p: writer(path=p)(subject),
    ]
    contents = []
    for i, form in enumerate(forms):
        path = tmp_path / str(i) / file
        path.parent.mkdir()
        result = form(path)
        assert result is (None if i < 3 else subject)
        contents.append(path.read_bytes())
    assert len(set(contents)) == 1
    step = writer("a/b", **({} if name != "write_csv" else {"delimiter": ";"}))
    assert isinstance(step, ia.Piece)
    assert step.name == name
    assert step.params["path"] == "a/b"
    for twin in (pickle.loads(pickle.dumps(step)), copy.deepcopy(step)):
        assert twin == step
    assert pickle.loads(pickle.dumps(writer)) is writer
    assert writer.__doc__
    assert "path" in inspect.signature(writer).parameters


def test_in_a_pipeline(tmp_path: Path) -> None:
    flow = (
        ia.filters.top_variants(k=1)
        | write(path=tmp_path / "clean.parquet")
        | ia.write_csv(tmp_path / "clean.csv", delimiter=";")
        | ia.discover.dfg()
    )
    assert LOG | flow == ia.DFG.from_log(LOG | ia.filters.top_variants(k=1))
    assert read(tmp_path / "clean.parquet").n_cases == 3  # type: ignore[union-attr]
    assert flow.get_params()["write_csv.delimiter"] == ";"
    other = flow.with_params({"write_csv.path": tmp_path / "other.csv"})
    LOG | other
    assert (tmp_path / "other.csv").read_bytes() == (tmp_path / "clean.csv").read_bytes()
    kept = LOG | ia.filters.top_variants(k=1) | ia.write_csv(tmp_path / "end.csv")
    assert_log_equal(kept, ia.read_csv(tmp_path / "end.csv"))


def test_mistakes(tmp_path: Path) -> None:
    for call in (lambda: ia.write_csv(), lambda: ia.write_csv(LOG), lambda: LOG | ia.write_csv):
        with pytest.raises(ia.PieceError, match=r"needs a path.*write_csv\(subject, path\)"):
            call()  # type: ignore[no-untyped-call]
    with pytest.raises(ia.PieceError, match="needs a path, got int"):
        ia.write_csv(path=5)  # type: ignore[call-overload]
    with pytest.raises(ia.PieceError, match="Did you mean 'delimiter'"):
        ia.write_csv("x.csv", delimitr=";")
    with pytest.raises(ia.PieceError, match="works on EventLog or Table, but it was applied to"):
        ia.write_csv(tmp_path / "x.csv")(3)  # type: ignore[arg-type]
    with pytest.raises(ia.SchemaError, match="holds a ProcessTree"):
        LOG | write(tmp_path / "x.ptml")
    with pytest.raises(TypeError):
        ia.write_csv(LOG, "x.csv", "y")  # type: ignore[call-overload]


# ------------------------------------------------------------------ object-centric logs


@pytest.fixture(scope="module")
def ocel() -> Any:
    return ia.ocel.datasets.order_management(n_orders=5)


@pytest.mark.parametrize(
    "name",
    ["o.json", "o.json.gz", "o.jsonocel", "o.xml", "o.xmlocel", "o.xmlocel.gz", "o.sqlite", "o.db"],
)
def test_object_centric_logs(ocel: Any, tmp_path: Path, name: str) -> None:
    write(ocel, tmp_path / name)
    assert read(tmp_path / name) == ocel
    assert ia.ocel.read(tmp_path / name) == ocel
    with pytest.raises(ia.SchemaError, match=r"intarsia\.ocel\.flatten"):
        ia.as_log(tmp_path / name, case="order")


def test_object_centric_logs_and_save(ocel: Any, tmp_path: Path) -> None:
    save(ocel, tmp_path / "o.json")
    assert load(tmp_path / "o.json") == ocel
    assert ia.ocel.read_json(tmp_path / "o.json") == ocel  # the standard format
    assert write(tmp_path / "p.json")(ocel) is ocel
    with pytest.raises(TypeError, match="without indent"):
        save(ocel, tmp_path / "o.json", indent=2)
    with pytest.raises(TypeError, match="from a path"):
        load(io.BytesIO((tmp_path / "o.json").read_bytes()))
    with pytest.raises(ia.SchemaError, match="cannot hold an object-centric log"):
        write(ocel, tmp_path / "o.csv")
    with pytest.raises(ia.SchemaError, match="cannot hold an object of type EventLog"):
        write(LOG, tmp_path / "o.sqlite")
    with pytest.raises(ia.SchemaError, match="no single case"):
        ia.as_log(ocel)
    ia.write_xes(LOG, tmp_path / "events.xes")
    (tmp_path / "events.xes").rename(tmp_path / "events.xml")
    with pytest.raises(ia.ParseError, match="read_xes"):
        read(tmp_path / "events.xml")


# ------------------------------------------------------------------ everything save() knows


def test_save_keeps_bpmn_and_object_centric_graphs(ocel: Any, tmp_path: Path) -> None:
    for model in (ia.convert.to_bpmn(TREE), ia.ocel.discover_ocdfg(ocel)):
        for name in ("m.json", "m.json.gz"):
            save(model, tmp_path / name)
            back = load(tmp_path / name)
            assert type(back) is type(model)
            assert back.to_dict() == model.to_dict()
            write(model, tmp_path / name)
            assert read(tmp_path / name).to_dict() == model.to_dict()  # type: ignore[union-attr]


def test_save_keeps_units_and_meta_of_tables(tmp_path: Path) -> None:
    table = ia.Table(
        {"wait": [1.5, 2.0]}, units={"wait": "seconds"}, meta={"arms": ("a", "b"), "x": {"y": (1,)}}
    )
    save(table, tmp_path / "t.json")
    back = load(tmp_path / "t.json")
    assert isinstance(back, ia.Table)
    assert back == table
    assert dict(back.units) == {"wait": "seconds"}
    assert back.meta["arms"] == ("a", "b")
    assert back.meta["x"]["y"] == (1,)


def test_save_refuses_other_objects(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="object of type int"):
        save(3, tmp_path / "x.json")  # type: ignore[call-overload]
