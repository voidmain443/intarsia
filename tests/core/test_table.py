"""Table: the immutable result container."""

from __future__ import annotations

import csv
import io
import json
import pickle
from pathlib import Path

import numpy as np
import pytest

import intarsia as ia
from intarsia.core import as_column


@pytest.fixture
def table() -> ia.Table:
    return ia.Table(
        {
            "variant": [("a", "b"), ("a", "c"), ("a",)],
            "count": [3, 1, 2],
            "share": [0.5, 1 / 6, 1 / 3],
            "when": np.array(["2024-01-01", "2024-01-02", "NaT"], dtype="datetime64[ns]"),
        }
    )


def test_as_column() -> None:
    assert as_column([("a", "b"), ("c", "d")]).shape == (2,)
    assert as_column([("a", "b"), ("c", "d")]).dtype == object
    assert as_column([1, 2]).dtype.kind == "i"
    assert as_column([1, 2.5]).dtype.kind == "f"
    assert as_column(["a", "bc"]).dtype.kind == "U"
    assert as_column(["a", None]).dtype == object
    assert as_column([1, "a"]).tolist() == [1, "a"]
    assert as_column([]).shape == (0,)
    assert as_column(x for x in "ab").tolist() == ["a", "b"]
    assert as_column(np.array([b"a"])).tolist() == ["a"]
    assert as_column([[1, 2], [3]]).tolist() == [[1, 2], [3]]
    for bad in ("abc", 5, np.zeros((2, 2))):
        with pytest.raises(ia.SchemaError):
            as_column(bad)  # type: ignore[arg-type]


def test_basics(table: ia.Table) -> None:
    assert table.columns == ("variant", "count", "share", "when")
    assert (table.n_rows, table.n_columns, table.shape, len(table)) == (3, 4, (3, 4), 3)
    assert list(table) == list(table.columns)
    assert "count" in table
    assert "nope" not in table
    assert table["count"].tolist() == [3, 1, 2]
    assert table["variant"][0] == ("a", "b")
    assert table.row(-1)["count"] == 2
    assert next(table.rows()) == {
        "variant": ("a", "b"),
        "count": 3,
        "share": 0.5,
        "when": np.datetime64("2024-01-01", "ns"),
    }
    with pytest.raises(ia.ColumnNotFoundError, match=r"no column 'nope'.*variant"):
        table["nope"]
    with pytest.raises(KeyError):
        table["nope"]
    with pytest.raises(IndexError):
        table.row(3)


def test_columns_are_read_only_and_detached(table: ia.Table) -> None:
    with pytest.raises(ValueError, match="read-only"):
        table["count"][0] = 99
    source = np.array([1, 2, 3])
    t = ia.Table({"x": source})
    assert source.flags.writeable  # the caller's array is not frozen
    with pytest.raises(ValueError, match="read-only"):
        t["x"][0] = 5


def test_construction_errors() -> None:
    with pytest.raises(ia.SchemaError, match="same length"):
        ia.Table({"a": [1, 2], "b": [1]})
    with pytest.raises(ia.SchemaError, match="names must be str"):
        ia.Table({1: [1]})  # type: ignore[dict-item]
    empty = ia.Table()
    assert (empty.n_rows, empty.columns, repr(empty)) == (0, (), "Table(empty)")
    assert ia.Table({"a": []}).shape == (0, 1)


def test_from_records() -> None:
    t = ia.Table.from_records([{"a": 1, "b": "x"}, {"a": 2, "c": 1.5}])
    assert t.columns == ("a", "b", "c")
    assert t["b"].tolist() == ["x", None]
    assert ia.Table.from_records([(1, "x"), (2, "y")], columns=["a", "b"]).to_dict() == {
        "a": [1, 2],
        "b": ["x", "y"],
    }
    assert ia.Table.from_records([]).shape == (0, 0)
    assert ia.Table.from_records([], columns=["a"]).shape == (0, 1)
    with pytest.raises(ia.SchemaError, match="columns="):
        ia.Table.from_records([(1, 2)])
    with pytest.raises(ia.SchemaError, match="does not have 2 values"):
        ia.Table.from_records([(1,)], columns=["a", "b"])
    assert ia.Table.from_records(t.to_records()).equals(t)


def test_transformations_return_new_tables(table: ia.Table) -> None:
    assert table.select("count", "variant").columns == ("count", "variant")
    assert table.drop("when").columns == ("variant", "count", "share")
    assert table.rename({"count": "n"}).columns == ("variant", "n", "share", "when")
    assert table.head(2)["count"].tolist() == [3, 1]
    assert table.head(0).n_rows == 0
    assert table.head(99).n_rows == 3
    assert table.tail(1)["count"].tolist() == [2]
    assert table.take([2, 0])["count"].tolist() == [2, 3]
    assert table.filter(table["count"] > 1)["count"].tolist() == [3, 2]
    added = table.with_column("double", table["count"] * 2)
    assert added.columns[-1] == "double"
    assert "double" not in table
    assert table.with_column("count", [0, 0, 0])["count"].tolist() == [0, 0, 0]
    assert table.columns == ("variant", "count", "share", "when")
    with pytest.raises(ia.SchemaError, match="3 rows"):
        table.with_column("x", [1])
    with pytest.raises(ia.SchemaError, match="boolean"):
        table.filter([0, 1, 2])
    with pytest.raises(ia.SchemaError, match="duplicate"):
        table.rename({"count": "share"})
    for call in (
        lambda: table.select("zz"),
        lambda: table.drop("zz"),
        lambda: table.rename({"zz": "a"}),
    ):
        with pytest.raises(ia.ColumnNotFoundError):
            call()


def test_sort(table: ia.Table) -> None:
    assert table.sort("count")["count"].tolist() == [1, 2, 3]
    assert table.sort("count", descending=True)["count"].tolist() == [3, 2, 1]
    assert table.sort("variant")["variant"].tolist() == [("a",), ("a", "b"), ("a", "c")]
    t = ia.Table({"k": ["b", "a", "b", "a"], "v": [1, 2, 3, 4], "o": [None, "x", None, "y"]})
    assert t.sort(["k", "v"], descending=[False, True])["v"].tolist() == [4, 2, 3, 1]
    assert t.sort("k")["v"].tolist() == [2, 4, 1, 3]  # stable
    assert t.sort("k", descending=True)["v"].tolist() == [1, 3, 2, 4]  # stable too
    assert t.sort("o")["o"].tolist() == [None, None, "x", "y"]
    with pytest.raises(ia.SchemaError, match="one flag per sort key"):
        t.sort(["k", "v"], descending=[True])


def test_equals_and_eq(table: ia.Table) -> None:
    same = ia.Table(table.to_dict() | {"when": table["when"]})
    assert table.equals(same)
    assert table == same
    assert table != table.head(2)
    assert table != table.rename({"count": "n"})
    assert not table.equals("nope")
    assert (table == 1) is False
    a, b = ia.Table({"x": [1.0, np.nan]}), ia.Table({"x": [1.0 + 1e-12, np.nan]})
    assert not a.equals(b)
    assert a.equals(b, rtol=1e-9)
    assert ia.Table({"x": [1]}).equals(ia.Table({"x": [1.0]}))
    assert not ia.Table({"x": ["1"]}).equals(ia.Table({"x": [1]}))
    with pytest.raises(TypeError):
        hash(table)


def test_exports(table: ia.Table, tmp_path: Path) -> None:
    assert table.to_dict()["count"] == [3, 1, 2]
    assert isinstance(table.to_dict()["count"][0], int)
    assert table.to_records()[1]["variant"] == ("a", "c")
    text = table.to_csv()
    assert text is not None
    rows = list(csv.DictReader(io.StringIO(text)))
    assert json.loads(rows[0]["variant"]) == ["a", "b"]
    assert rows[0]["when"].startswith("2024-01-01")
    assert rows[2]["when"] == ""
    path = tmp_path / "t.csv"
    assert table.to_csv(path) is None
    assert path.read_text(encoding="utf-8") == text
    md = table.to_markdown().splitlines()
    assert md[0].startswith("| variant")
    assert md[1].startswith("|:--")
    assert md[1].split("|")[2].endswith(":")  # numeric column right-aligned
    assert len(md) == 5
    assert pickle.loads(pickle.dumps(table)) == table
    with pytest.raises(ValueError, match="read-only"):
        pickle.loads(pickle.dumps(table))["count"][0] = 1


def test_to_pandas_polars_arrow(table: ia.Table) -> None:
    for module in ("pandas", "polars", "pyarrow"):
        pytest.importorskip(module)
    df = table.to_pandas()
    assert list(df.columns) == list(table.columns)
    assert df["count"].tolist() == [3, 1, 2]
    assert df["variant"][0] == ("a", "b")
    df.loc[0, "count"] = 100  # the copy is writable and detached
    assert table["count"][0] == 3
    pl_df = table.to_polars()
    assert pl_df.columns == list(table.columns)
    assert pl_df["variant"].to_list()[0] == ["a", "b"]
    assert pl_df["count"].to_list() == [3, 1, 2]
    arrow = table.to_arrow()
    assert arrow.column_names == list(table.columns)
    assert arrow["variant"].to_pylist()[1] == ["a", "c"]
    assert arrow["share"].to_pylist()[0] == 0.5


def test_repr_alignment(table: ia.Table) -> None:
    lines = repr(table).splitlines()
    assert lines[0].split() == ["variant", "count", "share", "when"]
    assert lines[1].startswith("⟨a, b⟩")
    assert lines[-1] == "[3 rows × 4 columns]"
    assert repr(ia.Table({"x": [1]})).endswith("[1 row × 1 column]")
    count_end = lines[0].index("count") + len("count")
    assert all(line[:count_end].rstrip()[-1].isdigit() for line in lines[1:-1])  # right-aligned


def test_repr_alignment_with_wide_characters() -> None:
    from intarsia.core import display_width

    t = ia.Table(
        {"활동": ["주문 접수", "결제", "a"], "건수": [3, 10, 200], "메모": ["확인", "x", "日本語"]}
    )
    lines = repr(t).splitlines()[:-1]
    # the right edge of the numeric column is at the same terminal cell on every line
    edges = set()
    for line, cell in zip(lines, ["건수", "3", "10", "200"], strict=True):
        edges.add(display_width(line[: line.index(cell) + len(cell)]))
    assert len(edges) == 1
    starts = {
        display_width(line[: line.index(cell)])
        for line, cell in zip(lines, ["메모", "확인", "x", "日本語"], strict=True)
    }
    assert len(starts) == 1
    md = t.to_markdown().splitlines()
    assert len({display_width(line) for line in md}) == 1


def test_repr_truncates_long_tables_and_cells() -> None:
    t = ia.Table({"i": np.arange(1000), "s": ["x" * 200] * 1000})
    lines = repr(t).splitlines()
    assert len(lines) == 1 + 21 + 1
    assert "…" in lines[11]
    assert lines[-1] == "[1,000 rows × 2 columns]"
    assert max(map(len, lines)) < 100
    html = t._repr_html_()
    assert html.count("<tr>") == 1 + 21
    assert "1,000 rows" in html
    assert "&lt;b&gt;" in ia.Table({"h": ["<b>"]})._repr_html_()


# ---------------------------------------------------------------------- units


@pytest.fixture
def timed() -> ia.Table:
    return ia.Table(
        {
            "activity": ["결제", "ship", "close"],
            "mean_duration": [183600.0, 45.0, float("nan")],
            "share": [0.75, 0.2496, 0.0004],
            "cases": [12500, 3, 0],
            "cost": [3.5, 1200.0, 0.0],
            "plain": [1.5, 2.5, 3.5],
        },
        units={"mean_duration": "seconds", "share": "share", "cases": "count", "cost": "EUR"},
    )


def test_tables_without_units_print_exactly_as_before(table: ia.Table) -> None:
    assert dict(table.units) == {}
    assert table.to_text() == repr(table) == str(table)
    assert table.to_text(raw=True) == repr(table)
    assert table.to_markdown(raw=True) == table.to_markdown()
    assert repr(table).splitlines()[0].split() == ["variant", "count", "share", "when"]
    assert "0.166667" in repr(table)  # a column merely *named* share is not a share
    assert 'title="' not in table._repr_html_()
    assert pickle.dumps(table) == pickle.dumps(
        ia.Table(table.to_dict()).with_column("when", table["when"]).select(*table.columns)
    )
    assert isinstance(
        table.__getstate__(), dict
    )  # the pickle format of unit-less tables is unchanged


def test_units_are_set_at_construction_and_read_only(timed: ia.Table) -> None:
    assert dict(timed.units) == {
        "mean_duration": "seconds",
        "share": "share",
        "cases": "count",
        "cost": "EUR",
    }
    assert list(timed.units) == ["mean_duration", "share", "cases", "cost"]  # column order
    assert timed.unit("mean_duration") == "seconds"
    assert timed.unit("plain") is None
    with pytest.raises(TypeError):
        timed.units["plain"] = "x"  # type: ignore[index]
    with pytest.raises(ia.ColumnNotFoundError, match="no column 'nope'"):
        timed.unit("nope")
    assert (ia.core.SECONDS, ia.core.SHARE, ia.core.COUNT) == ("seconds", "share", "count")
    source = {"x": "seconds"}
    made = ia.Table({"x": [1.0]}, units=source)
    source["x"] = "share"
    assert made.unit("x") == "seconds"
    assert ia.Table.from_records([{"x": 60.0}], units={"x": "seconds"}).unit("x") == "seconds"
    assert (
        ia.Table.from_records([(60.0,)], columns=["x"], units={"x": "seconds"}).unit("x")
        == "seconds"
    )


def test_units_are_validated() -> None:
    with pytest.raises(
        ia.ColumnNotFoundError, match="units name the column 'y', which is not in this table"
    ):
        ia.Table({"x": [1]}, units={"y": "seconds"})
    for bad in ("", "  ", 3, None):
        with pytest.raises(ia.SchemaError, match="must be a non-empty str such as 'seconds'"):
            ia.Table({"x": [1]}, units={"x": bad})  # type: ignore[dict-item]
    with pytest.raises(ia.SchemaError, match="units must be a mapping"):
        ia.Table({"x": [1]}, units=["seconds"])  # type: ignore[arg-type]
    with pytest.raises(ia.ColumnNotFoundError):
        ia.Table({"x": [1]}).with_units(y="seconds")
    with pytest.raises(ia.SchemaError, match="non-empty str"):
        ia.Table({"x": [1]}).with_units(x="")
    with pytest.raises(ia.SchemaError, match="non-empty str"):
        ia.Table({"x": [1]}).with_column("y", [2], unit="")


def test_with_units_and_without_units(timed: ia.Table) -> None:
    plain = timed.without_units()
    assert dict(plain.units) == {}
    assert plain == timed
    assert dict(timed.units)  # the original is untouched
    assert dict(timed.without_units("cost", "share").units) == {
        "mean_duration": "seconds",
        "cases": "count",
    }
    again = plain.with_units({"mean_duration": "seconds"}, share="share")
    assert dict(again.units) == {"mean_duration": "seconds", "share": "share"}
    assert dict(again.with_units(share=None, cases="count").units) == {
        "mean_duration": "seconds",
        "cases": "count",
    }
    assert dict(again.with_units().units) == dict(again.units)
    assert dict(again.with_units({"share": None}).with_units(share=None).units) == {
        "mean_duration": "seconds"
    }
    assert again.with_units(share="cases/day").unit("share") == "cases/day"
    assert again["mean_duration"] is timed["mean_duration"]  # no copies
    with pytest.raises(ia.ColumnNotFoundError):
        timed.without_units("nope")


def test_units_follow_their_columns(timed: ia.Table) -> None:
    full = dict(timed.units)
    assert dict(timed.select("share", "activity", "mean_duration").units) == {
        "share": "share",
        "mean_duration": "seconds",
    }
    assert dict(timed.select("activity", "plain").units) == {}
    assert dict(timed.drop("share", "cost").units) == {"mean_duration": "seconds", "cases": "count"}
    renamed = timed.rename({"mean_duration": "wait", "plain": "p"})
    assert dict(renamed.units) == {
        "wait": "seconds",
        "share": "share",
        "cases": "count",
        "cost": "EUR",
    }
    for derived in (
        timed.sort("share"),
        timed.sort(["cases", "share"], descending=True),
        timed.filter(timed["cases"] > 0),
        timed.take([2, 0]),
        timed.head(2),
        timed.tail(1),
        timed.head(0),
    ):
        assert dict(derived.units) == full
    added = timed.with_column("p90", [1.0, 2.0, 3.0], unit="seconds")
    assert added.unit("p90") == "seconds"
    assert added.unit("share") == "share"
    assert timed.with_column("extra", [1, 2, 3]).unit("extra") is None
    replaced = timed.with_column("share", timed["share"] * 100)
    assert replaced.unit("share") is None  # new values may mean something else
    assert replaced.unit("mean_duration") == "seconds"
    assert timed.with_column("share", timed["share"], unit="share").unit("share") == "share"


def test_units_are_not_part_of_equality(timed: ia.Table) -> None:
    from intarsia.testing import assert_table_equal

    plain = timed.without_units()
    assert timed == plain
    assert timed.equals(plain)
    assert not timed.equals(plain, check_units=True)
    assert timed.equals(plain.with_units(timed.units), check_units=True)
    assert not timed.equals(timed.with_units(cost="USD"), check_units=True)
    assert_table_equal(timed, plain)
    assert_table_equal(timed, plain.with_units(timed.units), check_units=True)
    with pytest.raises(AssertionError, match=r"tables differ: units \{.*'cost': 'EUR'\} vs \{\}"):
        assert_table_equal(timed, plain, check_units=True)


def test_units_drive_the_display(timed: ia.Table) -> None:
    assert repr(timed).splitlines() == [
        "activity  mean_duration  share   cases  cost [EUR]  plain",
        "결제              2d 3h  75.0%  12,500         3.5    1.5",
        "ship                45s  25.0%       3        1200    2.5",
        "close                 –  <0.1%       0           0    3.5",
        "[3 rows × 6 columns]",
    ]
    assert str(timed) == repr(timed) == timed.to_text()
    assert timed.to_text(raw=True).splitlines() == [
        "activity  mean_duration [seconds]  share [share]  cases [count]  cost [EUR]  plain",
        "결제                       183600           0.75          12500         3.5    1.5",
        "ship                           45         0.2496              3        1200    2.5",
        "close                         nan         0.0004              0           0    3.5",
        "[3 rows × 6 columns]",
    ]
    assert [line.split() for line in repr(timed.without_units()).splitlines()[1:]] == [
        line.split() for line in timed.to_text(raw=True).splitlines()[1:]
    ]  # the same raw values; only the header (and with it the column widths) differs
    widths = {ia.core.display_width(line) for line in repr(timed).splitlines()[:-1]}
    assert len(widths) == 1  # aligned, wide characters included


def test_units_in_markdown_and_html(timed: ia.Table) -> None:
    lines = timed.to_markdown().splitlines()
    assert lines[0].split("|")[1:5] == [" activity ", " mean_duration ", " share ", "  cases "]
    assert "cost [EUR]" in lines[0]
    assert [cell.strip() for cell in lines[2].split("|")[1:-1]] == [
        "결제",
        "2d 3h",
        "75.0%",
        "12,500",
        "3.5",
        "1.5",
    ]
    raw = timed.to_markdown(raw=True).splitlines()
    assert "mean_duration [seconds]" in raw[0]
    assert [cell.strip() for cell in raw[2].split("|")[1:-1]] == [
        "결제",
        "183600",
        "0.75",
        "12500",
        "3.5",
        "1.5",
    ]
    page = timed._repr_html_()
    assert '<th style="text-align:right" title="seconds">mean_duration</th>' in page
    assert '<th style="text-align:right" title="EUR">cost [EUR]</th>' in page
    assert "<th>activity</th>" in page
    assert '<td style="text-align:right">2d 3h</td>' in page
    assert '<td style="text-align:right">75.0%</td>' in page
    assert "&lt;0.1%" in page
    evil = ia.Table({"x": [1]}, units={"x": '"><script>'})
    assert "<script>" not in evil._repr_html_()
    assert "&quot;&gt;&lt;script&gt;" in evil._repr_html_()


def test_values_and_exports_stay_plain(timed: ia.Table, tmp_path: Path) -> None:
    assert timed["mean_duration"].tolist()[:2] == [183600.0, 45.0]
    assert timed["share"].dtype == np.float64
    assert timed.row(0)["mean_duration"] == 183600.0
    assert next(timed.rows())["share"] == 0.75
    assert timed.to_records()[1]["cases"] == 3
    assert timed.to_dict()["share"] == [0.75, 0.2496, 0.0004]
    assert set(timed.to_dict()) == set(timed.columns)
    text = timed.to_csv()
    assert text is not None
    assert text.splitlines()[0] == "activity,mean_duration,share,cases,cost,plain"
    assert text.splitlines()[1] == "결제,183600.0,0.75,12500,3.5,1.5"


def test_units_roundtrip_through_dict_and_pickle(timed: ia.Table) -> None:
    data = timed.head(2).to_dict(units=True)
    assert set(data) == {"columns", "units"}
    assert data["units"] == dict(timed.units)
    restored = ia.Table.from_dict(json.loads(json.dumps(data)))
    assert restored.equals(timed.head(2), check_units=True)
    assert ia.Table.from_dict(timed.to_dict()).equals(timed.without_units(), check_units=True)
    assert ia.Table.from_dict({}).columns == ()
    odd = ia.Table(
        {"columns": [1, 2], "units": ["a", "b"]}
    )  # columns that happen to have these names
    assert ia.Table.from_dict(odd.to_dict()) == odd
    assert ia.Table.from_dict(odd.to_dict(units=True)) == odd
    clone = pickle.loads(pickle.dumps(timed))
    assert clone.equals(timed, check_units=True)
    assert repr(clone) == repr(timed)
    assert not clone["share"].flags.writeable
    old = object.__new__(ia.Table)
    old.__setstate__({"x": np.array([1.0])})  # a pickle written before units existed
    assert dict(old.units) == {}
    assert old == ia.Table({"x": [1.0]})
    assert old.head(1).with_units(x="seconds").unit("x") == "seconds"


def test_units_are_exported_where_the_target_can_hold_them(timed: ia.Table) -> None:
    pd = pytest.importorskip("pandas")
    pa = pytest.importorskip("pyarrow")
    pl = pytest.importorskip("polars")
    frame = timed.to_pandas()
    assert frame.attrs == {"units": dict(timed.units)}
    assert frame["mean_duration"].tolist()[:2] == [183600.0, 45.0]
    assert isinstance(frame, pd.DataFrame)
    assert timed.without_units().to_pandas().attrs == {}
    arrow = timed.to_arrow()
    assert isinstance(arrow, pa.Table)
    assert arrow.schema.field("mean_duration").metadata == {b"unit": b"seconds"}
    assert arrow.schema.field("cost").metadata == {b"unit": b"EUR"}
    assert arrow.schema.field("plain").metadata is None
    assert arrow.column("share").to_pylist() == [0.75, 0.2496, 0.0004]
    assert timed.without_units().to_arrow().schema.field("share").metadata is None
    assert timed.to_polars().columns == list(timed.columns)
    assert isinstance(timed.to_polars(), pl.DataFrame)


@pytest.mark.parametrize(
    ("value", "unit", "text"),
    [
        (183600, "seconds", "2d 3h"),
        (0.35, "seconds", "350ms"),
        (0, "seconds", "0s"),
        (np.float64(3900.0), "seconds", "1h 5m"),
        (np.int64(86400), "seconds", "1d"),
        (-90, "seconds", "-1m 30s"),
        (float("nan"), "seconds", "–"),
        (None, "seconds", "–"),
        (0.5, "share", "50.0%"),
        (1, "share", "100.0%"),
        (0, "share", "0.0%"),
        (1 / 6, "share", "16.7%"),
        (0.0004, "share", "<0.1%"),
        (-0.0004, "share", ">-0.1%"),
        (-0.25, "share", "-25.0%"),
        (1.5, "share", "150.0%"),
        (float("nan"), "share", "–"),
        (float("inf"), "share", "∞"),
        (12500, "count", "12,500"),
        (np.int64(7), "count", "7"),
        (1234.5, "count", "1,234"),  # not whole: four digits, never fewer than the integer part
        (3.0, "count", "3"),
        (None, "count", "–"),
        (3.5, "EUR", "3.5"),
        (None, "EUR", "–"),
        (3.5, None, "3.5"),
        ("text", "seconds", "text"),
        (True, "count", "True"),
        (("a", "b"), "share", "⟨a, b⟩"),
    ],
)
def test_format_unit(value: object, unit: str | None, text: str) -> None:
    assert ia.core.format_unit(value, unit) == text


def test_long_tables_with_units_are_truncated_like_others() -> None:
    long = ia.Table({"i": np.arange(50), "wait": np.arange(50) * 3600.0}, units={"wait": "seconds"})
    lines = repr(long).splitlines()
    assert len(lines) == 1 + 20 + 1 + 1
    assert lines[1].split() == ["0", "0s"]
    assert lines[11].split() == ["…", "…"]
    assert lines[-2].split() == ["49", "2d", "1h"]
    assert len(long.to_text(max_rows=None).splitlines()) == 52
    assert len(long.to_text(max_rows=4).splitlines()) == 1 + 4 + 1 + 1
    assert ia.Table().to_text() == "Table(empty)"
    assert repr(ia.Table({"x": [1]}, units={"x": "count"})).endswith("[1 row × 1 column]")


# ---------------------------------------------------------------------- meta


def test_meta_is_immutable_and_json_like() -> None:
    table = ia.Table(
        {"x": [1, 2]}, meta={"arms": ["control", "treatment"], "alpha": np.float64(0.05)}
    )
    assert table.meta["arms"] == ("control", "treatment")
    assert type(table.meta["alpha"]) is float
    with pytest.raises(TypeError):
        table.meta["new"] = 1  # type: ignore[index]
    assert dict(ia.Table({"x": [1]}).meta) == {}
    nested = table.with_meta({"source file": "a.csv"}, nested={"k": [1, None, True]})
    assert nested.meta["nested"]["k"] == (1, None, True)
    assert list(nested.meta) == ["arms", "alpha", "source file", "nested"]
    assert dict(table.meta) == {"arms": ("control", "treatment"), "alpha": 0.05}  # untouched
    assert dict(nested.without_meta("arms", "nested", "absent").meta) == {
        "alpha": 0.05,
        "source file": "a.csv",
    }
    assert dict(nested.without_meta().meta) == {}
    assert nested.with_meta(alpha=None).meta["alpha"] is None
    for bad in (
        {"when": np.datetime64("2024-01-01")},
        {"x": float("nan")},
        {"s": {1, 2}},
        {"d": {1: "a"}},
    ):
        with pytest.raises(ia.SchemaError, match="^meta"):
            ia.Table({"x": [1]}, meta=bad)
        with pytest.raises(ia.SchemaError, match="^meta"):
            table.with_meta(bad)
    with pytest.raises(ia.SchemaError, match="meta must be a mapping"):
        ia.Table({"x": [1]}, meta=["a"])  # type: ignore[arg-type]
    with pytest.raises(ia.SchemaError, match="takes a mapping or keywords"):
        table.with_meta(["a"])  # type: ignore[arg-type]


def test_meta_follows_the_table_and_is_not_part_of_equality(timed: ia.Table) -> None:
    tagged = timed.with_meta(arms=["a", "b"])
    assert tagged == timed
    assert tagged.equals(timed, check_units=True)
    assert dict(tagged.units) == dict(timed.units)
    assert repr(tagged) == repr(timed)
    for derived in (
        tagged.select("share", "activity"),
        tagged.drop("share"),
        tagged.rename({"share": "part"}),
        tagged.sort("share"),
        tagged.filter(tagged["cases"] > 0),
        tagged.take([1]),
        tagged.head(1),
        tagged.tail(1),
        tagged.with_column("z", [1, 2, 3]),
        tagged.with_units(plain="count"),
        tagged.without_units(),
    ):
        assert dict(derived.meta) == {"arms": ("a", "b")}
    assert dict(tagged.without_meta().units) == dict(timed.units)


def test_meta_roundtrips_through_dict_pickle_and_exports(timed: ia.Table) -> None:
    tagged = timed.head(2).with_meta(arms=["a", "b"], n=3)
    data = tagged.to_dict(units=True, meta=True)
    assert set(data) == {"columns", "units", "meta"}
    assert data["meta"] == {"arms": ["a", "b"], "n": 3}
    restored = ia.Table.from_dict(json.loads(json.dumps(data)))
    assert restored.equals(tagged, check_units=True)
    assert dict(restored.meta) == dict(tagged.meta)
    only_meta = tagged.to_dict(meta=True)
    assert set(only_meta) == {"columns", "meta"}
    assert dict(ia.Table.from_dict(only_meta).units) == {}
    assert dict(ia.Table.from_dict(only_meta).meta) == dict(tagged.meta)
    assert set(tagged.to_dict()) == set(tagged.columns)
    clone = pickle.loads(pickle.dumps(tagged))
    assert dict(clone.meta) == dict(tagged.meta)
    assert dict(clone.units) == dict(tagged.units)
    bare = pickle.loads(pickle.dumps(ia.Table({"x": [1]}, meta={"k": "v"})))
    assert dict(bare.meta) == {"k": "v"}
    assert dict(bare.units) == {}
    older = object.__new__(ia.Table)
    older.__setstate__(({"x": np.array([1.0])}, {"x": "seconds"}))  # written before meta existed
    assert dict(older.meta) == {}
    assert older.unit("x") == "seconds"
    pd = pytest.importorskip("pandas")
    pa = pytest.importorskip("pyarrow")
    frame = tagged.to_pandas()
    assert isinstance(frame, pd.DataFrame)
    assert frame.attrs["meta"] == {"arms": ["a", "b"], "n": 3}
    assert "meta" not in timed.to_pandas().attrs
    arrow = tagged.to_arrow()
    assert isinstance(arrow, pa.Table)
    assert json.loads(arrow.schema.metadata[b"intarsia.meta"]) == {"arms": ["a", "b"], "n": 3}
    assert arrow.schema.field("share").metadata == {b"unit": b"share"}
    assert timed.to_arrow().schema.metadata is None
