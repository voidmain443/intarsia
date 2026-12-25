"""A column can take its unit per row from another column (R-006)."""

from __future__ import annotations

import copy
import pickle
from typing import Any

import numpy as np
import pytest

import intarsia as ia
from intarsia.core import (
    SHARE_POINTS,
    UnitFrom,
    format_difference,
    format_timestamps,
    format_unit,
    unit_from,
)


def _ab() -> ia.Table:
    return ia.Table(
        {
            "metric": ["conversion", "duration", "events", "cost"],
            "unit": ["share", "seconds", "count", "EUR"],
            "control": [0.298991, 246.9, 12500, 3.5],
            "treatment": [0.362, 203.0, 13750, 4.25],
            "difference": [0.063009, -43.9, 1250, 0.75],
            "lift": [0.211, -0.178, 0.1, 0.214],
        },
        units={
            "control": unit_from("unit"),
            "treatment": unit_from("unit"),
            "difference": unit_from("unit", difference=True),
            "lift": "share",
        },
        meta={"note": "kept"},
    )


LINKS = {
    "control": UnitFrom("unit"),
    "treatment": UnitFrom("unit"),
    "difference": UnitFrom("unit", difference=True),
}


def test_cells_are_formatted_by_the_unit_of_their_row() -> None:
    table = _ab()
    assert table.to_text().splitlines() == [
        "metric      unit     control  treatment  difference    lift",
        "conversion  share      29.9%      36.2%     +6.3 pp   21.1%",
        "duration    seconds    4m 7s     3m 23s        -44s  -17.8%",
        "events      count     12,500     13,750      +1,250   10.0%",
        "cost        EUR          3.5       4.25       +0.75   21.4%",
        "[4 rows × 6 columns]",
    ]
    assert repr(table) == str(table) == table.to_text()
    assert table.to_text(raw=True).splitlines()[1].split() == [
        "conversion", "share", "0.298991", "0.362", "0.063009", "0.211",
    ]  # fmt: skip
    markdown = table.to_markdown()
    assert "| conversion | share   |   29.9% |     36.2% |    +6.3 pp |  21.1% |" in markdown
    assert "0.298991" in table.to_markdown(raw=True)
    page = table._repr_html_()
    assert ">29.9%<" in page
    assert ">+6.3 pp<" in page
    assert ">4m 7s<" in page
    assert 'title="unit of the row"' in page
    assert "0.298991" not in page


def test_values_and_the_plain_unit_accessors_do_not_change() -> None:
    table = _ab()
    # the hard constraint: units and unit() only ever hold plain strings
    assert dict(table.units) == {"lift": "share"}
    assert all(isinstance(u, str) for u in table.units.values())
    assert table.unit("control") is None
    assert table.unit("difference") is None
    assert table.unit("lift") == "share"
    assert dict(table.row_units) == LINKS
    with pytest.raises(TypeError):
        table.row_units["x"] = UnitFrom("unit")  # type: ignore[index]
    assert table["control"].dtype == np.float64
    assert table["control"].tolist() == [0.298991, 246.9, 12500, 3.5]
    assert table.to_records()[0]["difference"] == 0.063009
    assert table.to_dict()["control"] == [0.298991, 246.9, 12500, 3.5]
    assert table.to_csv().splitlines()[1] == "conversion,share,0.298991,0.362,0.063009,0.211"
    assert table == ia.Table(table.to_dict())  # units are not part of equality


def test_the_link_survives_every_way_a_table_is_carried() -> None:
    table = _ab()
    for other in (
        pickle.loads(pickle.dumps(table)),
        copy.deepcopy(table),
        ia.Table.from_dict(table.to_dict(units=True, meta=True)),
        table.sort("control"),
        table.filter(np.ones(4, dtype=bool)),
        table.head(2),
        table.tail(2),
        table.take([3, 0]),
        table.with_meta(more=1),
        table.without_meta("note"),
        table.with_column("extra", [1, 2, 3, 4]),
        table.select("unit", "difference", "control", "treatment", "lift"),
        table.drop("metric"),
    ):
        assert dict(other.row_units) == LINKS
        assert dict(other.units) == {"lift": "share"}
    assert table.sort("control").to_text().splitlines()[2].split()[:3] == ["cost", "EUR", "3.5"]
    assert table.head(1).to_text().splitlines()[1].split()[-3:] == ["+6.3", "pp", "21.1%"]
    assert table.equals(pickle.loads(pickle.dumps(table)), check_units=True)
    assert not table.equals(table.without_units("control"), check_units=True)
    assert table.equals(table.without_units("control"))

    as_dict = table.to_dict(units=True)
    assert as_dict["units"] == {"lift": "share"}  # plain strings only
    assert as_dict["row_units"] == {
        "control": {"column": "unit", "difference": False},
        "treatment": {"column": "unit", "difference": False},
        "difference": {"column": "unit", "difference": True},
    }
    assert "row_units" not in ia.Table({"a": [1]}, units={"a": "count"}).to_dict(units=True)
    plain = ia.Table({"a": [1]}, units={"a": "count"})
    assert pickle.loads(pickle.dumps(plain)).units == plain.units  # the old pickle form


def test_rename_select_and_drop() -> None:
    table = _ab()
    renamed = table.rename({"unit": "kind", "control": "a"})
    assert dict(renamed.row_units) == {
        "a": UnitFrom("kind"),
        "treatment": UnitFrom("kind"),
        "difference": UnitFrom("kind", difference=True),
    }
    assert renamed.to_text().splitlines()[1].split()[2] == "29.9%"
    # the link ends with either of its two columns
    assert dict(table.select("metric", "control").row_units) == {}
    assert table.select("metric", "control").to_text().splitlines()[1].split() == [
        "conversion",
        "0.298991",
    ]
    assert dict(table.drop("unit").row_units) == {}
    assert dict(table.drop("control").row_units) == {
        k: v for k, v in LINKS.items() if k != "control"
    }


def test_setting_and_removing() -> None:
    bare = ia.Table(_ab().to_dict())
    assert dict(bare.row_units) == {}
    table = bare.with_units(control=unit_from("unit"), lift="share")
    assert dict(table.row_units) == {"control": UnitFrom("unit")}
    assert dict(table.units) == {"lift": "share"}
    table = bare.with_units(
        {"control": unit_from("unit")}, difference=unit_from("unit", difference=True)
    )
    assert list(table.row_units) == ["control", "difference"]
    # a column has one kind of unit at a time
    assert dict(table.with_units(control="EUR").row_units) == {
        "difference": UnitFrom("unit", difference=True)
    }
    assert table.with_units(control="EUR").unit("control") == "EUR"
    both = table.with_units(control="EUR").with_units(control=unit_from("unit"))
    assert both.unit("control") is None
    assert "control" in both.row_units
    assert dict(table.with_units(control=None).row_units) == {
        "difference": UnitFrom("unit", difference=True)
    }
    assert dict(table.without_units("control").row_units) == {
        "difference": UnitFrom("unit", difference=True)
    }
    assert dict(table.without_units().row_units) == {}
    added = bare.with_column("again", [0.5, 60.0, 3, 1.0], unit=unit_from("unit"))
    assert added.to_text().splitlines()[1].split()[-1] == "50.0%"
    assert "control" not in table.with_column("control", [1, 2, 3, 4]).row_units  # new values
    replaced = table.with_column("unit", ["count"] * 4)  # the unit column itself may change
    assert replaced.to_text().splitlines()[2].split()[2] == "246.9"


def test_wrong_links_are_refused() -> None:
    bare = ia.Table({"unit": ["share"], "a": [0.5], "b": [0.5]})
    with pytest.raises(ia.ColumnNotFoundError, match="'nope', which is not in this table"):
        bare.with_units(a=unit_from("nope"))
    with pytest.raises(ia.ColumnNotFoundError, match="'zzz'"):
        bare.with_units({"zzz": unit_from("unit")})
    with pytest.raises(ia.SchemaError, match="cannot take its unit from itself"):
        bare.with_units(a=unit_from("a"))
    with pytest.raises(ia.SchemaError, match="itself takes its unit from another column"):
        bare.with_units(a=unit_from("b"), b=unit_from("unit"))
    with pytest.raises(ia.PieceError, match="name of a column"):
        unit_from(3)  # type: ignore[arg-type]
    with pytest.raises(ia.ColumnNotFoundError):
        ia.Table({"a": [1]}, units={"a": unit_from("unit")})


def test_rows_without_a_known_unit_print_plain_numbers() -> None:
    table = ia.Table(
        {"unit": ["share", None, "EUR", "seconds"], "value": [0.5, 0.5, 0.5, None]},
        units={"value": unit_from("unit")},
    )
    assert [line.split()[-1] for line in table.to_text().splitlines()[1:5]] == [
        "50.0%",
        "0.5",
        "0.5",
        "–",
    ]
    numbers = ia.Table({"unit": [1, 2], "value": [0.5, 0.5]}, units={"value": unit_from("unit")})
    assert numbers.to_text().splitlines()[1].split() == ["1", "0.5"]


@pytest.mark.parametrize(
    ("value", "unit", "text"),
    [
        (0.063, "share", "+6.3 pp"),
        (-0.063, "share", "-6.3 pp"),
        (0.0, "share", "0.0 pp"),
        (0.0001, "share", "<+0.1 pp"),
        (-0.0001, "share", ">-0.1 pp"),
        (float("inf"), "share", "+∞"),
        (0.063, SHARE_POINTS, "+6.3 pp"),
        (-43.9, "seconds", "-44s"),
        (5400, "seconds", "+1h 30m"),
        (0, "seconds", "0s"),
        (1250, "count", "+1,250"),
        (-1250.0, "count", "-1,250"),
        (0, "count", "0"),
        (2.5, "count", "+2.5"),
        (2.5, "EUR", "+2.5"),
        (-2.5, "EUR", "-2.5"),
        (0.100067, "events", "+0.1001"),
        (0.0, "JSD", "0"),
        (float("nan"), "JSD", "–"),
        (None, None, "–"),
        (None, "share", "–"),
        (float("nan"), "seconds", "–"),
        ("text", "share", "text"),
        (True, "count", "True"),
        (0.5, None, "+0.5"),
    ],
)
def test_format_difference(value: Any, unit: str | None, text: str) -> None:
    assert format_difference(value, unit) == text


def test_share_points_is_a_unit_for_a_whole_column() -> None:
    assert format_unit(0.063, SHARE_POINTS) == "+6.3 pp"
    table = ia.Table({"lift": [0.063, -0.01]}, units={"lift": SHARE_POINTS})
    assert table.unit("lift") == "share_points"
    assert table.to_text().splitlines()[:3] == ["   lift", "+6.3 pp", "-1.0 pp"]
    assert table.to_text(raw=True).splitlines()[0] == "lift [share_points]"


def test_exports_to_other_libraries_carry_the_link() -> None:
    pd = pytest.importorskip("pandas")
    frame = _ab().to_pandas()
    assert isinstance(frame, pd.DataFrame)
    assert frame.attrs["units"] == {"lift": "share"}
    assert frame.attrs["row_units"]["difference"] == {"column": "unit", "difference": True}
    assert frame["control"].tolist() == [0.298991, 246.9, 12500, 3.5]
    pytest.importorskip("pyarrow")
    schema = _ab().to_arrow().schema
    assert schema.field("lift").metadata == {b"unit": b"share"}
    assert schema.field("difference").metadata == {
        b"unit_column": b"unit",
        b"unit_difference": b"true",
        b"unit_unsigned": b"[]",
    }
    assert schema.field("metric").metadata is None


# --- timestamps print to the second ---------------------------------------------------------


def test_timestamps_print_to_the_second_unless_that_hides_a_difference() -> None:
    stamp = np.datetime64("2025-01-06T01:40:58.942140672")
    assert ia.core.format_cell(stamp) == "2025-01-06 01:40:58"
    assert format_timestamps([stamp, np.datetime64("2025-01-07", "ns")]) == [
        "2025-01-06 01:40:58",
        "2025-01-07",
    ]
    ms = np.timedelta64(20, "ms")
    assert format_timestamps([stamp, stamp + ms]) == [
        "2025-01-06 01:40:58.942",
        "2025-01-06 01:40:58.962",
    ]
    assert format_timestamps([stamp, stamp + np.timedelta64(1, "us")])[1].endswith(".942141")
    assert format_timestamps([stamp, stamp + np.timedelta64(1, "ns")])[1].endswith(".942140673")
    assert format_timestamps([stamp, stamp]) == ["2025-01-06 01:40:58"] * 2  # equal, not hidden
    assert format_timestamps([stamp, np.datetime64("NaT", "ns"), None]) == [
        "2025-01-06 01:40:58",
        "",
        "",
    ]
    assert format_timestamps([]) == []
    assert format_timestamps([np.datetime64("1969-12-31T23:59:59.5")]) == ["1969-12-31 23:59:59"]

    table = ia.Table({"at": np.array([stamp, stamp + np.timedelta64(1, "h")])})
    assert table.to_text().splitlines()[1:3] == ["2025-01-06 01:40:58", "2025-01-06 02:40:58"]
    close = ia.Table({"at": np.array([stamp, stamp + ms])})
    assert close.to_text().splitlines()[1] == "2025-01-06 01:40:58.942"
    assert str(table["at"][0]) == "2025-01-06T01:40:58.942140672"  # the value is untouched


def test_describe_reads_like_the_other_tables() -> None:
    log = ia.EventLog.from_columns(
        {
            "case_id": np.repeat(np.arange(1500), 2),
            "activity": ["a", "b"] * 1500,
            "timestamp": np.datetime64("2025-01-06T01:40:58.942140672")
            + np.arange(3000) * np.timedelta64(61_000_001_000, "ns"),
        }
    )
    lines = dict(line.split(None, 1) for line in log.describe().to_text().splitlines()[1:5])
    assert lines["cases"].strip() == "1,500"
    assert lines["events"].strip() == "3,000"
    text = log.describe().to_text()
    assert "first event           2025-01-06 01:40:58\n" in text
    assert ".942" not in text
    values = dict(
        zip(log.describe()["metric"].tolist(), log.describe()["value"].tolist(), strict=True)
    )
    assert values["events"] == 3000  # still a number
    assert type(values["events"]) is int
    brief = ia.EventLog.from_columns(
        {
            "case_id": [1, 1],
            "activity": ["a", "b"],
            "timestamp": ["2025-01-06T01:40:58.100", "2025-01-06T01:40:58.350"],
        }
    )
    assert "2025-01-06 01:40:58.100" in brief.describe().to_text()  # here it matters
    assert "2025-01-06 01:40:58.350" in brief.describe().to_text()


# --- one way to print a missing cell, an unknown unit and a p-value ----------------------------


@pytest.mark.parametrize(
    ("value", "unit", "text"),
    [
        (4.35327, "events", "4.353"),
        (0.00510232, "JSD", "0.005102"),
        (0.000756098, "JSD", "0.0007561"),
        (3.5, "EUR", "3.5"),
        (1234.5678, "EUR", "1235"),
        (123456.7, "EUR", "123457"),
        (-0.031322, "EUR", "-0.03132"),
        (12, "items", "12"),
        (2024, "year", "2024"),
        (5.0, "events", "5"),
        (1e-7, "JSD", "1e-07"),
        (float("inf"), "EUR", "∞"),
        (float("nan"), "JSD", "–"),
        (None, "JSD", "–"),
        (float("nan"), "seconds", "–"),
        (None, "share", "–"),
        (None, "count", "–"),
        (None, "pvalue", "–"),
        ("text", "JSD", "text"),
        (True, "JSD", "True"),
        (0.0823416, "pvalue", "0.082"),
        (0.00433333, "pvalue", "0.004"),
        (0.00049975, "pvalue", "<0.001"),
        (0.0, "pvalue", "<0.001"),
        (0.001, "pvalue", "0.001"),
        (1.0, "pvalue", "1.000"),
        (0.9996, "pvalue", "1.000"),
        (-451e-3, "seconds", "-451ms"),
        (-0.015, "share", "-1.5%"),
        (-1250, "count", "-1,250"),
    ],
)
def test_format_unit_of_unknown_units_missing_values_and_pvalues(
    value: Any, unit: str, text: str
) -> None:
    assert format_unit(value, unit) == text
    assert "\u2212" not in text  # tables use the ASCII hyphen-minus


def test_untagged_cells_print_as_before() -> None:
    assert format_unit(float("nan"), None) == "nan"
    assert format_unit(None, None) == ""
    assert format_unit(4.35327123, None) == "4.35327"
    table = ia.Table({"x": [1.0, float("nan")]})
    assert table.to_text().splitlines()[2].strip() == "nan"


def test_a_missing_cell_prints_the_same_in_every_tagged_column() -> None:
    nan = float("nan")
    table = ia.Table(
        {
            "unit": ["seconds", "JSD", None, "share"],
            "a": [nan, nan, nan, nan],
            "d": [nan, nan, nan, None],
            "s": [nan] * 4,
            "e": [nan] * 4,
            "p": [nan] * 4,
        },
        units={
            "a": unit_from("unit"),
            "d": unit_from("unit", difference=True),
            "s": "seconds",
            "e": "EUR",
            "p": "pvalue",
        },
    )
    for line in table.to_text().splitlines()[1:5]:
        assert line.split()[-5:] == ["–"] * 5, line
    assert np.isnan(table["a"]).all()  # values are untouched


def test_the_headline_table_of_an_experiment() -> None:
    table = ia.Table(
        {
            "metric": ["duration", "case length", "variants"],
            "unit": ["seconds", "events", "JSD"],
            "control": [156.2, 4.35327, float("nan")],
            "treatment": [159.7, 4.45333, float("nan")],
            "difference": [3.52, 0.100067, 0.00510232],
            "ci_low": [-0.451, 0.031322, float("nan")],
            "pvalue": [0.0823416, 0.00433333, 0.00049975],
        },
        units={
            "control": unit_from("unit"),
            "treatment": unit_from("unit"),
            "difference": unit_from("unit", difference=True),
            "ci_low": unit_from("unit", difference=True),
            "pvalue": "pvalue",
        },
    )
    assert table.to_text().splitlines() == [
        "metric       unit     control  treatment  difference    ci_low  pvalue",
        "duration     seconds   2m 36s     2m 40s      +3.52s    -451ms   0.082",
        "case length  events     4.353      4.453     +0.1001  +0.03132   0.004",
        "variants     JSD            –          –   +0.005102         –  <0.001",
        "[3 rows × 7 columns]",
    ]
    assert table.unit("pvalue") == "pvalue"
    assert table.to_text(raw=True).splitlines()[0].endswith("pvalue [pvalue]")
    assert table["pvalue"].tolist() == [0.0823416, 0.00433333, 0.00049975]
    assert table.to_csv().splitlines()[3] == "variants,JSD,,,0.00510232,,0.00049975"


# --- counts that are not whole, and units without a direction ----------------------------------


@pytest.mark.parametrize(
    ("value", "text", "difference"),
    [
        (0.165528, "0.1655", "+0.1655"),
        (2.51779, "2.518", "+2.518"),
        (0.0354674, "0.03547", "+0.03547"),
        (-0.0354674, "-0.03547", "-0.03547"),
        (12500.4, "12,500", "+12,500"),
        (1234567.8, "1,234,568", "+1,234,568"),
        (999.96, "1000", "+1000"),
        (123.456, "123.5", "+123.5"),
        (12500, "12,500", "+12,500"),  # whole counts are unchanged
        (12500.0, "12,500", "+12,500"),
        (3, "3", "+3"),
        (0, "0", "0"),
    ],
)
def test_a_count_that_is_not_whole_prints_four_significant_digits(
    value: float, text: str, difference: str
) -> None:
    assert format_unit(value, "count") == text
    assert format_difference(value, "count") == difference


def test_units_without_a_direction_print_no_plus_sign() -> None:
    link = unit_from("unit", difference=True, unsigned=("JSD",))
    assert link == UnitFrom("unit", True, ("JSD",))
    assert link != unit_from("unit", difference=True)
    assert repr(link) == "UnitFrom(column='unit', difference=True, unsigned=('JSD',))"
    assert repr(unit_from("unit", difference=True)) == "UnitFrom(column='unit', difference=True)"
    assert unit_from("unit", unsigned="JSD").unsigned == ("JSD",)  # one name
    assert unit_from("unit", unsigned=["JSD", "EMD"]).unsigned == ("JSD", "EMD")
    assert unit_from("unit").unsigned == ()
    with pytest.raises(ia.PieceError, match="names of units"):
        unit_from("unit", unsigned=(1,))  # type: ignore[arg-type]

    table = ia.Table(
        {
            "metric": ["duration", "case length", "variants", "odd", "share"],
            "unit": ["seconds", "events", "JSD", "JSD", "share"],
            "difference": [3.52, 0.100067, 0.00510232, -0.25, 0.063],
            "plain": [3.52, 0.100067, 0.00510232, -0.25, 0.063],
        },
        units={"difference": link, "plain": unit_from("unit", unsigned=("JSD",))},
    )
    cells = [line.split() for line in table.to_text().splitlines()[1:6]]
    assert [row[-2] if row[-3] != "+6.3" else "+6.3 pp" for row in cells][:4] == [
        "+3.52s",
        "+0.1001",  # an unknown unit that is not listed keeps its sign
        "0.005102",  # a distance has no direction
        "-0.25",  # a negative value still shows its minus
    ]
    assert "+6.3 pp" in table.to_text().splitlines()[5]
    assert cells[2][-1] == "0.005102"  # without difference=True nothing changes
    assert table["difference"][2] == 0.00510232

    # carried like the rest of the link
    for other in (
        pickle.loads(pickle.dumps(table)),
        copy.deepcopy(table),
        ia.Table.from_dict(table.to_dict(units=True)),
        table.sort("difference"),
        table.head(3),
        table.rename({"unit": "kind"}).rename({"kind": "unit"}),
    ):
        assert other.row_units["difference"] == link
        assert other.row_units["difference"].unsigned == ("JSD",)
    assert table.rename({"unit": "kind"}).row_units["difference"] == UnitFrom(
        "kind", True, ("JSD",)
    )
    stored = table.to_dict(units=True)["row_units"]
    assert stored["difference"] == {"column": "unit", "difference": True, "unsigned": ["JSD"]}
    assert stored["plain"] == {"column": "unit", "difference": False, "unsigned": ["JSD"]}
    assert "unsigned" not in _ab().to_dict(units=True)["row_units"]["difference"]
    assert table.equals(ia.Table.from_dict(table.to_dict(units=True)), check_units=True)
    assert not table.equals(
        table.with_units(difference=unit_from("unit", difference=True)), check_units=True
    )
    pytest.importorskip("pandas")
    assert table.to_pandas().attrs["row_units"]["difference"] == stored["difference"]
    pytest.importorskip("pyarrow")
    assert table.to_arrow().schema.field("difference").metadata[b"unit_unsigned"] == b'["JSD"]'
