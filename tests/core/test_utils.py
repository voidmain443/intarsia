"""Errors, optional imports, RNG, time utilities and text width helpers."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

import intarsia as ia
from intarsia.core import (
    as_rng,
    display_width,
    format_cell,
    humanize_duration,
    import_optional,
    pad,
    parse_duration,
    parse_timestamp,
    resolve_feature,
    to_datetime64,
    to_seconds,
    truncate,
)

# ---------------------------------------------------------------------- errors


def test_error_hierarchy() -> None:
    for cls in (
        ia.SchemaError,
        ia.MissingRoleError,
        ia.MissingValueError,
        ia.ColumnNotFoundError,
        ia.EmptyLogError,
        ia.OptionalDependencyError,
        ia.FeatureNotAvailableError,
        ia.PieceError,
        ia.ModelError,
        ia.ParseError,
    ):
        assert issubclass(cls, ia.IntarsiaError)
    assert issubclass(ia.SchemaError, ValueError)
    assert issubclass(ia.MissingRoleError, ia.SchemaError)
    assert issubclass(ia.ColumnNotFoundError, KeyError)
    assert issubclass(ia.OptionalDependencyError, ImportError)
    assert issubclass(ia.FeatureNotAvailableError, AttributeError)
    assert issubclass(ia.FeatureNotAvailableError, NotImplementedError)
    assert issubclass(ia.PieceError, TypeError)
    assert str(ia.ColumnNotFoundError("no column 'x'")) == "no column 'x'"


def test_import_optional() -> None:
    assert import_optional("json").dumps([1]) == "[1]"
    with pytest.raises(ia.OptionalDependencyError, match=r"pip install not_installed_pkg"):
        import_optional("not_installed_pkg.sub", purpose="demo")
    with pytest.raises(ia.OptionalDependencyError, match=r"intarsia\[custom\]"):
        import_optional("not_installed_pkg", extra="custom")


def test_import_optional_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    def boom(name: str) -> None:
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr(importlib, "import_module", boom)
    for module, extra in [
        ("pandas", "pandas"),
        ("pyarrow", "arrow"),
        ("matplotlib.pyplot", "plot"),
    ]:
        with pytest.raises(ia.OptionalDependencyError, match=rf'pip install "intarsia\[{extra}\]"'):
            import_optional(module, purpose="Table.to_x()")


def test_resolve_feature() -> None:
    assert resolve_feature("json", "dumps", purpose="x") is __import__("json").dumps
    with pytest.raises(ia.FeatureNotAvailableError, match="intarsia.core.nothing"):
        resolve_feature("intarsia.core", "nothing", purpose="x")
    with pytest.raises(ia.FeatureNotAvailableError, match="not part of this build"):
        resolve_feature("intarsia.does_not_exist", "f", purpose="Thing.f()")


# ---------------------------------------------------------------------- rng


def test_as_rng() -> None:
    assert as_rng(3).integers(1000) == as_rng(3).integers(1000)
    assert as_rng(np.int64(3)).integers(1000) == as_rng(3).integers(1000)
    gen = np.random.default_rng(1)
    assert as_rng(gen) is gen
    assert isinstance(as_rng(None), np.random.Generator)
    for bad in (True, 1.5, "7"):
        with pytest.raises(TypeError):
            as_rng(bad)  # type: ignore[arg-type]


def test_library_does_not_touch_global_random_state() -> None:
    state = np.random.get_state()[1].copy()  # noqa: NPY002
    ia.EventLog.from_text("abc*20, ab*20").sample(10, seed=None)
    assert (np.random.get_state()[1] == state).all()  # noqa: NPY002


# ---------------------------------------------------------------------- durations


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("30min", 1800.0),
        ("2h", 7200.0),
        ("1d", 86400.0),
        ("1w", 604800.0),
        ("1.5h", 5400.0),
        ("1h 30m", 5400.0),
        ("1h30m", 5400.0),
        ("90 s", 90.0),
        ("500ms", 0.5),
        ("250us", 250e-6),
        ("10ns", 1e-8),
        ("2 hours", 7200.0),
        ("3 Days", 259200.0),
        ("-15min", -900.0),
        ("1e3s", 1000.0),
    ],
)
def test_parse_duration_strings(text: str, seconds: float) -> None:
    assert parse_duration(text) == pytest.approx(seconds)


def test_parse_duration_other_types() -> None:
    assert parse_duration(5) == 5.0
    assert parse_duration(2.5) == 2.5
    assert parse_duration(dt.timedelta(minutes=2)) == 120.0
    assert parse_duration(np.timedelta64(3, "h")) == 10800.0
    assert isinstance(parse_duration(np.float32(2)), float)
    for bad in ("", "abc", "5 parsecs", "h", "5"):
        with pytest.raises(ia.ParseError):
            parse_duration(bad)
    with pytest.raises(TypeError):
        parse_duration(True)
    with pytest.raises(TypeError):
        parse_duration([1])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (0, "0s"),
        (0.35, "350ms"),
        (0.00002, "20µs"),
        (3e-9, "3ns"),
        (1, "1s"),
        (1.5, "1.5s"),
        (45, "45s"),
        (59.4, "59s"),
        (59.6, "1m"),
        (60, "1m"),
        (90, "1m 30s"),
        (3599.6, "1h"),
        (3600, "1h"),
        (3900, "1h 5m"),
        (86400, "1d"),
        (183600, "2d 3h"),
        (86400 * 45, "45d"),
        (86400 * 70, "10w"),
        (86400 * 75, "10w 5d"),
        (-90, "-1m 30s"),
        (float("nan"), "–"),
        (float("inf"), "∞"),
    ],
)
def test_humanize_duration(seconds: float, text: str) -> None:
    assert humanize_duration(seconds) == text


def test_to_seconds() -> None:
    delta = np.array([1500, "NaT"], dtype="timedelta64[ms]")
    out = to_seconds(delta)
    assert out[0] == 1.5
    assert np.isnan(out[1])
    with pytest.raises(TypeError):
        to_seconds(np.array([1.0]))  # type: ignore[arg-type]


# ---------------------------------------------------------------------- timestamps

T0 = np.datetime64("2024-01-31T13:45:00", "ns")


@pytest.mark.parametrize(
    "value",
    [
        "2024-01-31T13:45:00",
        "2024-01-31 13:45:00",
        "2024-01-31T13:45",
        "2024-01-31T13:45:00.000",
        "2024-01-31T13:45:00Z",
        "2024-01-31T22:45:00+09:00",
        "2024-01-31T22:45:00+0900",
        "2024-01-31T22:45:00+09",
        "2024-01-31T08:45:00-05:00",
        "2024-01-31 08:45:00.000000-05:00",
        " 2024-01-31T13:45:00 ",
        dt.datetime(2024, 1, 31, 13, 45),
        dt.datetime(2024, 1, 31, 22, 45, tzinfo=dt.timezone(dt.timedelta(hours=9))),
        np.datetime64("2024-01-31T13:45", "m"),
    ],
)
def test_parse_timestamp(value: object) -> None:
    assert parse_timestamp(value) == T0  # type: ignore[arg-type]


def test_to_datetime64_arrays_and_missing() -> None:
    out = to_datetime64(["2024-01-31T13:45:00", None, "2024-01-31T22:45:00+09:00", "", "NaT"])
    assert out.dtype == np.dtype("datetime64[ns]")
    assert out[0] == out[2] == T0
    assert np.isnat(out[[1, 3, 4]]).all()
    assert to_datetime64(np.array(["2024-01-31"], dtype="datetime64[D]"))[0] == np.datetime64(
        "2024-01-31", "ns"
    )
    assert to_datetime64([dt.date(2024, 1, 31)])[0] == np.datetime64("2024-01-31", "ns")
    assert to_datetime64([]).shape == (0,)
    assert to_datetime64(np.array([], dtype=str)).shape == (0,)


def test_to_datetime64_does_not_alias_its_input() -> None:
    src = np.array(["2024-01-01"], dtype="datetime64[ns]")
    out = to_datetime64(src)
    out[0] = np.datetime64("2000-01-01")
    assert src[0] == np.datetime64("2024-01-01")


def test_to_datetime64_mixed_offsets_vectorized_matches_python() -> None:
    rng = np.random.default_rng(0)
    offsets = ["", "Z", "+09:00", "-05:00", "+0530", "+01"]
    texts, expected = [], []
    for i in range(300):
        naive = dt.datetime(2024, 1, 1) + dt.timedelta(seconds=int(rng.integers(0, 10**7)))
        off = offsets[i % len(offsets)]
        frac = ".250" if i % 4 == 0 else ""
        text = naive.isoformat() + frac + off
        texts.append(text)
        parsed = dt.datetime.fromisoformat(text)
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone(dt.UTC).replace(tzinfo=None)
        expected.append(np.datetime64(parsed, "ns"))
    for values in (texts, np.array(texts)):
        assert (to_datetime64(values) == np.array(expected)).all()


def test_to_datetime64_epoch_numbers() -> None:
    epoch = 1706708700  # 2024-01-31T13:45:00Z
    assert to_datetime64([epoch], unit="s")[0] == T0
    assert to_datetime64(np.array([epoch * 1000]), unit="ms")[0] == T0
    assert to_datetime64([epoch * 10**6], unit="us")[0] == T0
    assert to_datetime64([epoch * 10**9], unit="ns")[0] == T0
    out = to_datetime64(np.array([epoch + 0.5, np.nan]), unit="s")
    assert out[0] == T0 + np.timedelta64(500, "ms")
    assert np.isnat(out[1])
    assert np.isnat(to_datetime64([epoch, None], unit="s")[1])
    with pytest.raises(ia.SchemaError, match="unit="):
        to_datetime64([epoch])
    with pytest.raises(ia.SchemaError, match="unit must be"):
        to_datetime64([epoch], unit="minutes")
    with pytest.raises(ia.SchemaError, match="boolean"):
        to_datetime64(np.array([True]))


def test_to_datetime64_errors_name_the_value() -> None:
    with pytest.raises(ia.SchemaError, match=r"31/01/2024.*row 1"):
        to_datetime64(["2024-01-31", "31/01/2024"])
    with pytest.raises(ia.SchemaError, match="cannot interpret"):
        to_datetime64([object()])
    with pytest.raises(ia.SchemaError, match="one-dimensional"):
        to_datetime64(np.zeros((2, 2), dtype="datetime64[ns]"))


# ---------------------------------------------------------------------- text width


def test_display_width_and_padding() -> None:
    assert display_width("abc") == 3
    assert display_width("주문") == 4
    assert display_width("ｱ") == 1  # half-width katakana
    assert display_width("日本語") == 6
    assert display_width("e\u0301") == 1  # combining accent
    assert pad("주문", 6) == "주문  "
    assert pad("주문", 6, "right") == "  주문"
    assert pad("toolong", 3) == "toolong"
    assert truncate("주문접수완료", 7) == "주문접…"
    assert display_width(truncate("주문접수완료", 7)) <= 7
    assert truncate("abc", 3) == "abc"


def test_format_cell() -> None:
    assert format_cell(None) == ""
    assert format_cell(1.0) == "1"
    assert format_cell(0.123456789) == "0.123457"
    assert format_cell(float("nan")) == "nan"
    assert format_cell(np.True_) == "True"
    assert format_cell(("a", "b")) == "⟨a, b⟩"
    assert format_cell(frozenset({"b", "a"})) == "⟨a, b⟩"
    assert format_cell(np.datetime64("2024-01-01", "ns")) == "2024-01-01"
    assert format_cell(np.datetime64("2024-01-01T10:30", "ns")) == "2024-01-01 10:30:00"
    assert format_cell(np.datetime64("2024-01-01T10:30:00.5", "ns")) == "2024-01-01 10:30:00"
    assert format_cell(np.datetime64("NaT", "ns")) == ""


# ---------------------------------------------------------------------- out-of-range values

MS = 1_706_695_200_000  # 2024-01-31T10:00:00 in milliseconds


@pytest.mark.parametrize(
    ("values", "unit", "better"),
    [
        (np.array([MS]), "s", "ms"),
        ([MS], "s", "ms"),
        ([float(MS)], "s", "ms"),
        (np.array([float(MS), np.nan]), "s", "ms"),
        ([MS, None], "s", "ms"),
        ([float(MS), None], "s", "ms"),
        (np.array([MS], dtype=np.uint64), "s", "ms"),
        (np.array([MS * 1000]), "s", "us"),
        (np.array([MS * 1000]), "ms", "us"),
        (np.array([MS * 10**6]), "ms", "ns"),
        ([MS * 10**6], "us", "ns"),
        (np.array([-MS]), "s", "ms"),
    ],
)
def test_epoch_values_with_the_wrong_unit_fail_instead_of_wrapping(
    values: object, unit: str, better: str
) -> None:
    pattern = (
        rf"epoch timestamp -?{MS}\d*(\.0)? \(row 0\) with unit='{unit}' is outside the range "
        rf"datetime64\[ns\] can represent \(1677-09-21 to 2262-04-11\)\. With unit='{better}' "
        rf"the value would mean (2024-01-31T10:00:00|1915-12-02T14:00:00).*pass unit='{better}'"
    )
    with pytest.raises(ia.SchemaError, match=pattern):
        to_datetime64(values, unit=unit)


def test_epoch_values_no_unit_can_hold() -> None:
    for values in (
        [2**70],
        [10**30, None],
        np.array([2**63 + 5], dtype=np.uint64),
        np.array([np.inf]),
        np.array([-np.inf, 1.0]),
        [float("inf"), None],
        np.array([1e300]),
    ):
        with pytest.raises(ia.SchemaError, match=r"unit='ns' is outside the range.*fits no unit"):
            to_datetime64(values, unit="ns")
    with pytest.raises(ia.SchemaError, match=r"epoch timestamp inf \(row 1\)"):
        to_datetime64(np.array([1.0, np.inf]), unit="s")


def test_epoch_range_edges() -> None:
    top = 2**63 - 1
    assert to_datetime64(np.array([top, -top]), unit="ns").view(np.int64).tolist() == [top, -top]
    assert to_datetime64([top // 10**9, -(top // 10**9)], unit="s")[0] == np.datetime64(
        "2262-04-11T23:47:16", "ns"
    )
    assert to_datetime64(np.array([9223372036.0, np.nan]), unit="s")[0] == np.datetime64(
        "2262-04-11T23:47:16", "ns"
    )
    for values in (np.array([top // 10**9 + 1]), [top // 10**9 + 1], np.array([9223372037.0])):
        with pytest.raises(ia.SchemaError, match="outside the range"):
            to_datetime64(values, unit="s")
    with pytest.raises(ia.SchemaError, match=r"\(row 2\)"):
        to_datetime64(np.array([0, 1, MS, MS]), unit="s")
    # plausible values are untouched, whatever the unit
    assert to_datetime64([MS // 1000], unit="ms")[0] == np.datetime64("1970-01-20T18:04:55.200")
    assert to_datetime64(np.array([], dtype=np.int64), unit="s").shape == (0,)


def test_parse_timestamp_and_from_columns_report_the_overflow() -> None:
    with pytest.raises(
        ia.SchemaError, match=r"timestamp 3000-01-01 \(row 0\) is outside the range"
    ):
        parse_timestamp(np.datetime64("3000-01-01"))
    with pytest.raises(ia.SchemaError, match="timestamp '3000-01-01T00:00:00' .* outside"):
        parse_timestamp("3000-01-01T00:00:00")
    columns = {"case_id": [1, 1], "activity": ["a", "b"], "timestamp": [MS, MS + 1]}
    for data in (columns, {k: np.array(v) for k, v in columns.items()}):
        with pytest.raises(
            ia.SchemaError, match=r"column 'timestamp': epoch timestamp .* pass unit='ms'"
        ):
            ia.EventLog.from_columns(data, unit="s")
        log = ia.EventLog.from_columns(data, unit="ms")
        assert log.time_range is not None
        assert str(log.time_range[0]) == "2024-01-31T10:00:00.000000000"
    with pytest.raises(ia.SchemaError, match="column 'timestamp': epoch timestamp"):
        ia.EventLog.from_records(
            [(1, "a", float(MS))], columns=["case_id", "activity", "timestamp"], unit="s"
        )


@pytest.mark.parametrize(
    "values",
    [
        np.array(["3000-01-01", "NaT"], dtype="datetime64[s]"),
        np.array(["2024", "1600"], dtype="datetime64[Y]"),
        np.array(["2300-01-01"], dtype="datetime64[D]"),
        np.array(["2300-01-01T00:00:00.000001"], dtype="datetime64[us]"),
        ["2024-01-01", "3000-01-01T00:00:00"],
        ["2024-01-01T00:00:00+09:00", "3000-01-01T00:00:00+09:00"],
        ["1500-06-01"],
        [dt.datetime(3000, 1, 1)],
        [dt.datetime(3000, 1, 1, tzinfo=dt.UTC)],
        [dt.date(1500, 1, 1)],
        [np.datetime64("2024-01-01", "D"), np.datetime64("9999-01-01", "D")],
        ["2024-01-01", None, "3000-01-01"],
    ],
)
def test_timestamps_outside_the_nanosecond_range_fail_instead_of_wrapping(values: object) -> None:
    with pytest.raises(ia.SchemaError, match=r"timestamp .* \(row \d\) is outside the range"):
        to_datetime64(values)


def test_timestamps_inside_the_nanosecond_range_keep_working() -> None:
    ok = to_datetime64(
        np.array(["2262-04-11T23:47:16", "1677-09-21T00:12:44", "NaT"], dtype="M8[s]")
    )
    assert str(ok[0]) == "2262-04-11T23:47:16.000000000"
    assert str(ok[1]) == "1677-09-21T00:12:44.000000000"
    assert np.isnat(ok[2])
    assert (
        str(to_datetime64(["2262-04-11T23:47:16.854775807"])[0]) == "2262-04-11T23:47:16.854775807"
    )
    assert (
        str(to_datetime64(np.array(["1700", "2200"], dtype="M8[Y]"))[1])
        == "2200-01-01T00:00:00.000000000"
    )
    assert to_datetime64(["1678-01-01", "2261-12-31T23:59:59", "", "NaT"]).shape == (4,)
    assert str(to_datetime64([dt.date(2262, 4, 11), dt.datetime(1677, 9, 22)])[0]).startswith(
        "2262"
    )
    mixed = to_datetime64(
        [np.datetime64("2024-01-01", "D"), np.datetime64("2024-01-01T00:00:00.5", "ms")]
    )
    assert str(mixed[1]) == "2024-01-01T00:00:00.500000000"
    same = np.array(["2024-01-01"], dtype="datetime64[ns]")
    copy = to_datetime64(same)
    assert copy is not same
    assert not np.shares_memory(copy, same)


# ---------------------------------------------------------------------- years

YEAR = 365.25 * 86400


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (YEAR - 1, "52w 1d"),  # everything below one year is unchanged
        (86400 * 364, "52w"),
        (YEAR, "1y"),
        (YEAR + 1, "1y"),
        (YEAR + 7 * 86400, "1y 1w"),
        (2 * YEAR - 1, "1y 52w"),
        (2 * YEAR, "2y"),
        (629_000_000, "19y 49w"),
        (-4e7, "-1y 14w"),
        (1000 * YEAR, "1000y"),
        (1e12, "31688y 5w"),
    ],
)
def test_humanize_duration_uses_years_from_one_year_up(seconds: float, text: str) -> None:
    assert humanize_duration(seconds) == text


def test_a_year_is_a_julian_year_and_parses_back() -> None:
    assert parse_duration("1y") == parse_duration("1 year") == parse_duration("1yr") == YEAR
    assert parse_duration("2 years") == 2 * YEAR
    assert parse_duration("1y 2w") == YEAR + 14 * 86400
    for seconds in (YEAR, 3 * YEAR + 5 * 7 * 86400, 629_000_000):
        text = humanize_duration(seconds)
        assert abs(parse_duration(text) - seconds) <= 3.5 * 86400  # rounded to weeks
    assert "Julian year" in (humanize_duration.__doc__ or "")
    assert humanize_duration(1e30).endswith("y")  # no crash, no nonsense weeks
    assert " " not in humanize_duration(1e30)


# ---------------------------------------------------------------------- factorization


def test_factorization_helpers_are_public() -> None:
    from intarsia.core import (
        _factorize,
        factorize,
        is_missing,
        normalize_activities,
        normalize_case_ids,
    )

    assert factorize is _factorize.factorize  # the private path keeps working
    assert normalize_activities is _factorize.normalize_activities
    assert {"factorize", "is_missing", "normalize_activities", "normalize_case_ids"} <= set(
        ia.core.__all__
    )
    for function in (factorize, is_missing, normalize_activities, normalize_case_ids):
        assert "Examples" in (function.__doc__ or ""), function.__name__


@pytest.mark.parametrize(
    "values",
    [
        ["b", "a", None, "b", "c"],
        np.array(["b", "a", "b"]),
        np.array([3, 1, 3, 2]),
        np.array([1.5, np.nan, 1.5, 0.0]),
        np.array([True, False, True]),
        np.array(["2024-01-02", "NaT", "2024-01-01"], dtype="datetime64[ns]"),
        np.array([b"x", b"y", b"x"]),
        (1, "1", 2.5, None, float("nan")),
        [],
        iter(["x", "y", "x"]),
    ],
)
def test_factorize_contract(values: object) -> None:
    from intarsia.core import factorize, is_missing

    items = list(values) if not isinstance(values, np.ndarray) else values.tolist()  # type: ignore[call-overload]
    if not isinstance(values, np.ndarray | list | tuple):
        values = iter(items)
    uniques, codes = factorize(values)  # type: ignore[arg-type]
    assert codes.dtype == np.int64
    assert codes.shape == (len(items),)
    assert len({(type(u), u) for u in uniques}) == len(uniques)
    assert sorted(set(codes.tolist()) - {-1}) == list(range(len(uniques)))
    for item, code in zip(items, codes.tolist(), strict=True):
        if code == -1:
            assert is_missing(item) or item != item or str(item) == "NaT"
        else:
            decoded = uniques[code]
            assert decoded == (item.decode() if isinstance(item, bytes) else item) or str(
                decoded
            ) == str(np.datetime64(item, "ns"))


def test_factorize_errors_and_normalizers() -> None:
    from intarsia.core import factorize, normalize_activities, normalize_case_ids

    with pytest.raises(ia.SchemaError, match="one-dimensional"):
        factorize(np.zeros((2, 2)))
    with pytest.raises(ia.SchemaError, match="hashable"):
        factorize([[1], [2]])
    uniques, codes = factorize([2, "b", None, 1, "b", 2])
    labels, remap = normalize_activities(uniques)
    assert labels == ("1", "2", "b")
    assert remap[codes].tolist() == [1, 2, -1, 0, 2, 1]
    ids, remap = normalize_case_ids(uniques)
    assert ids.tolist() == ["1", "2", "b"]
    assert remap[codes].tolist() == [1, 2, -1, 0, 2, 1]
    ids, remap = normalize_case_ids(factorize([10, 2, 10])[0])
    assert ids.dtype == np.int64
    assert ids.tolist() == [2, 10]
    assert normalize_case_ids([])[0].shape == (0,)
    assert normalize_activities([])[0] == ()
    merged, remap = normalize_activities([1, "1"])  # distinct inputs may share a label
    assert merged == ("1",)
    assert remap.tolist() == [0, 0, -1]


# ---------------------------------------------------------------------- counting nouns


@pytest.mark.parametrize(
    ("noun", "plural"),
    [
        ("case", "cases"), ("event", "events"), ("activity", "activities"), ("dependency", "dependencies"),
        ("day", "days"), ("key", "keys"), ("batch", "batches"), ("process", "processes"), ("box", "boxes"),
        ("rule", "rules"), ("parameter", "parameters"), ("run", "runs"), ("arc", "arcs"), ("place", "places"),
        ("index", "indices"), ("analysis", "analyses"), ("vertex", "vertices"), ("criterion", "criteria"),
        ("series", "series"), ("start activity", "start activities"), ("Process", "Processes"),
        ("Activity", "Activities"), ("Index", "Indices"), ("gateway", "gateways"), ("flow", "flows"),
        ("variant", "variants"), ("trace", "traces"), ("entry", "entries"), ("", ""),
    ],
)  # fmt: skip
def test_pluralize(noun: str, plural: str) -> None:
    assert ia.pluralize(noun) == plural


def test_count_noun() -> None:
    assert ia.count_noun(1, "rule") == "1 rule"
    assert ia.count_noun(0, "rule") == "0 rules"
    assert ia.count_noun(2, "parameter") == "2 parameters"
    assert ia.count_noun(1, "activity") == "1 activity"
    assert ia.count_noun(1234567, "activity") == "1,234,567 activities"
    assert ia.count_noun(-1, "step") == "-1 steps"
    assert ia.count_noun(2, "die", "dice") == "2 dice"
    assert ia.count_noun(1, "die", "dice") == "1 die"
    assert ia.count_noun(np.int64(3), "case") == "3 cases"  # type: ignore[arg-type]
    assert ia.count_noun is ia.core.count_noun
    log = ia.EventLog.from_text("a")
    assert (
        repr(log)
        == f"EventLog({ia.count_noun(1, 'case')} · {ia.count_noun(1, 'event')} · {ia.count_noun(1, 'activity')})"
    )


# ---------------------------------------------------------------------- missing activities


def _funnel(log: ia.EventLog, steps: list[str]) -> tuple[str, ...]:
    """Stand-in for a module function: warn, then carry on."""
    return ia.warn_missing_activities(log, steps, where="funnel()")


def test_missing_activity_warns_once_with_suggestions() -> None:
    log = ia.datasets.request_handling()
    with pytest.warns(ia.MissingActivityWarning) as caught:
        unknown = _funnel(log, ["register request", "decdie", "pay compensaton", "decdie", "zzz"])
    assert unknown == ("decdie", "pay compensaton", "zzz")
    assert len(caught) == 1  # one warning for the whole call
    message = str(caught[0].message)
    assert message.startswith(
        "funnel(): activities 'decdie', 'pay compensaton', 'zzz' do not occur in this log"
    )
    assert "are treated as no match" in message
    assert "Did you mean 'decide' or 'pay compensation'?" in message
    assert 'warnings.simplefilter("ignore", ia.MissingActivityWarning)' in message
    assert "with ia.ignore_missing_activities():" in message
    assert caught[0].filename == __file__  # points at the caller of the intarsia function
    assert issubclass(ia.MissingActivityWarning, UserWarning)
    assert not issubclass(ia.MissingActivityWarning, ia.IntarsiaError)


def test_missing_activity_single_name_and_no_close_match() -> None:
    log = ia.EventLog.from_text("abc")
    with pytest.warns(
        ia.MissingActivityWarning, match=r"^activity 'q' does not occur in this log and is treated"
    ) as caught:
        assert ia.warn_missing_activities(log, "q") == ("q",)
    assert "Known: 'a', 'b', 'c'." in str(caught[0].message)
    assert "If it is absent on purpose" in str(caught[0].message)
    with pytest.warns(ia.MissingActivityWarning, match="x1', 'x2', 'x3', 'x4', 'x5' and 2 more"):
        ia.warn_missing_activities(log, [f"x{i}" for i in range(1, 8)])
    with pytest.warns(
        ia.MissingActivityWarning,
        match="resource 'ann' does not occur in the known names.*Did you mean 'anne'",
    ):
        ia.warn_missing_activities(["anne", "bob"], "ann", what="resource")
    with pytest.warns(ia.MissingActivityWarning, match="'d' does not occur"):
        ia.warn_missing_activities(ia.DFG.from_log(log), ["a", "d"])  # anything with .activities


def test_a_source_without_activities_gives_no_ground_to_warn() -> None:
    import warnings

    log = ia.EventLog.from_text("abc")
    emptied = log.filter_cases(np.zeros(log.n_cases, dtype=bool))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # R-001: nothing to compare a name with
        assert ia.warn_missing_activities(ia.EventLog.from_traces([]), "x") == ("x",)
        assert ia.warn_missing_activities(emptied, ["a", "zz"], where="funnel()") == ("a", "zz")
        assert ia.warn_missing_activities([], "x", what="resource") == ("x",)
        assert ia.warn_missing_activities(ia.DFG.from_log(emptied), "a") == ("a",)
    with pytest.warns(ia.MissingActivityWarning, match="'zz'"):
        ia.warn_missing_activities(log, ["a", "zz"])  # a log with activities still warns


def test_known_names_do_not_warn() -> None:
    import warnings

    log = ia.EventLog.from_text("abc")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ia.warn_missing_activities(log, ["a", "b"]) == ()
        assert ia.warn_missing_activities(log, "c") == ()
        assert ia.warn_missing_activities(log, None) == ()
        assert ia.warn_missing_activities(log, [None, "a", None]) == ()
        assert ia.warn_missing_activities(log, []) == ()
        assert ia.warn_missing_activities(log, iter(["a"])) == ()
    with pytest.raises(TypeError, match="got a str"):
        ia.warn_missing_activities("abc", "a")


def test_ignore_missing_activities_suppresses_only_inside_the_block() -> None:
    import warnings

    log = ia.EventLog.from_text("abc")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with ia.ignore_missing_activities():
            assert _funnel(log, ["a", "zz"]) == ("zz",)  # still reported to the caller
            with ia.ignore_missing_activities():  # nests
                assert _funnel(log, ["zz"]) == ("zz",)
            assert _funnel(log, ["zz"]) == ("zz",)
        with pytest.raises(ia.MissingActivityWarning):
            _funnel(log, ["zz"])
        with pytest.raises(RuntimeError), ia.ignore_missing_activities():  # restored after an error
            raise RuntimeError
        with pytest.raises(ia.MissingActivityWarning):
            _funnel(log, ["zz"])


def test_missing_activity_warning_can_be_filtered_exactly() -> None:
    import warnings

    log = ia.EventLog.from_text("abc")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.simplefilter("ignore", ia.MissingActivityWarning)
        assert _funnel(log, ["zz"]) == ("zz",)


def test_ignore_missing_activities_is_per_thread() -> None:
    import threading
    import warnings

    log = ia.EventLog.from_text("abc")
    seen: list[int] = []

    def worker() -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ia.warn_missing_activities(log, "zz")
            seen.append(len(caught))

    with ia.ignore_missing_activities():
        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
    assert seen == [1]  # a thread started inside the block does not inherit it


# ---------------------------------------------------------------------- result objects


class _Check(ia.Result):
    def __init__(self, rows: dict[str, list[object]] | None, fail: bool = False) -> None:
        self.rows, self.fail = rows, fail

    def table(self) -> ia.Table:
        if self.fail:
            raise RuntimeError("no table today")
        return ia.Table(self.rows or {})

    def __repr__(self) -> str:
        return f"Check({ia.count_noun(len((self.rows or {}).get('rule', [])), 'rule')} · <b>&)"


def test_result_shows_summary_and_table() -> None:
    result = _Check({"rule": ["starts <with>", "결제 후 배송"], "holds": [True, False]})
    assert repr(result) == "Check(2 rules · <b>&)"
    assert "\n" not in repr(result)
    text = str(result)
    assert text.splitlines()[0] == repr(result)
    assert text.splitlines()[1:] == str(result.table()).splitlines()
    assert f"{result}" == text
    assert f"{result!r}" == repr(result)
    html_text = result._repr_html_()
    assert html_text.startswith('<div class="intarsia-result"><p ')
    assert "Check(2 rules · &lt;b&gt;&amp;)" in html_text  # the summary is escaped
    assert "starts &lt;with&gt;" in html_text  # and so are the cells
    assert "<b>" not in html_text
    assert result.table()._repr_html_() in html_text
    assert html_text.index("Check(2 rules") < html_text.index("<table")
    assert html_text.endswith("</table></div>")
    assert [repr(r) for r in [result]] == ["Check(2 rules · <b>&)"]  # containers stay one line


def test_result_without_a_usable_table_shows_the_summary_only() -> None:
    for result in (_Check(None), _Check({"rule": ["a"]}, fail=True)):
        assert str(result) == repr(result)
        assert "<table" not in result._repr_html_()
        assert "&lt;b&gt;" in result._repr_html_()

    class Bare(ia.Result):
        table = "not a method"

    bare = Bare()
    assert str(bare) == repr(bare)
    assert bare._repr_html_().count("<table") == 0
    assert ia.Result.__slots__ == ()


def test_result_mixin_combines_with_dataclasses() -> None:
    import dataclasses

    @dataclasses.dataclass(frozen=True, slots=True, repr=False)
    class Fit(ia.Result):
        value: float

        def table(self) -> ia.Table:
            return ia.Table({"metric": ["fitness"], "value": [self.value]})

        def __repr__(self) -> str:
            return f"Fit({self.value:.2f})"

    fit = Fit(0.5)
    assert str(fit) == "Fit(0.50)\nmetric   value\nfitness    0.5\n[1 row × 2 columns]"
    assert fit._repr_html_().count("<table") == 1
    assert not hasattr(fit, "__dict__")


def test_result_helpers_for_classes_that_cannot_inherit() -> None:
    from intarsia.core import result_html, result_text

    table = ia.Table({"a": [1]})
    assert result_text("S(1)", table) == f"S(1)\n{table}"
    assert result_text("S(1)") == result_text("S(1)", ia.Table()) == "S(1)"
    assert (
        result_html("a<b")
        == '<div class="intarsia-result"><p style="margin:0 0 6px 0;font-family:monospace;white-space:pre-wrap">a&lt;b</p></div>'
    )
    assert result_html("x", table).endswith(table._repr_html_() + "</div>")


# ---------------------------------------------------------------------- UTC offsets


def _three_ways(text: str) -> list[object]:
    """Parse through the three paths: a list, a string array, an object array."""
    return [
        ia.to_datetime64([text])[0],
        ia.to_datetime64(np.array([text, "2024-01-02T00:00:00"]))[0],
        ia.to_datetime64(np.array([text, None], dtype=object))[0],
    ]


@pytest.mark.parametrize(
    ("text", "utc"),
    [
        ("2024-01-01T00:00:00Z", "2024-01-01T00:00:00"),
        ("2024-01-01T00:00:00z", "2024-01-01T00:00:00"),
        ("2024-01-01T00:00:00+09", "2023-12-31T15:00:00"),
        ("2024-01-01T00:00:00+0900", "2023-12-31T15:00:00"),
        ("2024-01-01T00:00:00+09:00", "2023-12-31T15:00:00"),
        ("2024-01-01 00:00:00+09:00", "2023-12-31T15:00:00"),
        ("2024-01-01T00:00:00 +09:00", "2023-12-31T15:00:00"),
        ("2024-01-01T00:00:00-05:30", "2024-01-01T05:30:00"),
        ("2024-01-01T00:00:00-23:59", "2024-01-01T23:59:00"),
        ("2024-01-01T00:00:00+00:00", "2024-01-01T00:00:00"),
        ("2024-01-01T00:00:00+09:00:30", "2023-12-31T14:59:30"),
        ("2024-01-01T00:00:00.5-05:00", "2024-01-01T05:00:00.5"),
    ],
)
def test_accepted_utc_offsets(text: str, utc: str) -> None:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _three_ways(text) == [np.datetime64(utc, "ns")] * 3
        assert ia.parse_timestamp(text) == np.datetime64(utc, "ns")


@pytest.mark.parametrize(
    "text",
    [
        "2024-01-01T00:00:00+9",  # one digit
        "2024-01-01T00:00:00+9:00",
        "2024-01-01T00:00:00+090",
        "2024-01-01T00:00:00+12345",
        "2024-01-01T00:00:00+25:00",  # hours of 24 and more
        "2024-01-01T00:00:00+24:00",
        "2024-01-01T00:00:00+09:60",
        "2024-01-01T00:00:00-0",
        "2024-01-01T00:00:00+",
        "2024-01-01T00:00:00 UTC",
        "2024-01-01T00:00:00+KST",
    ],
)
def test_malformed_utc_offsets_raise_and_never_warn(text: str) -> None:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a NumPy warning escaping would fail here
        for values in (
            [text],
            np.array([text, "2024-01-02T00:00:00"]),
            np.array([text, None], dtype=object),
        ):
            with pytest.raises(ia.SchemaError, match="cannot parse") as caught:
                ia.to_datetime64(values)
            assert repr(text) in str(caught.value)
            assert "'+09:00'" in str(caught.value)  # says how an offset is written
        with pytest.raises(ia.SchemaError):
            ia.parse_timestamp(text)
        with pytest.raises(ia.SchemaError):
            ia.EventLog.from_records([{"case_id": 1, "activity": "a", "timestamp": text}])
        many = np.array(["2024-01-01T00:00:00+09:00"] * 50 + [text])
        with pytest.raises(ia.SchemaError, match=r"\(row 50\)"):
            ia.to_datetime64(many)


# ---------------------------------------------------------------------- option errors


def test_option_error_is_an_intarsia_error_and_a_value_error() -> None:
    from intarsia.core import option_error

    assert issubclass(ia.OptionError, ia.IntarsiaError)
    assert issubclass(ia.OptionError, ValueError)
    assert not issubclass(ia.OptionError, TypeError)
    error = option_error("noise", 2, "between 0 and 1", where="inductive()")
    assert type(error) is ia.OptionError
    assert str(error) == "inductive(): option `noise` must be between 0 and 1, got 2"
    assert str(option_error("k", "x" * 200, "short")).endswith("...")
    assert len(str(option_error("k", "x" * 200, "short"))) < 130


def test_check_range() -> None:
    from intarsia.core import check_range

    for fine in (0, 1, 0.5, np.float64(0.3), np.int64(1)):
        check_range(fine, "noise", low=0, high=1)
    check_range(5, "k", low=1, integer=True)
    check_range(np.int32(5), "k", low=1, integer=True)
    check_range(-3.5, "shift")
    cases = [
        ({"low": 0, "high": 1}, 2, "option `noise` must be between 0 and 1, got 2"),
        ({"low": 0, "high": 1}, -0.1, "between 0 and 1, got -0.1"),
        ({"low": 0, "high": 1}, float("nan"), "between 0 and 1, got nan"),
        ({"low": 0, "high": 1, "low_open": True}, 0, "above 0 and at most 1, got 0"),
        ({"low": 0, "high": 1, "high_open": True}, 1, "at least 0 and below 1, got 1"),
        ({"low": 1}, 0, "at least 1, got 0"),
        ({"low": 0, "low_open": True}, 0, "above 0, got 0"),
        ({"high": 10}, 11, "at most 10, got 11"),
        ({"high": 10, "high_open": True}, 10, "below 10, got 10"),
        ({}, float("inf"), "must be finite, got inf"),
        ({"low": 1, "integer": True}, 0, "an integer of at least 1, got 0"),
        ({"low": 1, "high": 5, "integer": True}, 9, "an integer between 1 and 5, got 9"),
    ]
    for options, value, text in cases:
        with pytest.raises(ia.OptionError) as caught:
            check_range(value, "noise", **options)  # type: ignore[arg-type]
        assert str(caught.value).endswith(text), str(caught.value)
    with pytest.raises(ia.OptionError, match=r"^f\(\): option `noise`"):
        check_range(2, "noise", low=0, high=1, where="f()")
    for wrong, options in (
        ("0.5", {}),
        (None, {}),
        (True, {}),
        ([1], {}),
        (1.0, {"integer": True}),
    ):
        with pytest.raises(
            ia.PieceError, match="option `noise` must be (a number|an integer), got"
        ):
            check_range(wrong, "noise", low=0, high=1, **options)  # type: ignore[arg-type]


def test_check_choice() -> None:
    from intarsia.core import check_choice

    check_choice("mean", ("mean", "median"), "metric")
    check_choice(None, (None, "auto"), "engine")
    check_choice(3, [1, 2, 3], "k")
    with pytest.raises(ia.OptionError) as caught:
        check_choice("medain", ("mean", "median"), "metric", where="bottlenecks()")
    assert str(caught.value) == (
        "bottlenecks(): option `metric` must be one of 'mean', 'median', got 'medain'. "
        "Did you mean 'median'?"
    )
    with pytest.raises(ia.OptionError, match=r"one of 'a', 'b', got 'zzz'$"):
        check_choice("zzz", iter(["a", "b"]), "how")
    with pytest.raises(ia.OptionError, match="got 4$"):
        check_choice(4, [1, 2, 3], "k")
    with pytest.raises(ia.OptionError):
        check_choice(np.array([1, 2]), ["a"], "how")  # not comparable: not a choice


def test_core_raises_intarsia_errors_for_bad_arguments() -> None:
    log = ia.EventLog.from_text("abc*4, ab")
    for call in (
        lambda: log.sample(frac=7),
        lambda: log.sample(2, frac=0.5),
        lambda: log.sample(99),
        lambda: ia.concat([]),
        lambda: ia.loop("a").language(max_loops=-1),
        lambda: ia.EventLog.from_columns({"case_id": [1], "activity": ["a"]}, missing="keep"),  # type: ignore[arg-type]
    ):
        with pytest.raises(ia.OptionError) as caught:
            call()
        assert isinstance(caught.value, ValueError)
    for call in (
        lambda: ia.parse_duration(True),
        lambda: ia.parse_duration([1]),  # type: ignore[arg-type]
        lambda: ia.to_seconds(np.array([1.0])),
        lambda: ia.as_rng("seed"),  # type: ignore[arg-type]
        lambda: ia.EventLog(),
        lambda: ia.EventLog.from_text(5),  # type: ignore[arg-type]
        lambda: log.map_activities(5),  # type: ignore[arg-type]
        lambda: log.trace(),
        lambda: log.trace("x"),  # type: ignore[call-overload]
        lambda: ia.concat([log, 3]),  # type: ignore[list-item]
        lambda: ia.ProcessTree.parse(5),  # type: ignore[arg-type]
        lambda: ia.warn_missing_activities("abc", "a"),
    ):
        with pytest.raises(ia.PieceError) as caught:
            call()
        assert isinstance(caught.value, TypeError)
    with pytest.raises(
        ia.OptionError,
        match=r"from_columns\(\): option `missing` must be 'error' or 'drop', got 'keep'",
    ):
        ia.EventLog.from_columns({"case_id": [1], "activity": ["a"]}, missing="keep")  # type: ignore[arg-type]


def test_no_raw_value_or_type_errors_in_core_and_models() -> None:
    import ast
    from pathlib import Path

    root = Path(ia.__file__).parent
    found = []
    for path in [*(root / "core").rglob("*.py"), *(root / "models").rglob("*.py")]:
        if path.name == "bpmn.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
                name = getattr(node.exc.func, "id", "")
                if name in ("ValueError", "TypeError"):
                    found.append(f"{path.name}:{node.lineno}")
    # The two in time.py are raised and caught inside the offset parser.
    assert [f for f in found if not f.startswith("time.py")] == []
    assert len(found) <= 2


# ---------------------------------------------------------------------- arrays handed out


def test_read_only_and_friends() -> None:
    from intarsia.core import nested_lists, object_array, read_only

    mine = np.arange(4)
    shown = read_only(mine)
    assert not shown.flags.writeable
    assert mine.flags.writeable  # the caller's array is not frozen
    assert np.shares_memory(shown, mine)
    assert read_only(shown) is shown
    with pytest.raises(ValueError, match="read-only"):
        shown[0] = 9
    cells = object_array([("a", "b"), ("c", "d")])
    assert cells.shape == (2,)
    assert cells.dtype == object
    assert object_array([]).shape == (0,)
    assert nested_lists(object_array([("a", "b"), None, 3, "x"])) == [["a", "b"], None, 3, "x"]
    assert nested_lists(np.array([1, 2])) == [1, 2]


def test_arrays_handed_out_by_core_and_models_are_read_only() -> None:
    log = ia.datasets.request_handling()
    timed = log.with_column("began", log.timestamps).with_roles(start_timestamp="began")
    dfg = ia.DFG.from_log(timed)
    arrays = {
        "case_durations()": log.case_durations(),
        "case_durations() with starts": timed.case_durations(),
        "matrix()": dfg.matrix(),
        "matrix(mean_duration)": dfg.matrix("mean_duration"),
        "case_ids": log.case_ids,
        "offsets": log.offsets,
        "case_lengths": log.case_lengths,
        "case_index": log.case_index,
        "positions": log.positions,
        "activity_codes": log.activity_codes,
        "labels": log.labels,
        "timestamps": log.timestamps,
        "start_timestamps": timed.start_timestamps,
        "resources": log.resources,
        "variant_index": log.variant_index,
        "variant_codes[0]": log.variant_codes[0],
        "trace timestamps": log.trace(0).timestamps,
        "trace codes": log.trace(0).activity_codes,
        "trace column": log.trace(0)["cost"],
        **{f"column {name}": log[name] for name in log.columns},
        **{f"case attr {name}": log.case_attr(name) for name in log.case_columns},
        **{f"to_columns {name}": arr for name, arr in log.to_columns(case_attributes=True).items()},
        **{f"variants {name}": log.variants()[name] for name in log.variants().columns},
        **{f"describe {name}": log.describe()[name] for name in log.describe().columns},
        **{f"edges {name}": dfg.to_table()[name] for name in dfg.to_table().columns},
        **{f"nodes {name}": dfg.node_table()[name] for name in dfg.node_table().columns},
    }
    writable = [name for name, arr in arrays.items() if arr.flags.writeable]
    assert writable == []
    durations = log.case_durations()
    with pytest.raises(ValueError, match="read-only"):
        durations[0] = 0.0
    assert durations.copy().flags.writeable  # how a user changes values
    for converted in (ia.to_datetime64(["2024-01-01"]), ia.to_seconds(np.diff(log.timestamps))):
        assert converted.flags.writeable  # converters return arrays the caller owns


_FINE = "2024-01-01T00:00:00.123456789"
_FINE_NS = 1_704_067_200_123_456_789


@pytest.mark.parametrize(
    ("text", "want"),
    [
        (_FINE, _FINE_NS),
        ("2024-01-01 00:00:00.123456789", _FINE_NS),
        ("2024-01-01T00:00:00,123456789", _FINE_NS),
        ("2024-01-01T09:00:00.123456789+09:00", _FINE_NS),
        ("2024-01-01T00:00:00.123456789Z", _FINE_NS),
        ("2024-01-01T00:00:00.1234567", _FINE_NS - 89),
        ("2024-01-01T00:00:00.123456", _FINE_NS - 789),
        ("2024-01-01T00:00:00.1", 1_704_067_200_100_000_000),
        ("1969-12-31T23:59:59.999999999", -1),
    ],
)
def test_nanoseconds_survive_on_every_path(text: str, want: int) -> None:
    import datetime as dt

    def ns(values: object) -> int:
        return int(ia.to_datetime64(values).astype("datetime64[ns]").astype(np.int64)[0])  # type: ignore[arg-type]

    got = {
        "list": ns([text]),
        "tuple": ns((text,)),
        "string array": ns(np.array([text])),
        "object array": ns(np.array([text], dtype=object)),
        "mixed object array": ns(np.array([text, dt.datetime(2024, 1, 1)], dtype=object)),
        "list with None": ns([text, None]),
        "parse_timestamp": int(ia.parse_timestamp(text).astype("datetime64[ns]").astype(np.int64)),
    }
    assert got == dict.fromkeys(got, want)


def test_the_same_data_gives_the_same_log_in_every_container() -> None:
    stamps = [_FINE, "2024-01-01T00:00:01.000000001", "2024-01-01T09:00:02.999999999+09:00"]
    cases, acts = [1, 1, 1], ["a", "b", "c"]
    logs = {
        "lists": ia.EventLog.from_columns(
            {"case_id": cases, "activity": acts, "timestamp": stamps}
        ),
        "string array": ia.EventLog.from_columns(
            {"case_id": cases, "activity": acts, "timestamp": np.array(stamps)}
        ),
        "object array": ia.EventLog.from_columns(
            {"case_id": cases, "activity": acts, "timestamp": np.array(stamps, dtype=object)}
        ),
        "records": ia.EventLog.from_records(
            [
                {"case_id": c, "activity": a, "timestamp": t}
                for c, a, t in zip(cases, acts, stamps, strict=True)
            ]
        ),
    }
    try:
        import pandas as pd
    except ImportError:  # pragma: no cover - NumPy-only environment
        pass
    else:
        frame = pd.DataFrame({"case_id": cases, "activity": acts, "timestamp": stamps})
        logs["pandas strings"] = ia.as_log(frame)
    first = logs["lists"]
    assert first.timestamps.astype(np.int64).tolist() == [
        _FINE_NS,
        _FINE_NS - 123_456_789 + 1_000_000_001,
        _FINE_NS - 123_456_789 + 2_999_999_999,
    ]
    for name, log in logs.items():
        assert log.equals(first), name
        assert log.fingerprint() == first.fingerprint(), name
