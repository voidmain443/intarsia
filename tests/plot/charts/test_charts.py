"""Every chart: runs, draws where it is told to, and leaves the rest of matplotlib alone."""

from __future__ import annotations

import io
import subprocess
import sys
import time
import warnings
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("matplotlib")

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

import intarsia as ia
from intarsia.plot import charts as c
from intarsia.viz import _mpl as backend
from intarsia.viz import available_themes, get_theme
from intarsia.viz import theme as use_theme

TOY = ia.datasets.request_handling()
ORDER_ONLY = ia.datasets.simple("L2")
STEPS = ["register request", "check ticket", "decide"]
EFFECTS = ia.Table(
    {
        "label": ["a", "b", "c"],
        "estimate": [0.3, -0.1, 1.0],
        "low": [0.1, -0.4, -0.5],
        "high": [0.5, 0.2, 2.5],
    }
)

# name -> (chart of a log, log it can draw without timestamps or None)
OF_LOG: dict[str, tuple[Callable[..., Any], bool]] = {
    "dotted": (lambda log, **k: c.dotted_chart(log, **k), False),
    "dotted_index": (lambda log, **k: c.dotted_chart(log, x="index", **k), True),
    "dotted_elapsed": (lambda log, **k: c.dotted_chart(log, x="elapsed", y="case", **k), False),
    "dotted_duration": (lambda log, **k: c.dotted_chart(log, x="index", y="duration", **k), False),
    "variants": (lambda log, **k: c.variants_chart(log, **k), True),
    "duration": (lambda log, **k: c.duration_chart(log, **k), False),
    "length": (lambda log, **k: c.duration_chart(log, value="length", **k), True),
    "length_ecdf": (lambda log, **k: c.duration_chart(log, value="length", kind="ecdf", **k), True),
    "length_box": (lambda log, **k: c.duration_chart(log, value="length", kind="box", **k), True),
    "violin": (lambda log, **k: c.duration_chart(log, kind="violin", log_scale=True, **k), False),
    "activity": (lambda log, **k: c.activity_chart(log, **k), True),
    "bottleneck": (lambda log, **k: c.bottleneck_chart(log, **k), False),
    "sojourn": (
        lambda log, **k: c.bottleneck_chart(log, by="activity", metric="sojourn", **k),
        False,
    ),
    "events": (lambda log, **k: c.timeseries_chart(log, **k), False),
    "cases": (
        lambda log, **k: c.timeseries_chart(log, metric=["arrivals", "throughput", "active"], **k),
        False,
    ),
    "smooth": (lambda log, **k: c.timeseries_chart(log, every="1h", smooth=5, **k), False),
    "weekday_hour": (lambda log, **k: c.weekday_hour_heatmap(log, **k), False),
    "spectrum": (lambda log, **k: c.performance_spectrum(log, **k), False),
    "funnel": (lambda log, **k: c.funnel_chart(log, steps=log.activities[:3], **k), True),
    "matrix": (lambda log, **k: c.matrix_chart(log, **k), True),
    "footprint": (lambda log, **k: c.matrix_chart(ia.discover.footprints(log), **k), True),
    "timeline": (lambda log, **k: c.timeline_chart(log, **k), False),
}
OTHER: dict[str, Callable[..., Any]] = {
    "resources": lambda **k: c.matrix_chart(ia.org.resource_activity_matrix(TOY), **k),
    "forest": lambda **k: c.forest_chart(EFFECTS, **k),
    "compare": lambda **k: c.compare_distributions([1, 2, 3], [2, 3, 9], **k),
    "compare_histogram": lambda **k: c.compare_distributions(
        [1, 2, 3], [2, 3, 9], kind="histogram", unit="number", **k
    ),
    "funnel_by": lambda **k: c.funnel_chart(TOY, steps=STEPS, by="tier", **k),
    "histogram_by": lambda **k: c.duration_chart(TOY, by="tier", **k),
    "ecdf_by": lambda **k: c.duration_chart(TOY, by="tier", kind="ecdf", **k),
    "violin_by": lambda **k: c.duration_chart(TOY, by="tier", kind="violin", **k),
    "lanes": lambda **k: c.dotted_chart(TOY, y="resource", color_by="cost", **k),
}
ALL: dict[str, Callable[..., Any]] = {
    **{name: partial(f, TOY) for name, (f, _) in OF_LOG.items()},
    **OTHER,
}


@pytest.fixture(autouse=True)
def _clean() -> Iterator[None]:
    c.reset_colors()
    yield
    plt.close("all")


def png(figure: Any) -> bytes:
    out = io.BytesIO()
    figure.savefig(out, format="png", dpi=50, metadata={"Software": None})
    return out.getvalue()


@pytest.mark.parametrize("name", ALL)
def test_new_figure(name: str) -> None:
    before = dict(mpl.rcParams)
    mine = plt.figure()
    ax = ALL[name]()
    assert isinstance(ax, Axes)
    assert ax.figure is not mine
    assert len(plt.get_fignums()) == 2
    assert dict(mpl.rcParams) == before
    assert ax.get_title(loc="left")
    figure = ax.figure
    figure.canvas.draw()
    # Nothing sticks out of a figure the chart made itself.
    box, page = ax.get_tightbbox(), figure.bbox
    assert box is not None
    assert box.x0 >= page.x0 - 1
    assert box.y0 >= page.y0 - 1
    assert box.x1 <= page.x1 + 1
    assert box.y1 <= page.y1 + 1


@pytest.mark.parametrize("name", ALL)
def test_given_axes(name: str) -> None:
    figure, (left, right) = plt.subplots(1, 2)
    other = plt.figure()
    place = left.get_position(original=True).bounds
    before = dict(mpl.rcParams)
    assert ALL[name](ax=left) is left
    assert plt.gcf() is other
    assert len(plt.get_fignums()) == 2
    assert figure.axes == [left, right]
    assert left.get_position(original=True).bounds == place
    assert not right.has_data()
    assert dict(mpl.rcParams) == before
    figure.canvas.draw()


@pytest.mark.parametrize("name", OF_LOG)
def test_order_only_log(name: str) -> None:
    chart, works = OF_LOG[name]
    if works:
        png(chart(ORDER_ONLY).figure)
        return
    with pytest.raises(ia.MissingRoleError, match="timestamp"):
        chart(ORDER_ONLY)
    assert not plt.get_fignums(), "a failed chart must not leave a figure behind"


@pytest.mark.parametrize("name", OF_LOG)
def test_empty_log(name: str) -> None:
    empty = TOY.filter_cases(np.zeros(TOY.n_cases, dtype=bool))
    if name in ("funnel", "footprint"):
        pytest.skip("the subject is built from the activities of the log")
    with pytest.raises(ia.EmptyLogError):
        OF_LOG[name][0](empty)
    assert not plt.get_fignums()


@pytest.mark.parametrize("name", OF_LOG)
@pytest.mark.parametrize(
    ("kind", "log"),
    [
        ("one event", ia.EventLog.from_text("a", start="2024-01-01", step="1h")),
        ("no time passes", ia.EventLog.from_text("ab*3", start="2024-01-01", step="0s")),
        ("years", ia.EventLog.from_text("aaab, b", start="2024-01-01", step="400d")),
    ],
    ids=lambda value: value if isinstance(value, str) else "log",
)
def test_degenerate_logs(name: str, kind: str, log: ia.EventLog) -> None:
    # What such a log does not contain is reported, everything else is drawn.
    lacking = {
        "one event": {"spectrum", "bottleneck", "sojourn", "violin"},
        "no time passes": {"violin"},
        "years": set(),
    }[kind]
    if name in lacking:
        with pytest.raises(ia.IntarsiaError):
            OF_LOG[name][0](log)
    else:
        png(OF_LOG[name][0](log).figure)


@pytest.mark.parametrize("name", ALL)
def test_themes_differ(name: str) -> None:
    images = []
    for theme in available_themes():
        c.reset_colors()
        ax = ALL[name](theme=theme)
        assert mpl.colors.to_hex(ax.get_facecolor()) == get_theme(theme).background
        images.append(png(ax.figure))
    assert len(set(images)) == 3


def test_current_theme_is_used() -> None:
    with use_theme("dark"):
        ax = c.activity_chart(TOY)
    assert mpl.colors.to_hex(ax.figure.get_facecolor()) == get_theme("dark").background


def test_summary_figure() -> None:
    before = dict(mpl.rcParams)
    figure = c.summary_figure(TOY)
    assert isinstance(figure, Figure)
    assert len(figure.axes) == 6
    assert len(plt.get_fignums()) == 1
    assert dict(mpl.rcParams) == before
    texts = {t.get_text() for t in figure.texts}
    assert {"6", "cases", "42", "events", "2d 16h"} <= texts
    order_only = c.summary_figure(ORDER_ONLY, theme="dark", title="L2")
    assert len(order_only.axes) == 3
    assert png(order_only)


@pytest.mark.needs_korean_font
@pytest.mark.parametrize("font", [None, ("DejaVu Sans",)], ids=["theme", "font without Korean"])
def test_hangul_draws_without_missing_glyphs(font: tuple[str, ...] | None) -> None:
    names = {a: f"활동 {i} 확인" for i, a in enumerate(TOY.activities)}
    log = TOY.map_activities(names)
    look = get_theme("light") if font is None else get_theme("light").replace(font=font)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for chart, _ in OF_LOG.values():
            png(chart(log, theme=look, title="업무").figure)
            plt.close("all")
        png(c.summary_figure(log, title="업무 개요", theme=look))


@pytest.fixture
def only_dejavu(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A machine whose only font is the one inside matplotlib."""
    backend.clear_font_caches()
    only = {"DejaVu Sans": backend.installed_fonts()["DejaVu Sans"]}
    with monkeypatch.context() as patch:
        patch.setattr(backend, "installed_fonts", lambda: only)
        patch.setattr(backend, "system_font_files", list)
        yield
    backend.clear_font_caches()


@pytest.mark.usefixtures("only_dejavu")
def test_a_missing_font_gives_one_warning_of_ours(tmp_path: Path) -> None:
    log = ia.EventLog.from_text("접수 심사 종료, 접수 종료", start="2024-01-01")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", "More than 20 figures", RuntimeWarning)
        before = list(warnings.filters)
        axes = [chart(log) for chart, _ in OF_LOG.values()]
        figure = c.summary_figure(log, title="업무 개요")
        assert warnings.filters == before
        ia.plot.save(axes[0], tmp_path / "chart.png")
        assert warnings.filters == before
        assert [str(w.message)[:58] for w in caught] == [
            "No font that matplotlib can use draws Korean characters (f"
        ]
        # A figure that the user draws is out of our hands: matplotlib speaks for itself.
        png(figure)
        assert all("missing from" in str(w.message) for w in caught[1:])
        assert len(caught) > 1
    assert any("접수" in text.get_text() for text in figure.axes[0].texts)


@pytest.mark.usefixtures("only_dejavu")
def test_other_glyph_warnings_are_not_hidden(tmp_path: Path) -> None:
    c.activity_chart(ia.EventLog.from_text("ab")).set_title("ไทย")
    with pytest.warns(UserWarning, match="missing from"):
        ia.plot.save(plt.gcf(), tmp_path / "chart.png")


def test_charts_without_missing_characters_leave_the_filters_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(backend, "warnings", None)  # any use would fail
    assert c.variants_chart(TOY).get_title(loc="left")


def test_labels_are_never_formulas() -> None:
    log = ia.EventLog.from_traces([["pay $5 and $x_1", "a^b", "50% \\frac"]] * 3)
    for chart in (c.variants_chart, c.activity_chart, c.matrix_chart):
        png(chart(log).figure)
    ax = c.activity_chart(log)
    assert not any(label.get_parse_math() for label in ax.get_yticklabels())


def test_vector_output() -> None:
    for name in ("variants", "dotted", "weekday_hour"):
        for kind in ("svg", "pdf"):
            out = io.BytesIO()
            ALL[name]().figure.savefig(out, format=kind)
            assert out.tell() > 1000


def test_charts_are_pieces() -> None:
    ax = TOY | ia.filters.top_variants(k=2) | c.variants_chart(k=1, theme="dark")
    assert isinstance(ax, Axes)


def test_titles() -> None:
    ax = c.activity_chart(TOY, title="Mine", subtitle="")
    assert ax.get_title(loc="left") == "Mine"
    assert "42 events in 6 cases" not in [t.get_text() for t in ax.texts]
    assert c.activity_chart(TOY, title="").get_title(loc="left") == ""


def test_figsize() -> None:
    assert c.variants_chart(TOY, figsize=(7, 5)).figure.get_size_inches().tolist() == [7, 5]


@pytest.mark.parametrize(
    "call",
    [
        lambda: c.dotted_chart(TOY, x="nope"),  # type: ignore[arg-type]
        lambda: c.dotted_chart(TOY, y="nope"),
        lambda: c.dotted_chart(TOY, color_by="nope"),
        lambda: c.dotted_chart([1]),  # type: ignore[arg-type]
        lambda: c.variants_chart(TOY, k=0),
        lambda: c.variants_chart(ia.Table({"x": [1]})),
        lambda: c.variants_chart(TOY, ax=3),  # type: ignore[arg-type]
        lambda: c.duration_chart(TOY, value="channel"),
        lambda: c.duration_chart(TOY, value="nope"),
        lambda: c.duration_chart(TOY, by="nope"),
        lambda: c.bottleneck_chart(TOY, metric="service"),
        lambda: c.timeseries_chart(TOY, metric=["events", "active"]),
        lambda: c.timeseries_chart(TOY, metric=[]),
        lambda: c.timeline_chart(TOY, cases=[99]),
        lambda: c.performance_spectrum(TOY, steps=["decide"]),
        lambda: c.performance_spectrum(TOY, steps=["decide", "register request"]),
        lambda: c.funnel_chart(TOY),
        lambda: c.matrix_chart(np.zeros(3)),
        lambda: c.matrix_chart(np.zeros((2, 2)), rows=["a"]),
        lambda: c.forest_chart(EFFECTS, low="nope"),
        lambda: c.forest_chart(EFFECTS.rename({"low": "high", "high": "low"})),
        lambda: c.compare_distributions([], [1]),
        lambda: c.activity_chart(TOY, color_by="resource"),  # type: ignore[arg-type]
        lambda: c.activity_chart(TOY, color_by="activity", color="red"),
        lambda: c.duration_chart([1, 2], by="tier"),
        lambda: c.duration_chart(["a", "b"]),
        lambda: c.compare_distributions([1], [1], labels=("a", "a")),
    ],
)
def test_wrong_arguments(call: Callable[[], object]) -> None:
    with pytest.raises(ia.IntarsiaError):
        call()


@pytest.mark.parametrize(
    ("call", "error"),
    [
        (lambda: c.activity_chart(TOY, metric="evnts"), ia.OptionError),  # type: ignore[arg-type]
        (lambda: c.variants_chart(TOY, k=0), ia.OptionError),
        (lambda: c.variants_chart(3), ia.PieceError),  # type: ignore[call-overload]
        (lambda: c.activity_chart(ia.Table({"activity": ["a"]})), ia.ColumnNotFoundError),
    ],
)
def test_kinds_of_errors(call: Callable[[], object], error: type[Exception]) -> None:
    with pytest.raises(error):
        call()


def test_a_missing_column_names_what_is_needed() -> None:
    with pytest.raises(ia.ColumnNotFoundError, match="columns 'variant', 'cases'.*: 'cases'"):
        c.variants_chart(ia.Table({"variant": [("a",)], "n": [1]}))


def test_unknown_activities_are_reported_once() -> None:
    steps = ["register request", "decied"]
    for by in (None, "tier"):
        with pytest.warns(ia.MissingActivityWarning, match="decide") as caught:
            c.funnel_chart(TOY, steps=steps, by=by)
        assert len(caught) == 1
    with pytest.warns(ia.MissingActivityWarning, match="nope"):
        c.performance_spectrum(TOY, steps=["check ticket", "decide", "nope"])


def test_summary_of_cases_with_one_event() -> None:
    log = ia.EventLog.from_text("a*3, b", start="2024-01-01")
    figure = c.summary_figure(log)
    assert len(figure.axes) == 6
    assert png(figure)
    assert "no transitions in this log" in {t.get_text() for ax in figure.axes for t in ax.texts}


def test_import_does_not_need_matplotlib() -> None:
    code = (
        "import sys; import intarsia.plot.charts as c\n"
        "assert 'matplotlib' not in sys.modules\n"
        "assert c.activity_colors(['a'])\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# ---------------------------------------------------------------------- speed


def test_dotted_chart_with_a_million_events() -> None:
    n, r = 1_000_000, np.random.default_rng(0)
    case = np.sort(r.integers(0, 100_000, n))
    at = case * 60 + r.integers(0, 10**6, n)
    log = ia.EventLog.from_columns(
        {
            "case_id": case,
            "activity": np.array([f"step {i}" for i in range(12)])[r.integers(0, 12, n)],
            "timestamp": np.datetime64("2024-01-01", "s") + at.astype("timedelta64[s]"),
        }
    )
    start = time.perf_counter()
    ax = c.dotted_chart(log)
    png(ax.figure)
    took = time.perf_counter() - start
    print(f"dotted_chart, 1,000,000 events: {took:.1f}s")
    assert sum(len(line.get_xdata()) for line in ax.lines) == n
    assert all(line.get_rasterized() for line in ax.lines)
    assert took < 30


def test_variants_chart_with_ten_thousand_variants() -> None:
    r = np.random.default_rng(0)
    traces = [[f"a{x}" for x in r.integers(0, 20, 15)] for _ in range(12_000)]
    log = ia.EventLog.from_traces(traces)
    assert log.variants().n_rows > 10_000
    start = time.perf_counter()
    png(c.variants_chart(log).figure)
    took = time.perf_counter() - start
    print(f"variants_chart, {log.variants().n_rows:,} variants: {took:.1f}s")
    assert took < 20
