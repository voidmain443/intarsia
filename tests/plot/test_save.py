"""``intarsia.plot.save``: one way to write any picture to a file."""

from __future__ import annotations

import pathlib
import warnings

import pytest

import intarsia as ia
from intarsia.viz import RenderError


@pytest.fixture
def log() -> ia.EventLog:
    return ia.datasets.request_handling()


def test_a_diagram_by_its_suffix(log: ia.EventLog, tmp_path: pathlib.Path) -> None:
    diagram = ia.plot.process_map(log)
    svg = ia.plot.save(diagram, tmp_path / "map.svg")
    assert svg == tmp_path / "map.svg"
    assert svg.read_text(encoding="utf-8") == diagram.to_svg()
    page = ia.plot.save(diagram, tmp_path / "map.html")
    assert page.read_text(encoding="utf-8").lstrip().lower().startswith("<!doctype html")


def test_the_last_step_of_a_pipeline_returns_the_path(
    log: ia.EventLog, tmp_path: pathlib.Path
) -> None:
    target = tmp_path / "tree.svg"
    written = log | ia.discover.inductive() | ia.plot.process_tree() | ia.plot.save(path=target)
    assert written == target
    assert target.read_text(encoding="utf-8").startswith("<svg")
    assert ia.plot.save(ia.plot.process_map(log), path=str(tmp_path / "again.svg")).exists()


def test_an_animation_and_an_interactive_view(log: ia.EventLog, tmp_path: pathlib.Path) -> None:
    animation = ia.plot.animate(log)
    assert "<animateMotion" in ia.plot.save(animation, tmp_path / "a.svg").read_text(
        encoding="utf-8"
    )
    assert "<script" in ia.plot.save(animation, tmp_path / "a.html").read_text(encoding="utf-8")
    view = ia.plot.process_map(log).interactive()
    assert "<script" in ia.plot.save(view, tmp_path / "view.html").read_text(encoding="utf-8")
    with pytest.raises(RenderError, match="html"):
        ia.plot.save(view, tmp_path / "view.png")


def test_what_cannot_be_saved_is_explained(log: ia.EventLog, tmp_path: pathlib.Path) -> None:
    with pytest.raises(RenderError, match="int"):
        ia.plot.save(3, tmp_path / "x.png")
    with pytest.raises(RenderError, match=r"\.svg, \.png or \.pdf"):
        ia.plot.save(ia.plot.process_map(log), tmp_path / "x.gif")


PNG = b"\x89PNG\r\n\x1a\n"


def test_a_chart_is_saved_with_the_theme_and_closed(
    log: ia.EventLog, tmp_path: pathlib.Path
) -> None:
    plt = pytest.importorskip("matplotlib.pyplot")
    before = set(plt.get_fignums())
    written = log | ia.plot.dotted_chart() | ia.plot.save(path=tmp_path / "dotted.png")
    assert written.read_bytes().startswith(PNG)
    assert set(plt.get_fignums()) == before  # the figure of the chart is closed


def test_charts_in_a_loop_leave_no_figures(log: ia.EventLog, tmp_path: pathlib.Path) -> None:
    plt = pytest.importorskip("matplotlib.pyplot")
    before = set(plt.get_fignums())
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # "More than 20 figures have been opened"
        for i in range(25):
            ia.plot.save(ia.plot.dotted_chart(log), tmp_path / f"v{i}.png", dpi=40)
    assert set(plt.get_fignums()) == before


def test_close_false_keeps_the_figure(log: ia.EventLog, tmp_path: pathlib.Path) -> None:
    plt = pytest.importorskip("matplotlib.pyplot")
    ax = ia.plot.dotted_chart(log)
    try:
        ia.plot.save(ax, tmp_path / "keep.pdf", close=False)
        assert plt.fignum_exists(ax.figure.number)
        assert (tmp_path / "keep.pdf").read_bytes().startswith(b"%PDF")
    finally:
        plt.close(ax.figure)


def test_a_figure_and_a_diagram_on_axes(log: ia.EventLog, tmp_path: pathlib.Path) -> None:
    plt = pytest.importorskip("matplotlib.pyplot")
    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 7.5))
    ia.plot.process_map(log, ax=left)
    ia.plot.dotted_chart(log, ax=right)
    assert ia.plot.save(figure, tmp_path / "both.png", dpi=50).read_bytes().startswith(PNG)
    assert not plt.fignum_exists(figure.number)


def test_chart_svg_is_reproducible(log: ia.EventLog, tmp_path: pathlib.Path) -> None:
    pytest.importorskip("matplotlib")
    first = ia.plot.save(ia.plot.dotted_chart(log), tmp_path / "a.svg").read_bytes()
    second = ia.plot.save(ia.plot.dotted_chart(log), tmp_path / "b.svg").read_bytes()
    assert first == second
