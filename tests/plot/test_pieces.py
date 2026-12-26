"""Every drawing is a piece, is typed by its ``ax`` and is listed by ``intarsia.plot``."""

from __future__ import annotations

import importlib
import inspect
import os
import pathlib
import pickle
import subprocess
import sys
from typing import Any

import pytest

import intarsia as ia
from intarsia.core import Piece
from intarsia.viz import Diagram

HERE = pathlib.Path(__file__).parent


def subjects() -> dict[str, Any]:
    log = ia.datasets.request_handling()
    tree = ia.discover.inductive(log)
    return {
        "process_map": log,
        "difference_map": ia.datasets.ab_test_example(n_cases=300),
        "process_tree": tree,
        "petri_net": ia.convert.to_petri(tree),
        "bpmn": ia.convert.to_bpmn(tree),
        "network": {("a", "b"): 3.0, ("b", "c"): 1.0},
    }


DRAWINGS = ["process_map", "difference_map", "process_tree", "petri_net", "bpmn", "network"]


@pytest.mark.parametrize("name", DRAWINGS)
def test_every_drawing_is_a_piece(name: str) -> None:
    draw = getattr(ia.plot, name)
    subject = subjects()[name]
    eager = draw(subject)
    assert isinstance(eager, Diagram)
    step = draw(title="A title")
    assert isinstance(step, Piece)
    piped = subject | step
    assert isinstance(piped, Diagram)
    assert piped.to_svg() == draw(subject, title="A title").to_svg()
    assert name in repr(step)
    again = pickle.loads(pickle.dumps(step))
    assert (subject | again).to_svg() == piped.to_svg()


def test_a_pipeline_ends_in_a_drawing() -> None:
    log = ia.datasets.request_handling()
    flow = ia.discover.inductive() | ia.plot.process_tree()
    assert isinstance(log | flow, Diagram)
    assert isinstance(log | ia.discover.alpha() | ia.plot.petri_net(), Diagram)


@pytest.mark.parametrize("name", DRAWINGS)
def test_with_ax_a_drawing_returns_the_axes(name: str) -> None:
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    draw = getattr(ia.plot, name)
    subject = subjects()[name]
    ax = Figure(figsize=(24, 16)).add_subplot()
    assert draw(subject, ax=ax) is ax
    other = Figure(figsize=(24, 16)).add_subplot()
    assert (subject | draw(ax=other)) is other


@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("_map", "process_map"),
        ("_difference", "difference_map"),
        ("_tree", "process_tree"),
        ("_petri", "petri_net"),
        ("_bpmn", "bpmn"),
        ("_network", "network"),
    ],
)
def test_the_typed_options_are_the_real_options(module: str, name: str) -> None:
    """The overloads promise exactly the keywords the function takes."""
    source = importlib.import_module(f"intarsia.plot.{module}")
    options = next(
        value
        for key, value in vars(source).items()
        if key.endswith("Options") and key.lower().lstrip("_") == name.replace("_", "") + "options"
    )
    parameters = inspect.signature(getattr(ia.plot, name)).parameters
    keywords = {
        key for key, p in parameters.items() if p.kind is inspect.Parameter.KEYWORD_ONLY
    } - {"ax", "other"}
    assert set(options.__annotations__) == keywords


@pytest.mark.skipif(
    not os.environ.get("INTARSIA_TYPECHECK"),
    reason="runs mypy --strict on a script (slow); set INTARSIA_TYPECHECK=1",
)
def test_mypy_reads_the_return_types(tmp_path: pathlib.Path) -> None:
    pytest.importorskip("mypy")
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--strict",
            "--cache-dir",
            str(tmp_path / "cache"),
            str(HERE / "typed_drawings.py"),
        ],
        capture_output=True,
        text=True,
        encoding="locale",
        check=False,
    )
    errors = [line for line in done.stdout.splitlines() if ": error:" in line]
    # the last line of the script is wrong on purpose: an option that does not exist
    assert errors, done.stdout
    last = len((HERE / "typed_drawings.py").read_text().splitlines())
    assert all(f"typed_drawings.py:{last}:" in line for line in errors), done.stdout
    assert any("metrik" in line for line in errors), done.stdout


# ---------------------------------------------------------------------- names


def test_all_lists_every_public_name() -> None:
    import intarsia.plot.charts as charts

    listed = set(ia.plot.__all__)
    assert set(charts.__all__) <= listed
    assert {*DRAWINGS, "animate", "Animation", "save", "ocdfg"} <= listed
    assert listed == {*charts.__all__, *DRAWINGS, "animate", "Animation", "save", "ocdfg"}
    assert listed <= set(dir(ia.plot))
    assert ia.plot.__all__ == sorted(ia.plot.__all__, key=str)
    for name in listed:
        assert getattr(ia.plot, name) is not None


def test_ocdfg_is_the_picture_of_the_ocel_package() -> None:
    assert ia.plot.ocdfg is ia.ocel.plot_ocdfg


def test_importing_the_names_does_not_import_matplotlib() -> None:
    code = (
        "import sys, intarsia.plot as p\n"
        "names = [getattr(p, n) for n in p.__all__]\n"
        "assert len(dir(p)) >= len(names)\n"
        "print('matplotlib' in sys.modules)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, encoding="locale", check=False
    )
    assert done.stdout.strip() == "False", done.stdout + done.stderr


def test_star_import_gives_the_charts() -> None:
    names: dict[str, Any] = {}
    exec("from intarsia.plot import *", names)
    assert "variants_chart" in names
    assert "process_map" in names
    assert "ocdfg" in names
