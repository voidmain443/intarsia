"""Fonts installed after matplotlib made its list of fonts are found, once per process."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

import matplotlib as mpl
from matplotlib import font_manager

from intarsia.viz import Diagram, Scene, Text
from intarsia.viz import _mpl as backend

FAMILY = "Intarsia Late"  # a name that no list or keyword of the library knows
CHAR = "\u0378"  # not assigned to a character, so no installed font draws it


@pytest.fixture(scope="module")
def font_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """DejaVu Sans under another name, with the glyph of "A" for `CHAR` as well."""
    from fontTools.ttLib import TTFont

    font = TTFont(Path(mpl.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf"))
    for table in font["cmap"].tables:
        if table.isUnicode():
            table.cmap[ord(CHAR)] = table.cmap[ord("A")]
    for record in font["name"].names:
        if record.nameID in (1, 3, 4, 6, 16):
            text = FAMILY.replace(" ", "") if record.nameID == 6 else FAMILY
            font["name"].setName(
                text, record.nameID, record.platformID, record.platEncID, record.langID
            )
    path = tmp_path_factory.mktemp("font") / "late.ttf"
    font.save(path)
    return path


# ------------------------------------------------------------------- in one process


@pytest.fixture
def system(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., list[int]]]:
    """Say which files the system has. Returns a list that grows with every search."""
    monkeypatch.setattr(font_manager.fontManager, "ttflist", _known_fonts())
    backend.clear_font_caches()

    def has(*files: Path) -> list[int]:
        searches: list[int] = []

        def search() -> list[str]:
            searches.append(1)
            return [str(file) for file in files]

        monkeypatch.setattr(backend, "system_font_files", search)
        return searches

    yield has
    monkeypatch.undo()
    font_manager.fontManager._findfont_cached.cache_clear()
    backend.clear_font_caches()


def _known_fonts() -> list[object]:
    """The fonts inside matplotlib: the machine without any other font."""
    bundled = Path(mpl.get_data_path()).resolve()
    entries = font_manager.fontManager.ttflist
    return [entry for entry in entries if bundled in Path(entry.fname).resolve().parents]


def draw(text: str) -> None:
    Diagram(Scene(90, 40, [Text(5, 25, text, 20)])).to_figure()


def test_a_new_font_is_found_without_a_warning(system, font_file) -> None:
    searches = system(font_file)
    draw("plain text")
    assert not searches, "nothing is missing, so there is nothing to look for"
    assert FAMILY not in backend.installed_fonts()
    draw(f"new {CHAR}")  # a warning would be an error
    assert FAMILY in backend.installed_fonts()
    assert backend.fonts_for(CHAR, ["DejaVu Sans"]) == ["DejaVu Sans", FAMILY]
    assert len(searches) == 1


def test_nothing_new_gives_the_warning_once_and_one_search(system) -> None:
    searches = system()
    with pytest.warns(UserWarning, match="placeholders") as caught:
        draw(CHAR)
    assert len(caught) == 1
    draw(f"{CHAR} again and \u0379")  # another warning would be an error
    backend.fonts_for("\u0380", ["DejaVu Sans"])
    assert len(searches) == 1


def test_files_that_do_not_load_are_tried_once_and_quietly(
    system, font_file, tmp_path, monkeypatch, capfd, caplog
) -> None:
    damaged, vanished = tmp_path / "damaged.ttf", tmp_path / "vanished.ttf"
    damaged.write_bytes(b"not a font")
    tried: list[str] = []
    real = font_manager.fontManager.addfont

    def addfont(path: str) -> None:
        tried.append(Path(path).name)
        real(path)

    monkeypatch.setattr(font_manager.fontManager, "addfont", addfont)
    system(damaged, vanished, font_file)
    draw(CHAR)
    with pytest.warns(UserWarning, match="placeholders"):
        draw("\u0379\u0380")
    assert sorted(tried) == ["damaged.ttf", "late.ttf", "vanished.ttf"]
    assert capfd.readouterr() == ("", "")
    assert not caplog.records


def test_known_files_are_not_loaded_again(system, monkeypatch) -> None:
    system(*(Path(entry.fname) for entry in font_manager.fontManager.ttflist))
    monkeypatch.setattr(font_manager.fontManager, "addfont", None)  # a call would fail
    before = len(font_manager.fontManager.ttflist)
    with pytest.warns(UserWarning, match="placeholders"):
        draw(CHAR)
    assert len(font_manager.fontManager.ttflist) == before


def test_clear_font_caches_allows_another_search(system, font_file) -> None:
    system()
    with pytest.warns(UserWarning, match="placeholders"):
        draw(CHAR)
    searches = system(font_file)
    assert backend._face_for(CHAR, (), False, False) is None, "this process has searched"
    backend.clear_font_caches()
    draw(CHAR)
    assert len(searches) == 1


def test_a_thread_waits_for_the_search_of_another(system, font_file, monkeypatch) -> None:
    system(font_file)
    search = backend.system_font_files

    def slow() -> list[str]:
        time.sleep(0.2)
        return search()

    monkeypatch.setattr(backend, "system_font_files", slow)
    found: list[object] = []
    ask = lambda: found.append(backend._face_for(CHAR, (), False, False))  # noqa: E731
    threads = [threading.Thread(target=ask) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert [getattr(face, "family", None) for face in found] == [FAMILY] * 4


def test_fonts_that_only_claim_a_character_are_not_used(system, monkeypatch) -> None:
    """matplotlib 3.11 ships "Last Resort High-Efficiency", which has a box for everything."""
    system()
    for name in ("Last Resort High-Efficiency", "Noto Color Emoji", "Adobe Blank"):
        entry = font_manager.fontManager.ttflist[0]
        monkeypatch.setattr(
            font_manager.fontManager,
            "ttflist",
            [*font_manager.fontManager.ttflist, type(entry)(fname=entry.fname, name=name)],
        )
    backend.clear_font_caches()
    names = {name for name, _ in backend._other_families()}
    assert names
    assert not names & {"Last Resort High-Efficiency", "Noto Color Emoji", "Adobe Blank"}


def test_the_system_is_searched_without_starting_a_slow_program(monkeypatch) -> None:
    if getattr(backend.system_font_files, "__module__", "") != backend.__name__:
        pytest.skip("a pytest plugin replaces the search of the system")
    if sys.platform == "darwin":
        monkeypatch.setattr(subprocess, "check_output", None)  # a call would fail
    files = backend.system_font_files()
    assert all(isinstance(file, str) and os.path.isabs(file) for file in files)
    if sys.platform in ("darwin", "win32"):
        assert files
    monkeypatch.setenv("MPL_IGNORE_SYSTEM_FONTS", "1")
    assert backend.system_font_files() == []


# ---------------------------------------------------------------- in a new process

PROGRAM = f"""
import sys
import matplotlib
matplotlib.use("Agg")
import intarsia as ia
from intarsia.viz import _mpl

log = ia.EventLog.from_text("a{CHAR}b, a{CHAR}b".replace("a{CHAR}b", "x"))
log = log.map_activities({{"x": "a{CHAR}b"}})
chart, diagram = ia.plot.activity_chart(log), ia.plot.process_map(log)
if sys.argv[1] == "chart first":
    ia.plot.save(chart, "chart.png")
ia.plot.save(diagram, "diagram.png")
ia.plot.save(chart, "chart.png")
chart.figure.savefig("own.png")
face = _mpl._face_for({CHAR!a}, (), False, False)
print(face and face.family)
"""


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows lists installed fonts in the registry; no variable points it elsewhere",
)
def test_a_font_installed_later_is_found_by_the_next_process(tmp_path, font_file) -> None:
    """What the warning promises: install a font, restart Python. Nothing else."""
    fonts, cache = tmp_path / "data" / "fonts", tmp_path / "config"
    for folder in (fonts, cache, tmp_path / "bin"):
        folder.mkdir(parents=True)
    env = {
        **os.environ,
        "MPLCONFIGDIR": str(cache),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "PATH": str(tmp_path / "bin"),  # no fc-list or system_profiler: seconds on macOS
    }
    env.pop("MPL_IGNORE_SYSTEM_FONTS", None)

    def run(order: str, *flags: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, *flags, "-c", PROGRAM, order],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            encoding="locale",
        )

    first = run("chart first")
    assert first.returncode == 0, first.stderr
    assert first.stdout.strip() == "None"
    assert "restart Python" in first.stderr
    (listed,) = cache.glob("**/fontlist-*.json")  # the file that hides a later font
    content = listed.read_bytes()

    (fonts / "late.ttf").write_bytes(font_file.read_bytes())
    for order in ("chart first", "diagram first"):
        later = run(order, "-W", "error")
        assert (later.returncode, later.stdout.strip()) == (0, FAMILY), later.stderr
        assert "Warning" not in later.stderr
    assert listed.read_bytes() == content, "the file belongs to matplotlib"


def test_the_filters_of_the_process_stay(system) -> None:
    system()
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        before = list(warnings.filters)
        draw(CHAR)
        assert warnings.filters == before
