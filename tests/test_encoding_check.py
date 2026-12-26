"""The encoding check of the root ``conftest.py`` leaves matplotlib's list of fonts alone.

matplotlib keeps the list in the cache folder of the user and opens it without an encoding. As an
error, that warning would leave an empty file. The conftest therefore imports matplotlib early,
which must not hide other warnings of that import.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# What a test may do at worst, with the filters that it has then.
WORST = """
import os
import subprocess
import sys
import warnings
from pathlib import Path


def test_worst_case():
    assert sys.flags.warn_default_encoding, "the check is off, so this shows nothing"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        from matplotlib import font_manager

        manager = font_manager.fontManager
        name = f"fontlist-v{manager.__version__}.json"
        # As matplotlib does when a font of the list was deleted.
        font_manager.json_dump(manager, Path(os.environ["MPLCONFIGDIR"], name))
    program = "from matplotlib import font_manager"
    subprocess.run([sys.executable, "-W", "error", "-c", program], check=True)
"""


def run(
    project: Path, env: dict[str, str], workers: bool, *options: str
) -> subprocess.CompletedProcess[str]:
    count = ["-n", "1"] if workers else []
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *count, *options],
        cwd=project, env=env, capture_output=True, text=True, encoding="locale", check=False,
    )  # fmt: skip


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A folder with the configuration of this project, for tests of its own."""
    pytest.importorskip("xdist")
    pytest.importorskip("matplotlib")
    folder = tmp_path / "project"
    (folder / "tests").mkdir(parents=True)
    (folder / "src" / "intarsia").mkdir(parents=True)  # named in pyproject.toml
    for name in ("conftest.py", "pyproject.toml"):
        shutil.copy(ROOT / name, folder)
    return folder


@pytest.fixture
def fonts(tmp_path: Path) -> Path:
    """A list of fonts in a cache folder of its own, never that of whoever runs this."""
    font_manager = pytest.importorskip("matplotlib.font_manager")
    path = tmp_path / "cache" / f"fontlist-v{font_manager.FontManager.__version__}.json"
    path.parent.mkdir()
    font_manager.json_dump(font_manager.fontManager, path)
    return path


def environment(fonts: Path, workers: bool) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "PYTHONWARN"))}
    env["MPLCONFIGDIR"] = str(fonts.parent)
    if not workers:
        env["PYTHONWARNDEFAULTENCODING"] = "1"
    return env


each_way = pytest.mark.parametrize("workers", [True, False], ids=["-n", "variable"])


@pytest.mark.parametrize("strict", ["", "-W error", "PYTHONWARNINGS"])
@each_way
def test_no_run_changes_the_list_of_fonts(
    project: Path, fonts: Path, workers: bool, strict: str
) -> None:
    (project / "tests" / "test_worst.py").write_text(WORST, encoding="utf-8")
    before = fonts.read_bytes()
    assert before
    env = environment(fonts, workers)
    if strict == "PYTHONWARNINGS":
        env["PYTHONWARNINGS"] = "error"
    done = run(project, env, workers, *(strict.split() if " " in strict else []))
    size = fonts.stat().st_size
    assert fonts.read_bytes() == before, f"{len(before)} bytes before, {size} after\n{done.stdout}"
    assert done.returncode == 0, done.stdout + done.stderr


# Stands before the real cycler, which matplotlib imports.
OLD_CYCLER = """
import importlib
import sys
import warnings
from pathlib import Path

warnings.warn("this cycler is old", DeprecationWarning)
sys.path.remove(str(Path(__file__).parent))
del sys.modules["cycler"]
importlib.import_module("cycler")
"""


@each_way
def test_a_warning_while_matplotlib_is_imported_fails_the_run(
    project: Path, fonts: Path, tmp_path: Path, workers: bool
) -> None:
    (project / "tests" / "test_import.py").write_text(
        "import matplotlib.font_manager\n\n\ndef test_nothing():\n    pass\n", encoding="utf-8"
    )
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "cycler.py").write_text(OLD_CYCLER, encoding="utf-8")
    env = environment(fonts, workers) | {"PYTHONPATH": str(tmp_path / "old")}
    failed = run(project, env, workers)
    assert failed.returncode != 0, failed.stdout
    assert "DeprecationWarning: this cycler is old" in failed.stdout + failed.stderr
    # Nothing but the warning is wrong, and a filter counts here as it does elsewhere.
    allowed = run(project, env, workers, "-W", "ignore:this cycler:DeprecationWarning")
    assert allowed.returncode == 0, allowed.stdout + allowed.stderr
