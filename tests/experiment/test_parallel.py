"""Worker processes: what they can import, and what happens when they cannot.

Everything runs in new interpreters with a fixed ``sys.path``, so that the outcome does not
depend on how pytest was started.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import intarsia as ia
from intarsia.experiment import _parallel

SOURCE = Path(ia.__file__).resolve().parents[1]

FUNCTIONS = """
import warnings
import intarsia as ia
from intarsia.experiment import Experiment, ab_test

def edges(dfg):
    return dfg.n_edges

def length(log):
    return log.case_lengths
"""

STUDY = """
def study():
    log = ia.datasets.simple("L1")
    flow = ia.filters.top_variants() | ia.as_piece(ia.DFG.from_log, name="dfg")
    grid = Experiment(flow, logs=log, params={"top_variants.k": [1, 2, 3]}, metrics=[edges])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        both = grid.run(n_jobs=2)
        two = ab_test([log, log], metrics={"x": length, "y": "case_length"}, seed=1, n_jobs=2)
    assert not any(both.table()["error"])
    assert both.table().drop("runtime") == grid.run().table().drop("runtime")
    assert two == ab_test([log, log], metrics={"x": length, "y": "case_length"}, seed=1)
    print(len(caught), *(w.message for w in caught), sep="|")
"""


def run(tmp_path: Path, *args: str, path: Path | None = None, code: str | None = None) -> str:
    """Output of a new interpreter that finds intarsia, and ``path``, but nothing else of ours."""
    folder = tmp_path / "elsewhere"
    folder.mkdir(exist_ok=True)
    places = [str(SOURCE), *([str(path)] if path else [])]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(places), "PYTHONSAFEPATH": "1"}
    done = subprocess.run(
        [sys.executable, *args],
        input=code,
        env=env,
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "Traceback" not in done.stderr
    return done.stdout.strip()


def script(tmp_path: Path, text: str) -> str:
    file = tmp_path / "study.py"
    file.write_text(textwrap.dedent(text), encoding="utf-8")
    return str(file)


def test_functions_of_a_module_run_in_workers(tmp_path: Path) -> None:
    (tmp_path / "mine.py").write_text(FUNCTIONS, encoding="utf-8")
    text = (
        f"from mine import *\nimport warnings\n{STUDY}\nif __name__ == '__main__':\n    study()\n"
    )
    assert run(tmp_path, script(tmp_path, text), path=tmp_path) == "0"


def test_functions_of_a_guarded_script_run_in_workers(tmp_path: Path) -> None:
    text = f"{FUNCTIONS}{STUDY}\nif __name__ == '__main__':\n    study()\n"
    assert run(tmp_path, script(tmp_path, text)) == "0"


def explained(out: str, *names: str) -> None:
    count, *messages = out.split("|")
    assert int(count) == len(messages) == 2  # one per call
    for message, name in zip(messages, names, strict=True):
        assert name in message
        assert "n_jobs=1" in message


def test_python_c_and_interactive_input_fall_back(tmp_path: Path) -> None:
    # A notebook looks the same from here: a main module without a file.
    code = f"{FUNCTIONS}{STUDY}\nstudy()\n"
    explained(run(tmp_path, "-c", code), "'edges'", "'length'")
    explained(run(tmp_path, "-", code=code), "<stdin>", "<stdin>")


def test_a_script_without_a_main_guard_falls_back(tmp_path: Path) -> None:
    out = run(tmp_path, script(tmp_path, f"{FUNCTIONS}{STUDY}\nstudy()\n"))
    explained(out, "__main__", "__main__")


def test_functions_defined_inside_the_main_guard_fall_back(tmp_path: Path) -> None:
    body = textwrap.indent(f"{FUNCTIONS}{STUDY}\nstudy()\n", "    ")
    out = run(tmp_path, script(tmp_path, f"if __name__ == '__main__':\n{body}"))
    explained(out, "'edges'", "'length'")


def test_a_module_that_workers_do_not_find_falls_back(tmp_path: Path) -> None:
    # As pytest imports test files in importlib mode: known here, on no path.
    (tmp_path / "hidden.py").write_text(FUNCTIONS, encoding="utf-8")
    text = f"""
import importlib.util, sys, warnings
spec = importlib.util.spec_from_file_location("hidden", {str(tmp_path / "hidden.py")!r})
sys.modules["hidden"] = module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
from hidden import *
{STUDY}
if __name__ == '__main__':
    study()
"""
    explained(run(tmp_path, script(tmp_path, text)), "'hidden'", "'hidden'")


def test_a_worker_that_dies_is_a_library_error(tmp_path: Path) -> None:
    text = """
import os
import intarsia as ia
from intarsia.experiment import Experiment

def crash(dfg):
    os._exit(3)

if __name__ == "__main__":
    log = ia.datasets.simple("L1")
    flow = ia.filters.top_variants() | ia.as_piece(ia.DFG.from_log, name="dfg")
    try:
        Experiment(flow, logs=log, params={"k": [1, 2]}, metrics=[crash]).run(n_jobs=2)
    except ia.IntarsiaError as error:
        print(error)
"""
    assert "a worker process died" in run(tmp_path, script(tmp_path, text))


def test_main_module_analysis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file = script(
        tmp_path,
        """
        def free(): ...
        if __name__ == "__main__":
            def guarded(): ...
        """,
    )
    main = type(sys)("__main__")
    main.__file__ = file
    monkeypatch.setitem(sys.modules, "__main__", main)
    known = _parallel._Main()
    assert known.defines("free")
    assert not known.defines("guarded")
    assert _parallel._findable("intarsia.experiment._ab")
    assert not _parallel._findable("intarsia.experiment.nothing")
    assert not _parallel._findable("no_such_module_at_all")
