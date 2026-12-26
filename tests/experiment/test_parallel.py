"""Worker processes: what they can import, and what happens when they cannot.

Everything runs in new interpreters with a fixed ``sys.path``, so that the outcome does not
depend on how pytest was started. The start method decides what workers know, and its default
differs between platforms and Python versions, so every test names the one it is about:

- ``spawn`` (default on macOS and Windows) and ``forkserver`` (Linux from Python 3.14) start
  new processes, which import what they need. What they cannot import falls back.
- ``fork`` (Linux up to Python 3.13) copies the process, functions included: nothing falls
  back. It runs on Linux only, because on macOS a forked process can crash in system libraries.
"""

from __future__ import annotations

import multiprocessing
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import intarsia as ia
from intarsia.experiment import _parallel

SOURCE = Path(ia.__file__).resolve().parents[1]

AVAILABLE = multiprocessing.get_all_start_methods()
NEW_PROCESS = [name for name in ("spawn", "forkserver") if name in AVAILABLE]
FORK = pytest.param(
    "fork",
    marks=pytest.mark.skipif(sys.platform != "linux", reason="fork is only safe on Linux"),
)
each_method = pytest.mark.parametrize("method", [*NEW_PROCESS, FORK])
each_new_process = pytest.mark.parametrize("method", NEW_PROCESS)
only_fork = pytest.mark.parametrize("method", [FORK])

FUNCTIONS = """
import os
import warnings
import intarsia as ia
from intarsia.experiment import Experiment, ab_test

def here():
    with open(os.environ["PIDS"], "a", encoding="utf-8") as file:
        file.write(f"{os.getpid()}\\n")

def edges(dfg):
    here()
    return dfg.n_edges

def length(log):
    here()
    return log.case_lengths
"""

STUDY = """
def study():
    import multiprocessing
    import os
    multiprocessing.set_start_method(os.environ["START_METHOD"])
    log = ia.datasets.simple("L1")
    flow = ia.filters.top_variants() | ia.as_piece(ia.DFG.from_log, name="dfg")
    grid = Experiment(flow, logs=log, params={"top_variants.k": [1, 2, 3]}, metrics=[edges])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        both = grid.run(n_jobs=2)
        two = ab_test([log, log], metrics={"x": length, "y": "case_length"}, seed=1, n_jobs=2)
    with open(os.environ["PIDS"], encoding="utf-8") as file:
        pids = {int(line) for line in file}
    place = "caller" if pids == {os.getpid()} else "workers" if os.getpid() not in pids else "both"
    # Under fork, Python 3.12 and later may add a DeprecationWarning of their own, which
    # depends on how many threads the process has (NumPy's linear algebra starts some).
    caught = [w for w in caught if w.category is not DeprecationWarning]
    assert not any(both.table()["error"])
    assert both.table().drop("runtime") == grid.run().table().drop("runtime")
    assert two == ab_test([log, log], metrics={"x": length, "y": "case_length"}, seed=1)
    print(place, len(caught), *(w.message for w in caught), sep="|")
"""


IN_WORKERS = "workers|0"  # and without a warning


def run(
    tmp_path: Path, method: str, *args: str, path: Path | None = None, code: str | None = None
) -> str:
    """Output of a new interpreter that finds intarsia, and ``path``, but nothing else of ours."""
    folder = tmp_path / "elsewhere"
    folder.mkdir(exist_ok=True)
    places = [str(SOURCE), *([str(path)] if path else [])]
    pids = folder / "pids.txt"
    pids.unlink(missing_ok=True)
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(places),
        "PYTHONSAFEPATH": "1",
        "START_METHOD": method,
        "PIDS": str(pids),
    }
    done = subprocess.run(
        [sys.executable, *args],
        input=code,
        env=env,
        cwd=folder,
        capture_output=True,
        text=True,
        encoding="locale",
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


@each_method
def test_functions_of_a_module_run_in_workers(tmp_path: Path, method: str) -> None:
    (tmp_path / "mine.py").write_text(FUNCTIONS, encoding="utf-8")
    text = (
        f"from mine import *\nimport warnings\n{STUDY}\nif __name__ == '__main__':\n    study()\n"
    )
    assert run(tmp_path, method, script(tmp_path, text), path=tmp_path) == IN_WORKERS


@each_method
def test_functions_of_a_guarded_script_run_in_workers(tmp_path: Path, method: str) -> None:
    text = f"{FUNCTIONS}{STUDY}\nif __name__ == '__main__':\n    study()\n"
    assert run(tmp_path, method, script(tmp_path, text)) == IN_WORKERS


def explained(out: str, *names: str) -> None:
    place, count, *messages = out.split("|")
    assert place == "caller"
    assert int(count) == len(messages) == 2  # one per call
    for message, name in zip(messages, names, strict=True):
        assert name in message
        assert "n_jobs=1" in message


@each_new_process
def test_python_c_and_interactive_input_fall_back(tmp_path: Path, method: str) -> None:
    # A notebook looks the same from here: a main module without a file.
    code = f"{FUNCTIONS}{STUDY}\nstudy()\n"
    explained(run(tmp_path, method, "-c", code), "'edges'", "'length'")
    explained(run(tmp_path, method, "-", code=code), "<stdin>", "<stdin>")


@each_new_process
def test_a_script_without_a_main_guard_falls_back(tmp_path: Path, method: str) -> None:
    out = run(tmp_path, method, script(tmp_path, f"{FUNCTIONS}{STUDY}\nstudy()\n"))
    explained(out, "__main__", "__main__")


@each_new_process
def test_functions_defined_inside_the_main_guard_fall_back(tmp_path: Path, method: str) -> None:
    body = textwrap.indent(f"{FUNCTIONS}{STUDY}\nstudy()\n", "    ")
    out = run(tmp_path, method, script(tmp_path, f"if __name__ == '__main__':\n{body}"))
    explained(out, "'edges'", "'length'")


def hidden_module(tmp_path: Path) -> str:
    """A script with functions from a module that is known to it, but on no path.

    So does pytest import test files in importlib mode.
    """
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
    return script(tmp_path, text)


@each_new_process
def test_a_module_that_workers_do_not_find_falls_back(tmp_path: Path, method: str) -> None:
    explained(run(tmp_path, method, hidden_module(tmp_path)), "'hidden'", "'hidden'")


@only_fork
def test_copies_of_the_process_need_no_import(tmp_path: Path, method: str) -> None:
    """Everything that falls back in new processes runs in forked workers, silently."""
    program = f"{FUNCTIONS}{STUDY}\nstudy()\n"
    guarded = "if __name__ == '__main__':\n" + textwrap.indent(program, "    ")
    assert run(tmp_path, method, "-c", program) == IN_WORKERS
    assert run(tmp_path, method, "-", code=program) == IN_WORKERS
    assert run(tmp_path, method, script(tmp_path, program)) == IN_WORKERS
    assert run(tmp_path, method, script(tmp_path, guarded)) == IN_WORKERS
    assert run(tmp_path, method, hidden_module(tmp_path)) == IN_WORKERS


@each_method
def test_a_worker_that_dies_is_a_library_error(tmp_path: Path, method: str) -> None:
    text = """
import multiprocessing
import os
import intarsia as ia
from intarsia.experiment import Experiment

def crash(dfg):
    os._exit(3)

if __name__ == "__main__":
    multiprocessing.set_start_method(os.environ["START_METHOD"])
    log = ia.datasets.simple("L1")
    flow = ia.filters.top_variants() | ia.as_piece(ia.DFG.from_log, name="dfg")
    try:
        Experiment(flow, logs=log, params={"k": [1, 2]}, metrics=[crash]).run(n_jobs=2)
    except ia.IntarsiaError as error:
        print(error)
"""
    assert "a worker process died" in run(tmp_path, method, script(tmp_path, text))


def test_the_default_start_method_is_recognized() -> None:
    """The default of the platform, and whatever the user chooses instead."""
    code = """
import multiprocessing
from intarsia.experiment import _parallel

default = multiprocessing.get_all_start_methods()[0]
assert _parallel._forks() == (default == "fork"), default
for name in multiprocessing.get_all_start_methods():
    multiprocessing.set_start_method(name, force=True)
    assert _parallel._forks() == (name == "fork"), name
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=300)


def test_work_that_stays_here_leaves_the_start_method_open() -> None:
    """A run that starts no workers must not decide how the program starts its own."""
    code = """
import multiprocessing
import warnings
import intarsia as ia
from intarsia.experiment import Experiment

def edges(dfg):  # workers could not import it: `python -c` has no file
    return dfg.n_edges

# Where the default is fork, everything runs in workers: be a platform that spawns.
multiprocessing.get_all_start_methods = lambda: ["spawn"]
flow = ia.filters.top_variants() | ia.as_piece(ia.DFG.from_log, name="dfg")
params = {"top_variants.k": [1, 2]}
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    Experiment(flow, logs=ia.datasets.simple("L1"), params=params, metrics=[edges]).run(n_jobs=2)
assert "'edges'" in str(caught[0].message)
multiprocessing.set_start_method("spawn")  # raises if a method is fixed already
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=300)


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
