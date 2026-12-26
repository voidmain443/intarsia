"""Run independent tasks in order or in worker processes (internal)."""

from __future__ import annotations

import ast
import io
import multiprocessing
import os
import pickle
import sys
import types
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any, TypeVar

from intarsia.core import IntarsiaError, OptionError, PieceFactory

__all__ = ["WorkerError", "run_tasks", "warn_user", "worker_count"]

T = TypeVar("T")

_PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep


class WorkerError(IntarsiaError, RuntimeError):
    """A worker process died before it could return its result.

    The usual causes are memory (every worker holds a copy of the logs) and a crash in
    compiled code. Use fewer workers, or ``n_jobs=1`` to see the original error.
    """


class _CannotLoad(Exception):
    """A worker could not unpickle its work."""


# ---------------------------------------------------------------------- in the worker

_shared: Any = None  # set once per worker process, so big logs travel only once


def _start(payload: bytes) -> None:
    global _shared
    try:
        _shared = pickle.loads(payload)
    except Exception as exc:  # an exception here would break the pool without a reason
        _shared = _CannotLoad(f"{type(exc).__name__}: {exc}")


def _call(function: Callable[[Any, Any], T], index: int) -> T:
    if isinstance(_shared, _CannotLoad):
        raise _shared
    shared, tasks = _shared
    return function(shared, tasks[index])


# ---------------------------------------------------------------------- what workers can import


class _Recorder(pickle.Pickler):
    """Pickle, and remember every function and class that is stored by its name only."""

    def __init__(self, file: io.BytesIO) -> None:
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        self.named: dict[tuple[str, str], None] = {}
        self.last: Any = None

    def reducer_override(self, obj: Any) -> Any:
        self.last = obj
        if isinstance(obj, types.FunctionType | type | PieceFactory):
            module = getattr(obj, "__module__", None)
            name = getattr(obj, "__qualname__", None) or getattr(obj, "__name__", None)
            if isinstance(module, str) and isinstance(name, str):
                self.named[module, name] = None
        return NotImplemented


def _forks() -> bool:
    """Whether workers are copies of this process, which know everything it knows."""
    # `get_context()` would choose the default for good, and `set_start_method` would raise from
    # then on, even where the work stays in this process. The first method is the default.
    method = (
        multiprocessing.get_start_method(allow_none=True)
        or multiprocessing.get_all_start_methods()[0]
    )
    return method == "fork"


def _findable(module: str) -> bool:
    """Whether a new process with the same ``sys.path`` finds the module, in the same file.

    ``importlib.util.find_spec`` answers from ``sys.modules``, which a new process does not
    share, so this asks the import system itself.
    """
    path: Any = None
    spec = None
    parts = module.split(".")
    for i in range(len(parts)):
        name = ".".join(parts[: i + 1])
        for finder in sys.meta_path:
            find = getattr(finder, "find_spec", None)
            spec = find(name, path) if find is not None else None
            if spec is not None:
                break
        if spec is None:
            return False
        path = spec.submodule_search_locations
    ours = getattr(sys.modules.get(module), "__file__", None)
    if ours is None or spec is None or not spec.has_location or spec.origin is None:
        return True
    return bool(os.path.realpath(ours) == os.path.realpath(spec.origin))


def _is_guard(node: ast.stmt) -> bool:
    """``if __name__ == "__main__":``"""
    if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
        return False
    sides = [node.test.left, *node.test.comparators]
    return any(isinstance(s, ast.Name) and s.id == "__name__" for s in sides) and any(
        isinstance(s, ast.Constant) and s.value == "__main__" for s in sides
    )


def _bound(nodes: Sequence[ast.stmt]) -> set[str]:
    """Names that statements define at their own level."""
    found = set()
    for node in nodes:
        if isinstance(node, ast.FunctionDef | ast.ClassDef | ast.AsyncFunctionDef):
            found.add(node.name)
        elif isinstance(node, ast.Assign):
            found |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    return found


class _Main:
    """What a worker knows of the main module, which it runs again under another name."""

    def __init__(self) -> None:
        main = sys.modules.get("__main__")
        self.file = getattr(main, "__file__", None)
        # As multiprocessing decides it: no file and no spec (a notebook, `python -c`, an
        # interactive session) means that the main module is not available at all.
        self.known = self.file is not None or getattr(main, "__spec__", None) is not None
        self.body: list[ast.stmt] = []
        self.lost = False  # a program that was read from a pipe calls its file "<stdin>"
        if self.file is not None:
            try:
                with open(self.file, "rb") as source:
                    self.body = ast.parse(source.read()).body
            except OSError:
                self.lost = getattr(main, "__spec__", None) is None
            except (SyntaxError, ValueError):
                pass

    def reruns_this_call(self) -> bool:
        """Whether importing the script would get here again: there is no main guard."""
        frame: types.FrameType | None = sys._getframe()
        line = None
        while frame is not None:
            if frame.f_code.co_name == "<module>" and frame.f_globals.get("__name__") == "__main__":
                line = frame.f_lineno
            frame = frame.f_back
        if line is None:
            return False
        for node in self.body:
            if node.lineno <= line <= (node.end_lineno or node.lineno):
                return not _is_guard(node)
        return False

    def defines(self, name: str) -> bool:
        """Whether running the script again defines a name (not so inside the guard)."""
        if not self.known:
            return False
        guarded = [n for node in self.body if _is_guard(node) for n in getattr(node, "body", [])]
        free = [node for node in self.body if not _is_guard(node)]
        root = name.partition(".")[0]
        return root not in _bound(guarded) or root in _bound(free)


def _obstacle(named: Sequence[tuple[str, str]]) -> str | None:
    """Why workers could not do the work, or ``None`` if they can."""
    if _forks():
        return None
    main = _Main()
    if main.lost:
        return (
            f"worker processes import the script that started them, and {main.file!r} is not a "
            "file that they could read. Save the program as a .py file"
        )
    if main.reruns_this_call():
        return (
            "worker processes import the script that started them, and this one has no "
            '`if __name__ == "__main__":` around the call, so each would start the work again. '
            "Add that line"
        )
    known: dict[str, bool] = {}
    for module, name in named:
        if module == "__main__":
            fine = main.defines(name)
            where = "in a notebook, an interactive session or the main block of a script"
        else:
            if module not in known:
                known[module] = _findable(module)
            fine = known[module]
            where = f"in {module!r}, which is not on the import path of a new process"
        if not fine:
            return (
                f"worker processes cannot import {name!r} (defined {where}). Define it at the "
                "top level of a module (a .py file) and import it"
            )
    return None


# ---------------------------------------------------------------------- in the caller


def warn_user(message: str, category: type[Warning] = UserWarning) -> None:
    """Warn at the first line outside of intarsia that led here."""
    level, frame = 1, sys._getframe()
    while frame.f_back is not None and frame.f_code.co_filename.startswith(_PACKAGE):
        frame, level = frame.f_back, level + 1
    warnings.warn(message, category, stacklevel=level)


def worker_count(n_jobs: int, n_tasks: int) -> int:
    """Processes to use; ``-1`` means one per CPU."""
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, int) or n_jobs == 0 or n_jobs < -1:
        raise OptionError(f"n_jobs must be a positive int, or -1 for all CPUs, got {n_jobs!r}")
    return max(1, min(n_tasks, (os.cpu_count() or 1) if n_jobs == -1 else n_jobs))


def run_tasks(
    function: Callable[[Any, Any], T], shared: Any, tasks: Sequence[Any], n_jobs: int
) -> list[T]:
    """Return ``[function(shared, task) for task in tasks]``, in this order.

    Falls back to this process, with one warning, when workers could not load the work.
    """
    workers = worker_count(n_jobs, len(tasks))

    def serially(reason: str | None = None) -> list[T]:
        if reason is not None:
            warn_user(
                f"n_jobs={n_jobs} has no effect here, the work runs in this process (the results "
                f"are the same): {reason}, or keep n_jobs=1."
            )
        return [function(shared, task) for task in tasks]

    if workers == 1:
        return serially()
    file = io.BytesIO()
    recorder = _Recorder(file)
    try:
        recorder.dump((shared, list(tasks)))
    except Exception as exc:
        what = getattr(recorder.last, "__qualname__", None) or type(recorder.last).__name__
        return serially(
            f"{what!r} cannot be sent to worker processes ({exc}). Define functions at the top "
            "level of a module (a .py file) instead of using lambdas or nested functions"
        )
    reason = _obstacle(list(recorder.named))
    if reason is not None:
        return serially(reason)
    payload = file.getvalue()
    try:
        with ProcessPoolExecutor(workers, initializer=_start, initargs=(payload,)) as pool:
            futures = [pool.submit(_call, function, i) for i in range(len(tasks))]
            return [future.result() for future in futures]
    except _CannotLoad as exc:
        return serially(
            f"worker processes could not load the work ({exc}). Define functions at the top "
            "level of a module (a .py file)"
        )
    except BrokenProcessPool:
        raise WorkerError(
            f"a worker process died while running {len(tasks)} tasks with n_jobs={n_jobs}, for "
            "example because memory ran out (every worker holds a copy of the logs) or compiled "
            "code crashed. Use fewer workers, or n_jobs=1 to see the error itself"
        ) from None
