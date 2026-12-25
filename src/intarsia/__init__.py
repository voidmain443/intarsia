"""intarsia: composable process mining for Python.

Any event data in, process models and experiments out::

    import intarsia as ia

    log = ia.EventLog.from_text("abcd*3, acbd*2, aed")
    ia.DFG.from_log(log)

Importing ``intarsia`` is cheap: subpackages and public names are loaded on first use.

Notes for contributors
----------------------
This file is shared by every subpackage and is **not** edited when a module is added. All
subpackages and top-level names are already declared in ``_SUBMODULES`` and ``_NAMES``
below. The only place a module author may touch is the marked block under
``if TYPE_CHECKING:``. See ``docs/dev/architecture.md``.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from intarsia._version import __version__

# Subpackages, loaded on attribute access (``ia.discover``).
_SUBMODULES: frozenset[str] = frozenset(
    {
        "core",
        "models",
        "datasets",
        "testing",
        "interop",
        "io",
        "stats",
        "filters",
        "prep",
        "org",
        "discover",
        "convert",
        "conform",
        "simulate",
        "experiment",
        "layout",
        "viz",
        "plot",
        "ocel",
        "predict",
    }
)

_CORE = (
    # event log
    "EventLog",
    "Trace",
    "Roles",
    "AUTO",
    "infer_roles",
    "concat",
    # results
    "Table",
    # pieces
    "Piece",
    "Pipeline",
    "piece",
    "pipeline",
    "as_piece",
    # errors
    "IntarsiaError",
    "SchemaError",
    "ColumnNotFoundError",
    "MissingRoleError",
    "MissingValueError",
    "EmptyLogError",
    "OptionalDependencyError",
    "FeatureNotAvailableError",
    "PieceError",
    "ModelError",
    "OptionError",
    "ParseError",
    "SearchBudgetError",
    # checks shared by all modules
    "MissingActivityWarning",
    "warn_missing_activities",
    "ignore_missing_activities",
    # result objects
    "Result",
    # utilities
    "count_noun",
    "pluralize",
    "as_rng",
    "humanize_duration",
    "parse_duration",
    "parse_timestamp",
    "to_datetime64",
    "to_seconds",
    "import_optional",
)
_MODELS = (
    "BPMN",
    "DFG",
    "PetriNet",
    "Place",
    "Transition",
    "Marking",
    "ProcessTree",
    "Operator",
    "HeuristicsNet",
    "seq",
    "xor",
    "par",
    "loop",
    "tau",
)

# Top-level name -> module that defines it, loaded on attribute access (``ia.EventLog``).
_NAMES: dict[str, str] = {
    **dict.fromkeys(_CORE, "intarsia.core"),
    **dict.fromkeys(_MODELS, "intarsia.models"),
    "as_log": "intarsia.interop",
    "read_xes": "intarsia.io",
    "read_csv": "intarsia.io",
    "read_parquet": "intarsia.io",
    "write_xes": "intarsia.io",
    "write_csv": "intarsia.io",
    "write_parquet": "intarsia.io",
    "read_jsonl": "intarsia.io",
    "write_jsonl": "intarsia.io",
    "read": "intarsia.io",
    "write": "intarsia.io",
    "set_theme": "intarsia.viz",
    "theme": "intarsia.viz",
}

__all__ = sorted(["__version__", *_SUBMODULES, *_NAMES])

if TYPE_CHECKING:
    from intarsia import core as core
    from intarsia import datasets as datasets
    from intarsia import models as models
    from intarsia import testing as testing
    from intarsia.core import AUTO as AUTO
    from intarsia.core import ColumnNotFoundError as ColumnNotFoundError
    from intarsia.core import EmptyLogError as EmptyLogError
    from intarsia.core import EventLog as EventLog
    from intarsia.core import FeatureNotAvailableError as FeatureNotAvailableError
    from intarsia.core import IntarsiaError as IntarsiaError
    from intarsia.core import MissingActivityWarning as MissingActivityWarning
    from intarsia.core import MissingRoleError as MissingRoleError
    from intarsia.core import MissingValueError as MissingValueError
    from intarsia.core import ModelError as ModelError
    from intarsia.core import OptionalDependencyError as OptionalDependencyError
    from intarsia.core import OptionError as OptionError
    from intarsia.core import ParseError as ParseError
    from intarsia.core import Piece as Piece
    from intarsia.core import PieceError as PieceError
    from intarsia.core import Pipeline as Pipeline
    from intarsia.core import Result as Result
    from intarsia.core import Roles as Roles
    from intarsia.core import SchemaError as SchemaError
    from intarsia.core import SearchBudgetError as SearchBudgetError
    from intarsia.core import Table as Table
    from intarsia.core import Trace as Trace
    from intarsia.core import as_piece as as_piece
    from intarsia.core import as_rng as as_rng
    from intarsia.core import concat as concat
    from intarsia.core import count_noun as count_noun
    from intarsia.core import humanize_duration as humanize_duration
    from intarsia.core import ignore_missing_activities as ignore_missing_activities
    from intarsia.core import import_optional as import_optional
    from intarsia.core import infer_roles as infer_roles
    from intarsia.core import parse_duration as parse_duration
    from intarsia.core import parse_timestamp as parse_timestamp
    from intarsia.core import piece as piece
    from intarsia.core import pipeline as pipeline
    from intarsia.core import pluralize as pluralize
    from intarsia.core import to_datetime64 as to_datetime64
    from intarsia.core import to_seconds as to_seconds
    from intarsia.core import warn_missing_activities as warn_missing_activities
    from intarsia.models import DFG as DFG
    from intarsia.models import HeuristicsNet as HeuristicsNet
    from intarsia.models import Marking as Marking
    from intarsia.models import Operator as Operator
    from intarsia.models import PetriNet as PetriNet
    from intarsia.models import Place as Place
    from intarsia.models import ProcessTree as ProcessTree
    from intarsia.models import Transition as Transition
    from intarsia.models import loop as loop
    from intarsia.models import par as par
    from intarsia.models import seq as seq
    from intarsia.models import tau as tau
    from intarsia.models import xor as xor

    # ---- MODULE AUTHORS: add your static imports below this line, nowhere else. --------
    # When your subpackage lands, add one line per name that `_SUBMODULES` / `_NAMES`
    # already declares for it, so type checkers and IDEs can see it, for example:
    #     from intarsia import discover as discover
    #     from intarsia.io import read_xes as read_xes
    # Append in any order: import sorting is switched off for this block, so the linter
    # accepts whatever order the lines arrive in. Do not add runtime imports and do not
    # edit anything else here.
    # isort: off
    from intarsia import conform as conform
    from intarsia import convert as convert
    from intarsia import discover as discover
    from intarsia import experiment as experiment
    from intarsia import filters as filters
    from intarsia import interop as interop
    from intarsia import io as io
    from intarsia import layout as layout
    from intarsia import ocel as ocel
    from intarsia import org as org
    from intarsia import plot as plot
    from intarsia import predict as predict
    from intarsia import prep as prep
    from intarsia import stats as stats
    from intarsia import viz as viz
    from intarsia.interop import as_log as as_log
    from intarsia.io import read as read
    from intarsia.io import read_csv as read_csv
    from intarsia.io import read_parquet as read_parquet
    from intarsia.io import read_xes as read_xes
    from intarsia.io import write as write
    from intarsia.io import write_csv as write_csv
    from intarsia.io import write_xes as write_xes
    from intarsia.viz import set_theme as set_theme
    from intarsia.viz import theme as theme
    from intarsia.models import BPMN as BPMN
    from intarsia import simulate as simulate
    from intarsia.io import write_parquet as write_parquet
    from intarsia.io import read_jsonl as read_jsonl
    from intarsia.io import write_jsonl as write_jsonl
    # isort: on
    # ---- end of the module authors' block ------------------------------------------------


def __getattr__(name: str) -> Any:
    target = "intarsia." + name if name in _SUBMODULES else _NAMES.get(name)
    if target is None:
        raise AttributeError(f"module 'intarsia' has no attribute {name!r}")
    try:
        module = importlib.import_module(target)
    except ModuleNotFoundError as exc:
        if exc.name != target:
            raise  # the subpackage exists; something *it* imports is missing
        from intarsia.core.errors import FeatureNotAvailableError

        what = f"intarsia.{name}" if name in _SUBMODULES else f"intarsia.{name} (from {target})"
        raise FeatureNotAvailableError(
            f"{what} is declared but the subpackage {target!r} is not part of this build of "
            f"intarsia {__version__} yet."
        ) from None
    if name in _SUBMODULES:
        value: Any = module
    else:
        try:
            value = getattr(module, name)
        except AttributeError:
            from intarsia.core.errors import FeatureNotAvailableError

            raise FeatureNotAvailableError(
                f"intarsia.{name} is declared, but {target!r} does not provide it in this build "
                f"of intarsia {__version__} yet."
            ) from None
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return list(__all__)
