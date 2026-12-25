"""Every name predeclared in ``intarsia/__init__.py`` resolves once its module exists."""

from __future__ import annotations

import importlib
import importlib.util
import subprocess
import sys

import pytest

import intarsia as ia


def _exists(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


@pytest.mark.parametrize("name", sorted(ia._SUBMODULES))
def test_submodule_resolves(name: str) -> None:
    if not _exists(f"intarsia.{name}"):
        with pytest.raises(ia.FeatureNotAvailableError, match=f"intarsia.{name}"):
            getattr(ia, name)
        pytest.skip(f"intarsia.{name} is not on disk yet")
    assert getattr(ia, name) is importlib.import_module(f"intarsia.{name}")


@pytest.mark.parametrize("name", sorted(ia._NAMES))
def test_name_resolves(name: str) -> None:
    module = ia._NAMES[name]
    if not _exists(module):
        with pytest.raises(ia.FeatureNotAvailableError, match=name):
            getattr(ia, name)
        pytest.skip(f"{module} is not on disk yet")
    assert getattr(ia, name) is getattr(importlib.import_module(module), name)


def test_all_and_dir_cover_every_declared_name() -> None:
    declared = {"__version__", *ia._SUBMODULES, *ia._NAMES}
    assert set(ia.__all__) == declared
    assert declared <= set(dir(ia))
    assert not set(ia._SUBMODULES) & set(ia._NAMES)


def test_core_and_models_public_names_are_reachable_from_the_root() -> None:
    root_only_skips = {
        # advanced or internal-facing names that stay in intarsia.core
        "Auto", "ROLE_NAMES", "DurationLike", "TimestampLike", "Seed", "FunctionPiece",
        "PieceFactory", "as_column", "display_width", "format_cell", "format_grid", "pad",
        "truncate", "resolve_feature", "factorize", "is_missing", "normalize_activities",
        "normalize_case_ids", "REDACTED", "Pipeable", "result_html", "result_text",
        "COUNT", "SECONDS", "SHARE", "format_unit", "SHARE_POINTS", "UnitFrom", "unit_from", "PVALUE",
        "format_difference", "format_timestamps",
        "check_choice", "check_range", "option_error", "nested_lists", "object_array", "plain_scalars",
    "read_only",
    "unmasked", "integer_ids",
        # intarsia.models
        "START", "END", "HeuristicsEdge", "BPMNNode", "BPMNFlow", "LanguageBudgetError", "metric_unit",
    }  # fmt: skip
    for module in (ia.core, ia.models):
        for name in module.__all__:
            if name not in root_only_skips:
                assert getattr(ia, name) is getattr(module, name), name


def test_unknown_attribute_is_a_plain_attribute_error() -> None:
    with pytest.raises(AttributeError, match="no attribute 'nope'") as info:
        ia.nope
    assert not isinstance(info.value, ia.IntarsiaError)
    assert not hasattr(ia, "nope")


def test_missing_submodule_error_is_clear_and_hasattr_safe() -> None:
    missing = [n for n in sorted(ia._SUBMODULES) if not _exists(f"intarsia.{n}")]
    if not missing:
        pytest.skip("all subpackages exist")
    assert not hasattr(ia, missing[0])
    with pytest.raises(ia.FeatureNotAvailableError, match="not part of this build"):
        getattr(ia, missing[0])


def test_version() -> None:
    from importlib.metadata import version

    assert ia.__version__ == version("intarsia") == "0.1.0"


def test_import_is_lazy_and_needs_no_optional_dependency() -> None:
    code = (
        "import sys, intarsia\n"
        "assert 'numpy' not in sys.modules, 'import intarsia must not import numpy'\n"
        "intarsia.EventLog.from_text('ab, a'); intarsia.DFG; intarsia.datasets.simple('L1')\n"
        "heavy = {'pandas', 'polars', 'pyarrow', 'duckdb', 'matplotlib', 'scipy', 'hypothesis'}\n"
        "loaded = heavy & {m.partition('.')[0] for m in sys.modules}\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_new_top_level_names_are_declared() -> None:
    assert {ia._NAMES[n] for n in ("read", "write")} == {"intarsia.io"}
    assert {ia._NAMES[n] for n in ("set_theme", "theme")} == {"intarsia.viz"}


def test_static_imports_match_the_lazy_declarations() -> None:
    """Every ``TYPE_CHECKING`` import names something the lazy tables declare, exactly once."""
    import re
    from pathlib import Path

    source = Path(ia.__file__).read_text(encoding="utf-8")
    block = source[source.index("if TYPE_CHECKING:") : source.index("def __getattr__")]
    static: dict[str, str] = {}
    for module, name, alias in re.findall(
        r"^    from (intarsia[\w.]*) import (\w+) as (\w+)$", block, re.M
    ):
        assert name == alias, f"{name} must be re-exported under its own name"
        assert name not in static, f"{name} is imported twice"
        static[name] = module
    for name, module in static.items():
        if module == "intarsia":
            assert name in ia._SUBMODULES, name
        else:
            assert ia._NAMES.get(name) == module, name
    # the foundation's own names are always there; module authors add theirs when they land
    assert {"core", "models", "datasets", "testing"} <= set(static)
    assert {n for n, m in ia._NAMES.items() if m in ("intarsia.core", "intarsia.models")} <= set(
        static
    )
    for name in sorted(ia._SUBMODULES & set(static)):
        assert _exists(f"intarsia.{name}"), (
            f"static import of intarsia.{name}, which is not on disk"
        )


def test_module_authors_block_is_exempt_from_import_sorting() -> None:
    from pathlib import Path

    source = Path(ia.__file__).read_text(encoding="utf-8")
    start = source.index("# ---- MODULE AUTHORS: add your static imports below this line")
    end = source.index("# ---- end of the module authors' block")
    block = source[start:end]
    first_import = block.index("\n    from intarsia")  # the commented examples are indented deeper
    assert block.index("# isort: off") < first_import < block.rindex("# isort: on")
    assert block.rstrip().endswith("# isort: on")  # nothing is appended after the switch


PACKAGES = [
    "intarsia",
    "intarsia.conform",
    "intarsia.convert",
    "intarsia.core",
    "intarsia.datasets",
    "intarsia.discover",
    "intarsia.experiment",
    "intarsia.filters",
    "intarsia.interop",
    "intarsia.io",
    "intarsia.layout",
    "intarsia.models",
    "intarsia.ocel",
    "intarsia.org",
    "intarsia.plot",
    "intarsia.predict",
    "intarsia.prep",
    "intarsia.simulate",
    "intarsia.stats",
    "intarsia.testing",
    "intarsia.viz",
]

# Submodules that are public under their own name without being in ``__all__``. Every
# other submodule is layout: its public names are re-exported by its package
# (``intarsia.core.errors.SchemaError`` is ``intarsia.core.SchemaError`` and ``ia.SchemaError``).
PUBLIC_SUBMODULES = {
    "intarsia.plot": {"charts"},
    "intarsia.stats": {"toolkit"},
}


def test_the_list_of_packages_is_complete() -> None:
    import pkgutil

    found = {"intarsia"} | {
        f"intarsia.{module.name}" for module in pkgutil.iter_modules(ia.__path__) if module.ispkg
    }
    assert found == set(PACKAGES)
    assert len(PACKAGES) == 21  # the root and 20 subpackages


@pytest.mark.parametrize("name", PACKAGES)
def test_dir_lists_the_public_names_and_nothing_else(name: str) -> None:
    """``dir(package)`` is what tab completion shows in IPython and Jupyter."""
    package = importlib.import_module(name)
    listed = dir(package)
    public = set(package.__all__)
    assert public <= set(listed), sorted(public - set(listed))
    allowed = public | PUBLIC_SUBMODULES.get(name, set())
    extra = sorted(n for n in listed if not n.startswith("_") and n not in allowed)
    assert not extra, f"dir({name}) lists names that are not public: {extra}"
    for submodule in PUBLIC_SUBMODULES.get(name, ()):
        assert submodule in listed
        assert importlib.import_module(f"{name}.{submodule}").__name__ == f"{name}.{submodule}"


def test_hiding_a_name_from_dir_does_not_remove_it() -> None:
    from intarsia.convert import bpmn_to_petri, not_free_choice  # private helpers tests use

    assert callable(bpmn_to_petri)
    assert callable(not_free_choice)
    import intarsia.core.errors
    import intarsia.core.table
    import intarsia.models.dfg

    assert intarsia.core.errors.SchemaError is ia.SchemaError
    assert intarsia.core.table.Table is ia.Table
    assert intarsia.models.dfg.DFG is ia.DFG
    assert "errors" not in dir(ia.core)
    assert "dfg" not in dir(ia.models)
    assert ia.core.errors is intarsia.core.errors  # attribute access is unchanged
    from intarsia.io import writer  # a helper that dir(intarsia.io) no longer lists

    assert callable(writer)
    assert "writer" not in dir(ia.io)
