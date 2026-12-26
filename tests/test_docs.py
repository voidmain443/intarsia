"""The contributor documentation stays true to the code."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

import intarsia as ia

ROOT = Path(__file__).resolve().parents[1]
ARCHITECTURE = (ROOT / "docs" / "dev" / "architecture.md").read_text(encoding="utf-8")


def test_architecture_lists_every_declared_subpackage() -> None:
    documented = set(re.findall(r"^\| `intarsia\.(\w+)` \|", ARCHITECTURE, flags=re.MULTILINE))
    assert documented == set(ia._SUBMODULES)


def test_architecture_names_exist() -> None:
    for name in set(re.findall(r"\bia\.([A-Za-z_0-9]+)", ARCHITECTURE)):
        assert name in ia.__all__, f"architecture.md mentions ia.{name}, which is not declared"
    log = ia.datasets.request_handling()
    for accessor in re.findall(
        r"^\| `([a-z_]+)`(?:, `[a-z_]+`)* \|", ARCHITECTURE, flags=re.MULTILINE
    ):
        assert hasattr(log, accessor), accessor
    for method in ("filter_events", "filter_cases", "take_cases", "head", "sample", "split_by", "with_column",
                   "with_case_attr", "drop_columns", "with_roles", "map_activities", "lift_to_case",
                   "broadcast_to_events", "pipe", "to_traces", "to_variants", "to_columns", "to_records",
                   "to_pandas", "to_polars", "to_arrow", "describe", "equals", "fingerprint"):  # fmt: skip
        assert re.search(rf"\b{method}\b", ARCHITECTURE), method
        assert callable(getattr(log, method)), method


def test_vectorization_idiom_from_the_architecture_document() -> None:
    log = ia.datasets.request_handling()
    codes, idx = log.activity_codes.astype(np.int64), log.case_index
    inside = idx[1:] == idx[:-1]
    pairs = (codes[:-1] * log.n_activities + codes[1:])[inside]
    assert pairs.shape[0] == log.n_events - log.n_cases == sum(ia.DFG.from_log(log).edges.values())
    first, last = codes[log.offsets[:-1]], codes[log.offsets[1:] - 1]
    assert {log.activities[c] for c in first} == {"register request"}
    assert {log.activities[c] for c in last} == {"pay compensation", "reject request"}
    per_case_sum = np.add.reduceat(log["cost"], log.offsets[:-1])
    assert per_case_sum.tolist() == [int(t["cost"].sum()) for t in log]


def test_piece_example_from_the_architecture_document() -> None:
    @ia.piece
    def top_variants(log: ia.EventLog, /, *, k: int = 10) -> ia.EventLog:
        return log.filter_cases(log.variant_index < k)

    @ia.piece
    def dfg(log: ia.EventLog, /) -> ia.DFG:
        return ia.DFG.from_log(log)

    log = ia.datasets.simple("L1")
    flow = top_variants(k=3) | dfg()
    assert repr(flow) == "top_variants(k=3) | dfg()"
    assert flow.get_params() == {"top_variants.k": 3}
    assert (log | top_variants(k=1) | dfg()).n_edges == 3
    assert flow.with_params({"top_variants.k": 5}).get_params() == {"top_variants.k": 5}
    assert (flow.names, flow["dfg"].name) == (("top_variants", "dfg"), "dfg")


def test_shared_file_markers_exist() -> None:
    init = (ROOT / "src" / "intarsia" / "__init__.py").read_text(encoding="utf-8")
    assert "# ---- MODULE AUTHORS: add your static imports below this line" in init
    assert "# ---- end of the module authors' block" in init
    assert (
        init.index("if TYPE_CHECKING:")
        < init.index("# ---- MODULE AUTHORS")
        < init.index("def __getattr__")
    )
    for path in (
        "pyproject.toml",
        "uv.lock",
        "src/intarsia/__init__.py",
        "src/intarsia/core/**",
        "src/intarsia/models/**",
        "tests/conftest.py",
    ):
        assert f"`{path}`" in ARCHITECTURE, path


def test_readme_example() -> None:
    log = ia.EventLog.from_text("abcd*3, acbd*2, aed")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert repr(log) in readme
    assert repr(ia.DFG.from_log(log)) in readme


def test_package_map_status_matches_the_disk() -> None:
    rows = re.findall(
        r"^\| `intarsia\.(\w+)` \|.*\| ([*\w ]+) \|$", ARCHITECTURE, flags=re.MULTILINE
    )
    status = dict(rows)
    assert set(status) == set(ia._SUBMODULES)
    assert set(status.values()) <= {"**built**", "in progress", "declared"}
    for name, state in status.items():
        on_disk = (ROOT / "src" / "intarsia" / name / "__init__.py").exists()
        if state == "**built**":
            assert on_disk, f"intarsia.{name} is documented as built but is not on disk"
    assert {name for name, state in status.items() if state == "**built**"} >= {
        "core", "models", "datasets", "testing", "interop", "io", "stats", "filters", "prep", "org",
        "discover", "convert", "layout", "viz", "plot",
    }  # fmt: skip


def test_documented_core_additions_exist() -> None:
    from intarsia.core import (
        REDACTED,
        factorize,
        is_missing,
        normalize_activities,
        normalize_case_ids,
    )

    for name in (
        "factorize",
        "normalize_activities",
        "normalize_case_ids",
        "is_missing",
        "REDACTED",
    ):
        assert name in ARCHITECTURE, name
        assert name in ia.core.__all__, name
    assert callable(factorize)
    assert callable(is_missing)
    uniques, codes = factorize(["b", None, "a", "b"])
    labels, remap = normalize_activities(uniques)
    assert (labels, remap[codes].tolist()) == (("a", "b"), [1, -1, 0, 1])
    assert normalize_case_ids(uniques)[0].tolist() == ["a", "b"]
    assert f'"{REDACTED}"' in ARCHITECTURE
    assert "365.25 days" in ARCHITECTURE
    assert ia.humanize_duration(629_000_000) == "19y 49w"
    assert '"19y 49w"' in ARCHITECTURE


def test_sensitive_option_example_from_the_architecture_document() -> None:
    @ia.piece(sensitive=("salt",))
    def pseudonymize(log: ia.EventLog, /, *, salt: str | None = None) -> ia.EventLog:
        return log

    step = pseudonymize(salt="s3cret")
    assert repr(step) == "pseudonymize(salt=***)"
    assert step.get_params(redact=True) == {"pseudonymize.salt": "***"}
    assert step.get_params() == {"pseudonymize.salt": "s3cret"}
    for line in (
        'repr(step)  # "pseudonymize(salt=***)"',
        'step.get_params(redact=True)  # {"pseudonymize.salt": "***"}',
    ):
        assert line in ARCHITECTURE, line
    assert step.sensitive == frozenset({"salt"})  # type: ignore[attr-defined]


def test_dfg_meta_example_from_the_architecture_document() -> None:
    dfg = ia.DFG.from_log(ia.datasets.simple("L1"))
    noted = dfg.with_meta(simplified={"activities": 0.8, "paths": 0.5})
    assert 'dfg.with_meta(simplified={"activities": 0.8, "paths":' in ARCHITECTURE
    assert noted.meta["simplified"]["paths"] == 0.5
    assert noted == dfg
    assert dict(noted.without_meta("simplified").meta) == {}
    assert ia.DFG.from_dict(noted.to_dict()).meta == noted.meta


def test_module_errors_are_documented_when_their_module_exists() -> None:
    import importlib
    import importlib.util

    for module, name in (("intarsia.viz", "RenderError"), ("intarsia.layout", "LayoutError")):
        assert f"`{module}.{name}`" in ARCHITECTURE
        if importlib.util.find_spec(module) is None:
            continue
        error = getattr(importlib.import_module(module), name)
        assert issubclass(error, ia.IntarsiaError)
        assert issubclass(error, ValueError)


def test_checklist_asks_for_checks_on_the_authors_own_paths() -> None:
    checklist = ARCHITECTURE[ARCHITECTURE.index("## 9. How to add a module") :]
    assert "on your own paths" in checklist
    assert "uv run pytest -q tests/<name> src/intarsia/<name>" in checklist
    assert "uv run ruff check src/intarsia/<name> tests/<name>" in checklist
    commands = re.findall(r"^   (uv run .*)$", checklist, flags=re.MULTILINE)
    assert commands
    assert all("<name>" in command for command in commands), commands  # no repo-wide command
    assert "# isort: off" in ARCHITECTURE


def _python_block(marker: str) -> str:
    """The fenced python block of the architecture document that contains ``marker``."""
    blocks = re.findall(r"```python\n(.*?)```", ARCHITECTURE, flags=re.DOTALL)
    (block,) = [b for b in blocks if marker in b]
    return block


def test_units_and_result_examples_from_the_architecture_document() -> None:
    exec(compile(_python_block('units={"mean_duration": "seconds"'), "<units example>", "exec"), {})
    exec(compile(_python_block("class RuleCheck(ia.Result)"), "<result example>", "exec"), {})


def test_documented_batch_two_names_exist() -> None:
    import intarsia.core as core
    from intarsia.models import LanguageBudgetError

    for name in ("warn_missing_activities", "ignore_missing_activities", "MissingActivityWarning",
                 "SearchBudgetError", "Result", "count_noun", "pluralize", "write_parquet"):  # fmt: skip
        assert f"ia.{name}" in ARCHITECTURE or f"`{name}`" in ARCHITECTURE, name
        assert name in ia.__all__, name
        assert getattr(ia, name) is not None
    for name in (
        "Pipeable",
        "result_html",
        "result_text",
        "format_unit",
        "SECONDS",
        "SHARE",
        "COUNT",
    ):
        assert name in ARCHITECTURE, name
        assert name in core.__all__, name
    assert (core.SECONDS, core.SHARE, core.COUNT) == ("seconds", "share", "count")
    for unit in (core.SECONDS, core.SHARE, core.COUNT):
        assert f'| `"{unit}"` |' in ARCHITECTURE
    for method in (
        "with_units",
        "without_units",
        "unit",
        "with_meta",
        "without_meta",
        "to_text",
        "from_dict",
    ):
        assert f"`{method}" in ARCHITECTURE or f"{method}(" in ARCHITECTURE, method
        assert callable(getattr(ia.Table, method)), method
    for method in ("to_text", "plot"):
        assert f"log.{method}(" in ARCHITECTURE
        assert callable(getattr(ia.EventLog, method))
    assert "intarsia.models.LanguageBudgetError" in ARCHITECTURE
    assert issubclass(LanguageBudgetError, ia.SearchBudgetError)
    assert issubclass(LanguageBudgetError, ia.ModelError)
    for layer in (
        "mean_service_time",
        "median_service_time",
        "min_service_time",
        "max_service_time",
    ):
        assert layer in ARCHITECTURE
    assert 'dfg.meta["overlapping_pairs"]' in ARCHITECTURE
    for word in ("`metric`", "`color_by`", "`frequency`"):
        assert word in ARCHITECTURE
    assert "Do not give result classes an `__or__`" not in ARCHITECTURE
    log = ia.EventLog.from_text("ab")
    assert (log | len) == 1  # the document says: subject | callable calls it


# ---------------------------------------------------------------------- doctests without extras

_EXAMPLES = {
    "needs_polars": '''
        """
        >>> import sys
        >>> sys.modules["polars"] = None  # as if polars were not installed
        >>> import polars
        >>> polars.DataFrame()
        """
    ''',
    "needs_pandas_through_intarsia": '''
        """
        >>> import sys
        >>> sys.modules["pandas"] = None
        >>> import intarsia as ia
        >>> ia.Table({"a": [1]}).to_pandas().shape
        (1, 1)
        """
    ''',
    "needs_matplotlib_submodule": '''
        """
        >>> import sys
        >>> sys.modules["matplotlib"] = None
        >>> import matplotlib.pyplot as plt
        """
    ''',
    "unknown_module": '''
        """
        >>> import not_a_real_package_xyz
        """
    ''',
    "plain_error": '''
        """
        >>> 1 / 0
        1
        """
    ''',
    "wrong_output": '''
        """
        >>> 1 + 1
        3
        """
    ''',
    "fine": '''
        """
        >>> 1 + 1
        2
        """
    ''',
}


def test_doctests_needing_a_missing_optional_package_are_skipped(tmp_path: Path) -> None:
    import subprocess
    import sys
    import textwrap

    for name, source in _EXAMPLES.items():
        (tmp_path / f"{name}.py").write_text(textwrap.dedent(source), encoding="utf-8")
    (tmp_path / "none.ini").write_text("[pytest]\n", encoding="utf-8")
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "conftest", "--doctest-modules", "-p", "no:cacheprovider",
         "-p", "no:xdist", "-q", "-rs", "--rootdir", str(tmp_path), "-c", str(tmp_path / "none.ini"), str(tmp_path)],
        cwd=root, capture_output=True, text=True, encoding="locale", timeout=300, check=False,
    )  # fmt: skip
    out = done.stdout + done.stderr
    assert "3 failed, 1 passed, 3 skipped" in out, out
    for package in ("polars", "pandas", "matplotlib"):
        assert f"needs the optional package {package}, which is not installed" in out, out
    for failed in ("unknown_module", "plain_error", "wrong_output"):
        assert (
            f"FAILED {failed}.py::{failed}" in out
            or f"{failed}.py F" in out
            or f"[doctest] {failed}" in out
        ), out
    assert "not_a_real_package_xyz" in out


def test_which_errors_count_as_a_missing_optional_package(request: pytest.FixtureRequest) -> None:
    hook = next(
        plugin
        for plugin in request.config.pluginmanager.get_plugins()
        if hasattr(plugin, "missing_optional_package")
    )
    missing = hook.missing_optional_package
    assert missing(ModuleNotFoundError("No module named 'duckdb'", name="duckdb")) == "duckdb"
    assert missing(ModuleNotFoundError("x", name="matplotlib.pyplot")) == "matplotlib"
    assert missing(ModuleNotFoundError("x", name="scipy")) is None
    assert missing(ImportError("cannot import name", name="pandas")) is None  # installed but broken
    assert missing(ValueError("pandas")) is None
    assert missing(None) is None
    with pytest.raises(ia.OptionalDependencyError) as caught:
        ia.import_optional("not_a_real_package", purpose="the demo")
    assert caught.value.name == "not_a_real_package"
    assert missing(caught.value) == "not_a_real_package"
    outer = RuntimeError("drawing failed")
    outer.__cause__ = caught.value
    assert missing(outer) == "not_a_real_package"  # the cause chain is followed
    assert set(hook.OPTIONAL_PACKAGES) == {"matplotlib", "pandas", "polars", "pyarrow", "duckdb"}
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    for package in hook.OPTIONAL_PACKAGES:
        assert f'"{package}>=' in pyproject


# ---------------------------------------------------------------------- batch 3 conventions


def test_examples_do_not_print_numpy_scalars() -> None:
    """NumPy 1.26 and 2 print scalars differently: no example may end in such a repr."""
    import doctest
    import importlib
    import pkgutil

    import intarsia.core
    import intarsia.models
    import intarsia.testing

    finder = doctest.DocTestFinder()
    offending = []
    for package in (intarsia.core, intarsia.models, intarsia.testing):
        names = [m.name for m in pkgutil.walk_packages(package.__path__, package.__name__ + ".")]
        for module in [
            package,
            *(importlib.import_module(n) for n in names if not n.endswith(".bpmn")),
        ]:
            for test in finder.find(module, module=module):
                offending += [
                    f"{test.name}: {example.source.strip()}"
                    for example in test.examples
                    if re.search(r"\b(np|numpy)\.\w+\(|np\.(True|False)_", example.want)
                ]
    assert offending == []
    assert "Examples print the same on every supported NumPy" in ARCHITECTURE


def test_every_public_name_of_core_and_models_has_an_example() -> None:
    import inspect

    import intarsia.core
    import intarsia.models

    missing = []
    for package in (intarsia.core, intarsia.models):
        for name in package.__all__:
            value = getattr(package, name)
            if not (inspect.isclass(value) or inspect.isroutine(value) or callable(value)):
                continue  # constants and type aliases
            if name.startswith("BPMN"):
                continue  # the discovery author's
            if inspect.isclass(value) and issubclass(value, BaseException | Warning):
                continue  # errors are shown where they are raised
            if ">>>" not in (inspect.getdoc(value) or ""):
                missing.append(f"{package.__name__}.{name}")
    assert missing == []


def test_documented_batch_three_rules_and_names() -> None:
    import intarsia.core as core
    from intarsia.models import metric_unit

    for name in ("OptionError",):
        assert f"ia.{name}" in ARCHITECTURE
        assert name in ia.__all__
    for name in ("check_range", "check_choice", "option_error", "read_only", "object_array",
                 "nested_lists", "integer_ids", "is_missing"):  # fmt: skip
        assert name in ARCHITECTURE, name
        assert name in core.__all__, name
    assert "intarsia.models.metric_unit" in ARCHITECTURE
    assert metric_unit("mean_duration") == "seconds"
    for phrase in (
        "Arrays that intarsia objects hand out are read-only",
        "What is not a piece, on purpose",
        "Two subjects of equal standing",
        "Built-in errors that remain legitimate",
        "Integers are never narrowed without a range check",
        "`int64`, `uint64` or `str`",
        "Examples run on NumPy alone, or are skipped",
        "Every table the library returns is tagged",
        "no NumPy warning escapes",
    ):
        assert phrase in ARCHITECTURE, phrase
    # the error table names real classes with the stated built-in bases
    rows = re.findall(r"^  \| .* \| `ia\.(\w+)`[^|]*\| (.*) \|$", ARCHITECTURE, flags=re.MULTILINE)
    assert len(rows) >= 12
    for name, bases in rows:
        error = getattr(ia, name)
        assert issubclass(error, ia.IntarsiaError), name
        for base in re.findall(r"`(\w+)`", bases):
            assert issubclass(
                error, getattr(ia, base, None) or getattr(__import__("builtins"), base)
            ), (name, base)
    assert dict(ia.EventLog.from_text("ab").variants().units) == {
        "cases": "count",
        "share": "share",
    }


def test_opening_a_text_file_without_an_encoding_fails(tmp_path: Path) -> None:
    """Such a file is read as cp1252 on Windows only; see the root ``conftest.py``."""
    import sys

    if not sys.flags.warn_default_encoding:
        pytest.skip("checked with pytest -n, or with PYTHONWARNDEFAULTENCODING=1")
    with pytest.raises(EncodingWarning):
        (tmp_path / "x.txt").write_text("→")
