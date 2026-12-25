"""One concept, one spelling across the modules.

The second half are the regression tests of the first-user review: each names its finding
(``F-0xx``), which the fix round closed. A test that fails again gets a strict xfail with
the number of a new finding (``R-0xx``).
"""

from __future__ import annotations

import inspect
import pathlib

import pytest

import intarsia as ia
from intarsia import simulate as sim
from intarsia.experiment import ab_test, duration, reach


@pytest.fixture(scope="module")
def log() -> ia.EventLog:
    return ia.datasets.request_handling()


@pytest.fixture(scope="module")
def tree(log: ia.EventLog) -> ia.ProcessTree:
    return ia.discover.inductive(log)


# --- things that are consistent, and should stay so ----------------------------------------


def test_conformance_measures_take_the_log_and_a_model_keyword(
    log: ia.EventLog, tree: ia.ProcessTree
) -> None:
    for name in ("fitness", "precision", "generalization", "quality", "alignments", "token_replay"):
        measure = getattr(ia.conform, name)
        assert measure(log, model=tree) is not None
        assert (log | measure(model=tree)) is not None


def test_everything_random_calls_its_seed_seed() -> None:
    import importlib

    for module_name in ("filters", "simulate", "experiment", "predict", "ocel", "plot"):
        module = importlib.import_module(f"intarsia.{module_name}")
        for name in module.__all__:
            try:
                parameters = inspect.signature(getattr(module, name)).parameters
            except (TypeError, ValueError):
                continue
            for wrong in ("random_state", "rng", "random_seed"):
                assert wrong not in parameters, f"{module_name}.{name}({wrong}=)"


def test_every_result_object_offers_a_table(log: ia.EventLog, tree: ia.ProcessTree) -> None:
    results = [
        ia.conform.alignments(log, model=tree),
        ia.conform.precision(log, model=tree),
        ia.conform.soundness(ia.convert.to_petri(tree)),
        ia.conform.footprint_conformance(log, model=tree),
        ia.conform.rules.check(log, rules=[ia.conform.rules.starts_with("register request")]),
        ab_test(ia.datasets.ab_test_example(n_cases=400), metrics=[duration()], seed=1),
    ]
    for result in results:
        assert isinstance(result.table(), ia.Table), type(result).__name__


def test_models_logs_tables_and_diagrams_show_themselves_in_a_notebook(
    log: ia.EventLog, tree: ia.ProcessTree
) -> None:
    assert "<div" in log._repr_html_()
    assert "<table" in ia.stats.variants(log)._repr_html_()
    models = (ia.discover.dfg(log), ia.discover.heuristics(log), tree, ia.convert.to_petri(tree))
    for model in models:
        assert model._repr_svg_().lstrip().startswith("<svg"), type(model).__name__
        assert "\n" not in repr(model)
    diagram = ia.plot.process_map(log)
    assert diagram._repr_svg_().lstrip().startswith("<svg")
    assert "<script" in diagram.interactive()._repr_html_()
    assert "<svg" in ia.plot.animate(log)._repr_html_()
    assert "<div" in ia.ocel.datasets.order_management()._repr_html_()


def test_error_messages_say_what_to_do(log: ia.EventLog) -> None:
    with pytest.raises(ia.SchemaError, match="case=<case column>"):
        ia.as_log([{"order": 1, "step": "a"}])
    with pytest.raises(ia.SchemaError, match="Available columns"):
        ia.as_log([{"order": 1, "step": "a"}], case="oder", activity="step")
    with pytest.raises(ia.SchemaError, match="timestamp_format"):
        ia.as_log({"case_id": [1], "activity": ["a"], "timestamp": ["31/01/2024"]})
    with pytest.raises(ia.MissingRoleError, match="with_roles"):
        ia.stats.bottlenecks(ia.EventLog.from_text("abc"))
    with pytest.raises(ia.ColumnNotFoundError, match="columns are"):
        ia.filters.attribute(log, column="tierr", keep="gold")
    with pytest.raises(ia.PieceError, match="known keys"):
        ia.experiment.Experiment(ia.filters.top_variants(), logs=log, params={"kk": [1]})
    with pytest.raises(ia.ModelError, match="activities are"):
        sim.Process(ia.seq("a", ia.xor("b", "c")), probabilities={"bb": 0.2})
    with pytest.raises(ia.PieceError, match=r"top_variants\(k=5\)"):
        ia.filters.top_variants(5)  # type: ignore[call-overload]
    with pytest.raises(ia.OptionError, match="control="):
        ab_test(ia.datasets.request_handling(), by="channel", metrics=[duration()])
    with ia.ignore_missing_activities():
        nothing = log | ia.filters.contains(activity="nope")
    with pytest.raises(ia.EmptyLogError, match="check the filters"):
        ia.discover.inductive(nothing)


# --- regression tests of the review's findings ------------------------------------------------------------------------------


def test_simplicity_is_called_like_the_other_quality_dimensions(
    log: ia.EventLog, tree: ia.ProcessTree
) -> None:
    """F-007: all four dimensions take (log, model=...); simplicity also takes the model alone."""
    assert 0.0 <= ia.conform.simplicity(log, model=tree) <= 1.0
    assert ia.conform.simplicity(tree) == ia.conform.simplicity(log, model=tree)


def test_predict_evaluate_takes_the_log_first(log: ia.EventLog) -> None:
    """F-006: the log is the subject and the model is ``model=``, as in conform."""
    model = ia.predict.Markov().fit(log)
    assert ia.predict.score(log, model=model) >= 0.0
    assert ia.predict.evaluate(log, model=model).n_rows > 0
    assert (log | ia.predict.evaluate(model=model)).n_rows > 0


def test_experiment_result_table_is_a_method_like_everywhere_else(log: ia.EventLog) -> None:
    run = ia.experiment.Experiment(ia.filters.top_variants() | ia.discover.dfg(), logs=log).run()
    assert isinstance(run.table(), ia.Table)  # F-008


def test_generate_accepts_n_cases_like_its_siblings() -> None:
    process = sim.Process(ia.seq("a", "b"))
    assert sim.play_out(ia.seq("a", "b"), n_cases=5, seed=1).n_cases == 5
    assert process.generate(n_cases=5, seed=1).n_cases == 5  # F-009
    assert process.generate(5, seed=1) == process.generate(n_cases=5, seed=1)


def test_difference_map_splits_a_log_by_an_attribute() -> None:
    experiment = ia.datasets.ab_test_example(n_cases=600)
    assert ab_test(experiment, by="arm", metrics=[duration()], seed=1) is not None
    svg = ia.plot.difference_map(experiment, by="arm").to_svg()  # F-010
    assert "control" in svg
    assert "treatment" in svg
    assert "A → B" not in svg


def test_result_objects_show_a_table_in_a_notebook(log: ia.EventLog, tree: ia.ProcessTree) -> None:
    """F-011: a cell that ends in a result shows its summary line above its table."""
    run = ia.experiment.Experiment(ia.filters.top_variants() | ia.discover.dfg(), logs=log).run()
    results = [
        ab_test(ia.datasets.ab_test_example(n_cases=400), metrics=[duration()], seed=1),
        run,
        ia.conform.alignments(log, model=tree),
        ia.conform.token_replay(log, model=tree),
        ia.conform.precision(log, model=tree),
        ia.conform.soundness(ia.convert.to_petri(tree)),
        ia.conform.footprint_conformance(log, model=tree),
        ia.conform.rules.check(log, rules=[ia.conform.rules.starts_with("register request")]),
    ]
    for result in results:
        assert isinstance(result, ia.Result), type(result).__name__
        assert "<table" in result._repr_html_(), type(result).__name__
        assert "\n" not in repr(result), type(result).__name__
        assert str(result).splitlines()[0] == repr(result), type(result).__name__


def test_a_misspelled_activity_is_noticed(log: ia.EventLog) -> None:
    """F-015: a name that is not in the log warns wherever it means "no match"."""
    with pytest.raises(ia.IntarsiaError, match="decdie"):
        ia.plot.process_map(log, highlight=["decdie"])
    calls = {
        "funnel": lambda: ia.stats.funnel(log, steps=["register request", "decdie"]),
        "conversion": lambda: ia.stats.conversion(log, start="register request", goal="decdie"),
        "contains": lambda: ia.filters.contains(log, activity="decdie"),
        "rules": lambda: ia.conform.rules.check(
            log, rules=[ia.conform.rules.starts_with("decdie")]
        ),
        "reach": lambda: ab_test(log, by="channel", control="web", metrics=[reach("decdie")]),
    }
    for name, call in calls.items():
        with pytest.warns(ia.MissingActivityWarning, match="decdie"):
            call()
        with ia.ignore_missing_activities():
            assert call() is not None, name
    with pytest.warns(ia.MissingActivityWarning, match="Did you mean 'decide'"):
        ia.stats.funnel(log, steps=["register request", "decdie"])


def test_io_write_accepts_an_object_centric_log(tmp_path: pathlib.Path) -> None:
    """F-017: io.save / load / write / read take an OCEL and an OCDFG like any other object."""
    ocel = ia.ocel.datasets.order_management()
    ia.io.save(ocel, tmp_path / "orders.json")
    assert ia.io.load(tmp_path / "orders.json") == ocel
    ia.io.write(ocel, tmp_path / "orders.jsonocel")
    assert ia.io.read(tmp_path / "orders.jsonocel") == ocel
    graph = ia.ocel.discover_ocdfg(ocel)
    ia.io.save(graph, tmp_path / "graph.json")
    assert ia.io.load(tmp_path / "graph.json") == graph


def test_top_level_readers_and_writers_come_in_pairs() -> None:
    for kind in ("csv", "xes", "parquet", "jsonl", "arrow"):
        assert hasattr(ia, f"read_{kind}") == hasattr(ia, f"write_{kind}"), kind
    assert all(hasattr(ia, f"read_{kind}") for kind in ("csv", "xes", "parquet", "jsonl"))  # F-018


def test_reprs_use_the_singular_for_one(log: ia.EventLog) -> None:
    run = ia.experiment.Experiment(ia.filters.top_variants(), logs=log, params={"k": [1, 2]}).run()
    assert "1 parameter " in repr(run)  # F-019
    check = ia.conform.rules.check(log, rules=[ia.conform.rules.starts_with("register request")])
    assert "1 rule " in repr(check) or repr(check).endswith("1 rule)")


def test_speeding_up_an_activity_on_the_default_twin() -> None:
    """F-020: an activity name is a what-if on the default (Markov) twin too."""
    real = ia.datasets.support_tickets(n_cases=300)
    assert sim.fit(real, waits="activity").with_wait("close ticket", scale=0.5) is not None
    twin = sim.fit(real)
    base = twin.generate(n_cases=300, seed=2)
    faster = twin.with_wait("close ticket", scale=0.5).generate(n_cases=300, seed=2)
    assert faster.case_durations().mean() < base.case_durations().mean()
    assert faster.to_variants() == base.to_variants()
    fewer = twin.with_probability("reopen ticket", scale=0.0).generate(n_cases=300, seed=2)
    assert "reopen ticket" not in fewer.activities
    days = "datetime64[D]"
    assert base.timestamps.min().astype(days) == real.timestamps.min().astype(days)


# --- regression tests of the second review ---------------------------------------------------------


def test_a_rule_that_forbids_an_activity_is_quiet_when_the_log_complies(log: ia.EventLog) -> None:
    """R-002: absence is what these rules demand; where a typo would pass vacuously it warns."""
    rules = ia.conform.rules
    forbidding = [
        rules.never_follows("pay compensation", "refund"),
        rules.never_together("decide", "refund"),
        rules.at_most("refund", 0),
    ]
    assert ia.conform.rules.check(log, rules=forbidding).table().n_rows == 3
    with pytest.warns(ia.MissingActivityWarning, match="refund"):
        ia.conform.rules.check(log, rules=[rules.at_most("refund", 1)])


def test_difference_map_of_three_arms_says_what_to_do(log: ia.EventLog) -> None:
    """R-003: the error is the function's own and shows the call to write."""
    with pytest.raises(ia.OptionError, match=r"difference_map\(.*treatment=") as caught:
        ia.plot.difference_map(log, by="channel", control="web")
    assert "compare_process()" not in str(caught.value)
    svg = ia.plot.difference_map(log, by="channel", control="web", treatment="phone").to_svg()
    assert "phone" in svg
    assert "web" in svg


def test_a_log_writes_itself_in_the_notation_it_reads(log: ia.EventLog) -> None:
    """R-007: labels with spaces are written with ' > ' and read back."""
    text = log.to_text()
    assert "register request > " in text
    assert ia.EventLog.from_text(text).to_variants() == log.to_variants()
    simple = ia.datasets.simple("L2")
    assert ia.EventLog.from_text(simple.to_text()).to_variants() == simple.to_variants()
