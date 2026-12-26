"""Same seed, same output, in this process and in another; no global state is touched."""

from __future__ import annotations

import multiprocessing
import pathlib
import random
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import intarsia as ia
from intarsia import simulate as sim
from intarsia.experiment import ab_test, duration, reach
from intarsia.testing import assert_log_equal, assert_table_equal

matplotlib = pytest.importorskip("matplotlib")
plt = pytest.importorskip("matplotlib.pyplot")
pytest.importorskip("scipy")

FINGERPRINTS = textwrap.dedent(
    """
    import matplotlib
    matplotlib.use("Agg")
    import intarsia as ia
    from intarsia import simulate as sim
    from intarsia.experiment import ab_test, duration, reach

    tree = ia.seq("a", ia.xor("b", "c"), ia.par("d", "e"))
    shop = sim.Process(
        ia.seq("visit", ia.loop("browse", "add"), ia.xor("pay", ia.tau())),
        probabilities={"add": 0.4, "pay": 0.3},
        durations={"pay": sim.lognormal("2min", 0.6)},
        waits={"*": sim.exponential("40s")},
        attributes={"device": sim.categorical({"mobile": 0.7, "desktop": 0.3})},
    )
    log = ia.datasets.order_to_cash(n_cases=200, seed=3)
    experiment = ia.datasets.ab_test_example(n_cases=2000, seed=5)
    result = ab_test(experiment, metrics=[reach("purchase"), duration(stat="median")], seed=11)
    print("dataset", log.fingerprint())
    print("play_out", sim.play_out(tree, n_cases=200, seed=7).fingerprint())
    print("process", shop.generate(300, start="2026-01-01", seed=1).fingerprint())
    print("ab_log", sim.ab_test(shop, shop.with_probability("pay", 0.5), n_cases=300, seed=2).fingerprint())
    print("noise", (log | sim.add_noise(swap=0.1, drop=0.1, seed=4)).fingerprint())
    print("sample", ia.filters.sample(log, n=50, seed=9).fingerprint())
    print("twin", sim.fit(log).generate(100, seed=6).fingerprint())
    print("random_tree", sim.random_tree(8, seed=3))
    print("ab_result", result.table().to_records())
    print("stability", sorted(ia.experiment.stability(log, n=20, seed=1).edge_metrics["stability"].items()))
    print("benchmark", ia.predict.benchmark(log).to_records())
    print("map", hash(ia.plot.process_map(log).to_svg()) if False else len(ia.plot.process_map(log).to_svg()))
    print("svg", ia.plot.process_map(log).to_svg() == ia.plot.process_map(log).to_svg())
    print("network", ia.plot.network(ia.org.handover_of_work(log)).to_svg().count("<"))
    """
)


def fingerprints(hash_seed: str) -> str:
    done = subprocess.run(
        [sys.executable, "-c", FINGERPRINTS],
        capture_output=True,
        text=True,
        encoding="locale",
        check=True,
        env={**__import__("os").environ, "PYTHONHASHSEED": hash_seed},
    )
    return done.stdout


@pytest.mark.slow
def test_seeded_results_are_identical_across_processes() -> None:
    first, second = fingerprints("1"), fingerprints("987")
    assert first.count("\n") == 14
    assert first == second


def test_seeded_generators_repeat_themselves() -> None:
    tree = ia.seq("a", ia.xor("b", "c"), ia.par("d", "e"))
    assert_log_equal(
        sim.play_out(tree, n_cases=100, seed=7), sim.play_out(tree, n_cases=100, seed=7)
    )
    assert sim.play_out(tree, n_cases=100, seed=7) != sim.play_out(tree, n_cases=100, seed=8)
    for name in ("order_to_cash", "support_tickets", "web_shop", "ab_test_example"):
        make = getattr(ia.datasets, name)
        assert_log_equal(make(n_cases=120, seed=2), make(n_cases=120, seed=2))
        assert make(n_cases=120, seed=2) != make(n_cases=120, seed=3)
    assert sim.random_tree(7, seed=5) == sim.random_tree(7, seed=5)


def test_seeded_analyses_repeat_themselves(requests_log: ia.EventLog) -> None:
    experiment = ia.datasets.ab_test_example(n_cases=2000)
    metrics = [reach("purchase"), duration(stat="median")]
    assert_table_equal(
        ab_test(experiment, metrics=metrics, seed=3).table(),
        ab_test(experiment, metrics=metrics, seed=3).table(),
    )
    first = ia.experiment.stability(requests_log, n=20, seed=1)
    assert first == ia.experiment.stability(requests_log, n=20, seed=1)
    assert_log_equal(
        ia.filters.sample(requests_log, n=3, seed=1), ia.filters.sample(requests_log, n=3, seed=1)
    )
    assert_table_equal(ia.predict.benchmark(experiment), ia.predict.benchmark(experiment))


def worker_experiment(metrics: dict[str, object]) -> ia.experiment.Experiment:
    return ia.experiment.Experiment(
        ia.filters.sample(n=100) | ia.discover.dfg(),
        logs=ia.datasets.loan_application(n_cases=200),
        params={"sample.n": [50, 100]},
        metrics=metrics,
        repeats=2,
        seed=5,
    )


@pytest.mark.slow
def test_results_do_not_depend_on_the_number_of_workers() -> None:
    experiment = worker_experiment({"precision": ia.conform.precision})
    serial = experiment.run(n_jobs=1).table().drop("runtime")
    parallel = experiment.run(n_jobs=2).table().drop("runtime")
    assert not any(serial["error"].tolist())
    assert_table_equal(parallel, serial)


NOTEBOOK_METRIC = textwrap.dedent(
    """
    import multiprocessing
    import sys
    import warnings
    import intarsia as ia

    def edges(graph):  # lives in __main__ of `python -c`: no new process can import it
        return graph.n_edges

    if __name__ == "__main__":
        multiprocessing.set_start_method(sys.argv[1])
        experiment = ia.experiment.Experiment(
            ia.filters.sample(n=100) | ia.discover.dfg(),
            logs=ia.datasets.loan_application(n_cases=200),
            params={"sample.n": [50, 100]},
            metrics={"edges": edges},
            repeats=2,
            seed=5,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            parallel = experiment.run(n_jobs=2).table()
        serial = experiment.run(n_jobs=1).table()
        # Python's own remark about fork and threads depends on the machine.
        caught = [w for w in caught if w.category is not DeprecationWarning]
        print("warnings", len(caught))
        for warning in caught:
            text = str(warning.message).replace(chr(10), " ")
            print("message", type(warning.message).__name__, text)
        print("errors", any(parallel["error"].tolist()))
        print("same", parallel.drop("runtime").equals(serial.drop("runtime")))
    """
)


def run_like_a_notebook(method: str) -> subprocess.CompletedProcess[str]:
    """Run with ``-I -c`` so that ``sys.path`` is fixed.

    However pytest is started, the metric lives in ``__main__`` of a process without a main
    file, which is what a notebook cell is to a worker process (audit E-015).
    """
    return subprocess.run(
        [sys.executable, "-I", "-c", NOTEBOOK_METRIC, method],
        capture_output=True,
        text=True,
        encoding="locale",
        check=True,
        timeout=600,
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "method", [m for m in ("spawn", "forkserver") if m in multiprocessing.get_all_start_methods()]
)
def test_a_metric_that_workers_cannot_import_gives_a_warning_and_a_serial_run(method: str) -> None:
    """F-002: what a notebook user gets on macOS, Windows and, from Python 3.14, Linux."""
    done = run_like_a_notebook(method)
    lines = done.stdout.splitlines()
    assert lines[0] == "warnings 1", done.stdout + done.stderr
    assert lines[1].startswith("message UserWarning"), lines[1]
    assert "edges" in lines[1], lines[1]
    assert "n_jobs" in lines[1] or "serial" in lines[1], lines[1]
    assert lines[2:] == ["errors False", "same True"]
    assert "Traceback" not in done.stderr


@pytest.mark.slow
@pytest.mark.skipif(sys.platform != "linux", reason="fork is only safe on Linux")
def test_a_notebook_metric_runs_in_forked_workers_without_a_warning() -> None:
    """What a notebook user gets on Linux up to Python 3.13."""
    done = run_like_a_notebook("fork")
    assert done.stdout.splitlines() == ["warnings 0", "errors False", "same True"], done.stderr
    assert "Traceback" not in done.stderr


def test_drawings_are_reproducible(requests_log: ia.EventLog) -> None:
    tree = ia.discover.inductive(requests_log)
    assert ia.plot.process_map(requests_log).to_svg() == ia.plot.process_map(requests_log).to_svg()
    assert ia.plot.process_tree(tree).to_svg() == ia.plot.process_tree(tree).to_svg()
    net = ia.convert.to_petri(tree)
    assert ia.plot.petri_net(net).to_svg() == ia.plot.petri_net(net).to_svg()
    handover = ia.org.handover_of_work(requests_log)
    assert ia.plot.network(handover).to_svg() == ia.plot.network(handover).to_svg()
    first = ia.plot.animate(requests_log).to_svg()
    assert first == ia.plot.animate(requests_log).to_svg()


def exercise_everything_random(log: ia.EventLog) -> None:
    ia.datasets.order_to_cash(n_cases=50)
    sim.play_out(ia.seq("a", ia.xor("b", "c")), n_cases=20)  # seed=None: fresh randomness
    sim.fit(log).generate(20)
    log | sim.add_noise(swap=0.2)
    ia.filters.sample(log, n=3)
    ab_test(ia.datasets.ab_test_example(n_cases=400))
    ia.experiment.stability(log, n=5)
    ia.predict.benchmark(ia.datasets.loan_application(n_cases=100))
    ia.plot.network(ia.org.handover_of_work(log))


def test_no_function_touches_the_global_random_state(requests_log: ia.EventLog) -> None:
    random.seed(123)
    np.random.seed(123)  # noqa: NPY002 - the legacy global state is what must stay untouched
    python_state = random.getstate()
    numpy_state = np.random.get_state()  # noqa: NPY002
    exercise_everything_random(requests_log)
    assert random.getstate() == python_state
    after = np.random.get_state()  # noqa: NPY002
    assert after[0] == numpy_state[0]
    assert np.array_equal(after[1], numpy_state[1])  # type: ignore[arg-type]
    assert after[2:] == numpy_state[2:]


def test_unseeded_calls_really_are_random() -> None:
    tree = ia.seq("a", ia.xor("b", "c", "d"), ia.xor("e", "f", "g"))
    assert sim.play_out(tree, n_cases=200) != sim.play_out(tree, n_cases=200)


def test_drawing_leaves_matplotlib_settings_alone(requests_log: ia.EventLog) -> None:
    before = dict(matplotlib.rcParams)
    backend = matplotlib.get_backend()
    ia.plot.summary_figure(requests_log, theme="dark")
    ia.plot.dotted_chart(requests_log, theme="paper")
    ia.plot.process_map(requests_log).to_svg()
    figure, axes = plt.subplots(figsize=(8, 9))
    ia.plot.process_map(requests_log, ax=axes, theme="dark")
    with ia.theme("dark"):
        ia.plot.variants_chart(requests_log)
    assert dict(matplotlib.rcParams) == before
    assert matplotlib.get_backend() == backend
    assert figure.get_facecolor() == plt.figure().get_facecolor()


def test_saving_a_diagram_opens_no_pyplot_figure(
    requests_log: ia.EventLog, tmp_path: pathlib.Path
) -> None:
    folder = tmp_path
    plt.close("all")
    diagram = ia.plot.process_map(requests_log)
    diagram.save(folder / "map.png")
    diagram.save(folder / "map.pdf")
    ia.plot.animate(requests_log).save(folder / "flow.svg")
    assert plt.get_fignums() == []


def test_saving_charts_in_a_loop_leaves_no_figure_open(
    requests_log: ia.EventLog, tmp_path: pathlib.Path
) -> None:
    """F-016, as decided: charts register with pyplot, and ``ia.plot.save`` closes them."""
    plt.close("all")
    ia.plot.variants_chart(requests_log)
    assert len(plt.get_fignums()) == 1  # what shows a chart in a notebook
    plt.close("all")
    for index in range(25):  # matplotlib warns at 20 open figures, and warnings are errors
        ia.plot.save(ia.plot.variants_chart(requests_log), path=tmp_path / f"variants{index}.png")
        ia.plot.save(ia.plot.summary_figure(requests_log), path=tmp_path / "summary.pdf")
        requests_log | ia.plot.duration_chart() | ia.plot.save(path=tmp_path / "duration.svg")
    assert plt.get_fignums() == []
    assert (tmp_path / "variants24.png").stat().st_size > 0
    chart = ia.plot.variants_chart(requests_log)
    assert ia.plot.save(chart, path=tmp_path / "kept.png", close=False) is not None
    assert len(plt.get_fignums()) == 1


def test_one_save_function_takes_every_kind_of_picture(
    requests_log: ia.EventLog, tmp_path: pathlib.Path
) -> None:
    pictures = {
        "diagram.svg": ia.plot.process_map(requests_log),
        "diagram.png": ia.plot.process_map(requests_log),
        "diagram.html": ia.plot.process_map(requests_log),
        "movie.svg": ia.plot.animate(requests_log),
        "axes.png": ia.plot.dotted_chart(requests_log),
        "figure.pdf": ia.plot.summary_figure(requests_log),
    }
    for name, picture in pictures.items():
        ia.plot.save(picture, path=tmp_path / name)
        assert (tmp_path / name).stat().st_size > 0, name
    assert plt.get_fignums() == []


def test_the_theme_context_restores_the_theme(requests_log: ia.EventLog) -> None:
    plain = ia.plot.process_map(requests_log).to_svg()
    with ia.theme("dark"):
        dark = ia.plot.process_map(requests_log).to_svg()
    assert dark != plain
    assert ia.plot.process_map(requests_log).to_svg() == plain
    assert ia.plot.process_map(requests_log, theme="dark").to_svg() == dark
