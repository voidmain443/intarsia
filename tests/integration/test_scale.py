"""The standard pipeline on large logs, with a time budget per stage.

The budgets are loose upper bounds (roughly ten times what a loaded 16-core laptop
needed), so that only a change of complexity class fails a test. Run the heavy one with
``pytest -m slow tests/integration/test_scale.py -s`` to see the measured timings.

Every stage runs once on a small log before the clock starts. The first call of a stage
imports what it needs (pandas, polars, pyarrow.parquet, matplotlib...), and in a fresh
environment, where no bytecode is compiled yet and other test processes compete for the
disk, such an import alone can take seconds: the budgets are for the work on the events.
"""

from __future__ import annotations

import pathlib
import time
from collections.abc import Callable
from typing import Any

import pytest

import intarsia as ia
from intarsia import filters as f
from intarsia import simulate as sim

Stage = tuple[str, float, Callable[[], Any]]


def standard_pipeline(log: ia.EventLog, folder: pathlib.Path, scale: float) -> list[Stage]:
    """The stages a first analysis goes through, with seconds allowed at one million events."""
    tree = ia.discover.inductive(log)
    funnel = ["create order", "ship order", "receive payment"]
    stages: list[Stage] = [
        ("to_pandas", 10, lambda: log.to_pandas()),
        ("as_log(pandas)", 10, lambda: ia.as_log(log.to_pandas())),
        ("as_log(polars)", 15, lambda: ia.as_log(log.to_polars())),
        ("as_log(arrow)", 10, lambda: ia.as_log(log.to_arrow())),
        ("write parquet", 10, lambda: ia.io.write(log, folder / "log.parquet")),
        ("read parquet", 10, lambda: ia.io.read(folder / "log.parquet")),
        ("write csv", 40, lambda: ia.write_csv(log, folder / "log.csv")),
        ("read csv", 40, lambda: ia.read_csv(folder / "log.csv")),
        ("write xes", 40, lambda: ia.write_xes(log, folder / "log.xes")),
        ("read xes", 120, lambda: ia.read_xes(folder / "log.xes")),
        ("stats.summary", 5, lambda: ia.stats.summary(log)),
        ("stats.variants", 5, lambda: ia.stats.variants(log)),
        ("stats.bottlenecks", 5, lambda: ia.stats.bottlenecks(log)),
        ("stats.funnel", 5, lambda: ia.stats.funnel(log, steps=funnel, within="30d")),
        (
            "filters chain",
            5,
            lambda: (
                log
                | f.case_length(min=4)
                | f.top_variants(k=5)
                | f.activities(drop="send reminder")
            ),
        ),
        ("prep.sessionize", 15, lambda: ia.prep.sessionize(log, gap="30min")),
        ("discover.dfg", 5, lambda: ia.discover.dfg(log)),
        ("discover.heuristics", 5, lambda: ia.discover.heuristics(log)),
        ("discover.inductive", 5, lambda: ia.discover.inductive(log, noise=0.2)),
        ("conform.fitness", 10, lambda: ia.conform.fitness(log, model=tree)),
        ("conform.token_replay", 10, lambda: ia.conform.token_replay(log, model=tree)),
        ("conform.precision", 10, lambda: ia.conform.precision(log, model=tree)),
        ("plot.process_map svg", 10, lambda: ia.plot.process_map(log).to_svg()),
        ("plot.process_map png", 10, lambda: ia.plot.process_map(log).save(folder / "map.png")),
        (
            "plot.dotted_chart",
            15,
            lambda: ia.plot.dotted_chart(log).figure.savefig(folder / "d.png"),
        ),
        ("plot.summary_figure", 20, lambda: ia.plot.summary_figure(log).savefig(folder / "s.png")),
        ("plot.animate", 10, lambda: ia.plot.animate(log).to_svg()),
        ("simulate.fit", 20, lambda: sim.fit(log)),
        ("simulate.play_out", 15, lambda: sim.play_out(tree, n_cases=log.n_cases, seed=1)),
        (
            "experiment.ab_test",
            15,
            lambda: ia.experiment.ab_test(log, by="customer", control="new", seed=1),
        ),
        ("predict.prefixes", 10, lambda: ia.predict.prefixes(log)),
    ]
    return [(name, max(2.0, budget * scale), run) for name, budget, run in stages]


def run_stages(stages: list[Stage]) -> dict[str, float]:
    timings: dict[str, float] = {}
    for name, _, run in stages:
        started = time.perf_counter()
        run()
        timings[name] = time.perf_counter() - started
    return timings


def report(timings: dict[str, float], log: ia.EventLog) -> str:
    lines = [f"{log.n_events:,} events in {log.n_cases:,} cases"]
    lines += [f"  {name:<24}{seconds:8.3f} s" for name, seconds in timings.items()]
    return "\n".join(lines)


def warm_up(folder: pathlib.Path) -> None:
    """Run every stage once on a small log: imports and caches are not what is measured."""
    small = ia.datasets.order_to_cash(n_cases=200)
    warm = folder / "warm_up"
    warm.mkdir()
    run_stages(standard_pipeline(small, warm, scale=1.0))


def check(log: ia.EventLog, folder: pathlib.Path, scale: float) -> None:
    warm_up(folder)
    stages = standard_pipeline(log, folder, scale)
    timings = run_stages(stages)
    print("\n" + report(timings, log))
    too_slow = {
        name: (round(timings[name], 2), budget)
        for name, budget, _ in stages
        if timings[name] > budget
    }
    assert not too_slow, f"(seconds taken, seconds allowed): {too_slow}"


def test_a_hundred_thousand_events_go_through_the_standard_pipeline(
    tmp_path: pathlib.Path,
) -> None:
    log = ia.datasets.order_to_cash(n_cases=14_500)
    assert 95_000 < log.n_events < 105_000
    check(log, tmp_path, scale=0.2)


@pytest.mark.slow
def test_a_million_events_go_through_the_standard_pipeline(tmp_path: pathlib.Path) -> None:
    log = ia.datasets.order_to_cash(n_cases=145_000)
    assert 990_000 < log.n_events < 1_020_000
    check(log, tmp_path, scale=1.0)


@pytest.mark.slow
def test_a_million_events_with_many_variants(tmp_path: pathlib.Path) -> None:
    """A less regular process: thousands of variants instead of a handful."""
    log = ia.datasets.support_tickets(n_cases=122_000)
    assert log.n_events > 950_000
    small = ia.datasets.support_tickets(n_cases=200)  # the same calls once, untimed
    ia.conform.token_replay(small, model=ia.discover.inductive(small, noise=0.2))
    ia.plot.process_map(small).to_svg()
    started = time.perf_counter()
    variants = ia.stats.variants(log)
    graph = ia.discover.dfg(log)
    tree = ia.discover.inductive(log, noise=0.2)
    replay = ia.conform.token_replay(log, model=tree)
    svg = ia.plot.process_map(log).to_svg()
    seconds = time.perf_counter() - started
    print(f"\n{log.n_events:,} events, {variants.n_rows:,} variants: {seconds:.2f} s")
    assert variants.n_rows > 1000
    assert graph.n_cases == log.n_cases
    assert 0.0 < replay.fitness <= 1.0
    assert "<svg" in svg
    assert seconds < 120
