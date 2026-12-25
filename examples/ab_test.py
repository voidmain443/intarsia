"""A virtual A/B test: simulate, test, draw, and rehearse the analysis.

The script behind ``docs/tutorials/ab-test.md``. Needs matplotlib.

Run it with a folder for the results::

    python examples/ab_test.py out/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import intarsia as ia
from intarsia import simulate as sim
from intarsia.experiment import conversion, reach, stats, time_between

SHOP = sim.Process(
    ia.seq(
        "visit",
        ia.loop("view product", ia.tau()),
        ia.xor(
            ia.seq(
                "add to cart",
                ia.xor(ia.seq("pay", ia.xor("contact support", ia.tau())), ia.tau()),
            ),
            ia.tau(),
        ),
    ),
    probabilities={
        sim.repeat("view product"): 0.5,
        "add to cart": sim.by("device", mobile=0.30, desktop=0.40),
        "pay": 0.40,
        "contact support": 0.08,
    },
    waits={
        "view product": sim.lognormal(mean="40s", sigma=0.8),
        "add to cart": sim.lognormal(mean="30s", sigma=0.6),
        "pay": sim.lognormal(mean="4min", sigma=0.7),
        "contact support": sim.exponential("1d"),
    },
    arrivals="900/day",
    attributes={"device": sim.categorical({"mobile": 0.6, "desktop": 0.4})},
)
ONE_PAGE = {
    "probabilities": {"pay": 0.46, "contact support": 0.11},
    "scale_waits": {"pay": 0.75},
}


def share_significant(effects: dict[str, dict[str, float]], n_cases: int, runs: int = 40) -> float:
    """How often the test finds a difference in repeated virtual experiments."""
    hits = 0
    for seed in range(runs):
        trial = sim.ab_test(SHOP, effects=effects, n_cases=n_cases, seed=seed)
        hits += ia.experiment.ab_test(trial, metrics=reach("pay"), seed=1)["reach(pay)"].significant
    return hits / runs


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)

    plan = stats.sample_size_proportions(0.34 * 0.40, 0.34 * 0.46, alpha=0.05 / 4, power=0.95)
    print(plan)

    log = sim.ab_test(SHOP, effects=ONE_PAGE, n_cases=21_000, start="2026-03-02", seed=42)
    result = ia.experiment.ab_test(
        log,
        by="arm",
        control="control",
        metrics=[
            reach("pay"),
            time_between("add to cart", "pay"),
            conversion("pay", "contact support"),
            reach("add to cart"),
        ],
        seed=1,
    )
    print(result.summary())

    ia.plot.save(ia.plot.forest_chart(result), out / "effects.png")
    ia.plot.save(ia.plot.difference_map(log, by="arm"), out / "difference.svg")
    movie = ia.plot.animate(log, mode="aligned", color_by="arm", max_cases=200)
    ia.plot.save(movie, out / "experiment.html")

    print(f"found without an effect: {share_significant({}, 5_000):.0%}")
    print(f"found with the effect:   {share_significant(ONE_PAGE, 21_000):.0%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="folder for the pictures (created if missing)")
    main(parser.parse_args().out)
