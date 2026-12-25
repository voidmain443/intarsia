"""Which discovery algorithm? A parameter grid with a known right answer.

The script behind ``docs/tutorials/compare-algorithms.md``. Needs matplotlib.

Run it with a folder for the results::

    python examples/compare_algorithms.py out/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import intarsia as ia
from intarsia.experiment import Experiment


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)

    truth = ia.datasets.process("purchase_to_pay").flow
    log = ia.simulate.add_noise(ia.datasets.purchase_to_pay(), swap=0.02, drop=0.01, seed=1)

    run = Experiment(
        ia.discover.inductive(),
        logs=log,
        params={"inductive.noise": [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]},
        metrics={"fitness": ia.conform.fitness, "precision": ia.conform.precision},
    ).run()
    print(run.table().select("inductive.noise", "fitness", "precision"))
    ia.plot.save(ia.plot.metric_chart(run, metric="precision"), out / "precision.png")

    best = ia.discover.inductive(log, noise=0.1)
    normal_form = ia.convert.reduce_tree(sort=True)
    print("found the true process:", (best | normal_form) == (truth | normal_form))
    ia.plot.petri_net(ia.convert.to_petri(best)).save(out / "model.svg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="folder for the pictures (created if missing)")
    main(parser.parse_args().out)
