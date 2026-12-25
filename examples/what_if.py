"""What if? Learn a simulator from a log and compare scenarios.

The script behind ``docs/tutorials/what-if.md``. Needs matplotlib.

Run it with a folder for the results::

    python examples/what_if.py out/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import intarsia as ia
from intarsia import simulate as sim

IDEAS = {
    "fewer document requests": {"probabilities": {"request documents": 0.10}},
    "appraisal in half the time": {"scale_waits": {"appraise collateral": 0.5}},
    "customers answer sooner": {"scale_waits": {"accept offer": 0.5, "decline offer": 0.5}},
}


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)

    log = ia.datasets.loan_application(n_cases=2000)
    twin = sim.fit(log, flow="tree")
    copy = twin.generate(n_cases=2000, seed=1)
    print(sim.evaluate(log, copy).select("metric", "distance"))

    worlds = sim.scenarios(twin, IDEAS, n_cases=5000, start="2025-01-06", seed=1)
    before = worlds["baseline"].case_durations()
    for name in IDEAS:
        after = worlds[name].case_durations()
        print(f"{name:<28} {after.mean() / before.mean() - 1:+.1%} mean duration")

    chart = ia.plot.compare_distributions(
        before,
        worlds["customers answer sooner"].case_durations(),
        labels=("as it is", "customers answer sooner"),
        unit="duration",
    )
    ia.plot.save(chart, out / "scenario.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="folder for the pictures (created if missing)")
    main(parser.parse_args().out)
