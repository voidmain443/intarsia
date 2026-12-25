"""Clicks to sessions to funnels.

The script behind ``docs/tutorials/clickstream.md``. Needs matplotlib.

Run it with a folder for the results::

    python examples/clickstream.py out/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import intarsia as ia
from intarsia.experiment import compare_funnel


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)

    # One long history per user, as an analytics tool would export it.
    visits = ia.datasets.web_shop()
    users = ia.as_rng(0).integers(700, size=visits.n_cases)
    clicks = visits.with_case_attr("user", users) | ia.prep.recase(by="user")

    sessions = clicks | ia.prep.sessionize(gap="30min")
    print(f"{clicks.n_cases} users, {sessions.n_cases} sessions")

    steps = ["visit", "add to cart", "start checkout", "purchase"]
    print(ia.stats.funnel(sessions, steps=steps).select("activity", "cases", "conversion"))
    ia.plot.save(ia.plot.funnel_chart(sessions, steps=steps), out / "funnel.png")
    paths = ia.plot.process_map(sessions | ia.prep.collapse_repeats(), paths=0.7, legend=False)
    ia.plot.save(paths, out / "paths.svg")

    devices = compare_funnel(visits, by="device", steps=steps, control="desktop", split=None)
    ia.plot.save(ia.plot.forest_chart(devices), out / "devices.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="folder for the pictures (created if missing)")
    main(parser.parse_args().out)
