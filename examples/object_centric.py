"""Orders, items and packages at once.

The script behind ``docs/tutorials/object-centric.md``. Needs matplotlib.

Run it with a folder for the results::

    python examples/object_centric.py out/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import intarsia as ia


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)

    ocel = ia.ocel.datasets.order_management()
    print(ocel)
    print(
        ia.ocel.flattening_effects(ocel).select("object_type", "lost_events", "duplicated_events")
    )

    graph = ia.ocel.discover_ocdfg(ocel)
    ia.plot.save(ia.plot.ocdfg(graph, min_share=0.05), out / "objects.svg")

    items = ia.ocel.flatten(ocel, object_type="item")
    waiting = ia.stats.time_between(items, source="place order", target="package delivered")
    items = items.with_case_attr("waiting_duration", waiting)
    chart = ia.plot.duration_chart(items, value="waiting_duration", title="From order to delivery")
    ia.plot.save(chart, out / "waiting.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="folder for the pictures (created if missing)")
    main(parser.parse_args().out)
