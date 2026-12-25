"""From a raw table to a readable process map.

The script behind ``docs/tutorials/raw-table-to-map.md``. Needs pandas and matplotlib.

Run it with a folder for the results::

    python examples/raw_table_to_map.py out/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import intarsia as ia


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)

    # A table with foreign column names and 2% wrong activity names, like a real export.
    noisy = ia.simulate.relabel_events(ia.datasets.purchase_to_pay(), rate=0.02, seed=1)
    export = noisy.to_pandas(case_attributes=True).rename(
        columns={"case_id": "DOC_NO", "activity": "STEP", "timestamp": "FINISHED_AT"}
    )
    log = ia.as_log(
        export,
        case="DOC_NO",
        activity="STEP",
        timestamp="FINISHED_AT",
        case_attributes=["category", "amount"],
    )
    print(log)
    ia.plot.save(ia.plot.process_map(log, legend=False, edge_labels=False), out / "everything.svg")

    usual = log | ia.filters.variant_coverage(fraction=0.85)
    print(f"{usual.n_cases} purchases follow {usual.variants().n_rows} variants")
    ia.plot.save(ia.plot.process_map(usual), out / "usual.svg")
    ia.plot.save(ia.plot.process_map(usual, metric="median_duration"), out / "time.svg")
    ia.plot.save(ia.plot.bottleneck_chart(log, k=6), out / "bottlenecks.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="folder for the pictures (created if missing)")
    main(parser.parse_args().out)
