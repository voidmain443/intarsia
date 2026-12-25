"""A baseline for predictive monitoring.

The script behind ``docs/tutorials/prediction.md``. Needs matplotlib.

Run it with a folder for the results::

    python examples/prediction.py out/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import intarsia as ia


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)

    log = ia.datasets.loan_application(n_cases=3000)
    table = ia.predict.benchmark(log, task="remaining_time")
    print(table.select("model", "encoding", "mae", "nmae"))

    train, test = ia.predict.temporal_split(log, test=0.2)
    models = {
        "always the average": ia.predict.MeanBaseline(),
        "transition system": ia.predict.TransitionSystem(),
    }
    rows = [
        {"progress": row["progress"], "mae": row["mae"], "model": name}
        for name, model in models.items()
        for row in ia.predict.evaluate(test, model=model.fit(train), by="earliness", bins=5).rows()
    ]
    errors = ia.Table.from_records(rows, units={"mae": "seconds"})
    chart = ia.plot.metric_chart(errors, metric="mae", x="progress", by="model")
    ia.plot.save(chart, out / "error.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="folder for the pictures (created if missing)")
    main(parser.parse_args().out)
