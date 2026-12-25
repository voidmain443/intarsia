"""Regenerate the interactive examples: ``uv run python docs/interactive.py``.

Writes the HTML pages in ``docs/assets/interactive/``. The pictures there belong to
``docs/guide/interactive.md`` and are drawn by ``docs/gallery.py``. The output is
deterministic: running the script twice gives byte-identical files.
"""

from __future__ import annotations

from pathlib import Path

import intarsia as ia

OUT = Path(__file__).parent / "assets" / "interactive"


def files() -> dict[str, str]:
    """Every example by file name."""
    orders = ia.datasets.ab_test_example()
    test = ia.plot.animate(
        orders,
        mode="aligned",
        duration=16,
        color_by="arm",
        title="A/B test: all cases start together",
    )
    arrivals = ia.plot.animate(
        orders, duration=16, color_by="arm", title="A/B test: cases as they arrived"
    )
    performance = ia.plot.process_map(orders, metric="median_duration", title="Median waiting time")
    return {
        "ab_test.html": test.to_html(),
        "ab_test_arrivals.html": arrivals.to_html(),
        "process_map.html": performance.to_html(),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in files().items():
        (OUT / name).write_text(text, encoding="utf-8", newline="\n")
        print(f"{name:26s} {len(text.encode()) / 1024:7.1f} KB")


if __name__ == "__main__":
    main()
