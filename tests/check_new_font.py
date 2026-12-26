"""Does Korean draw with a font installed after matplotlib first ran? Makes a chart and a diagram.

Usage, with matplotlib's list of fonts already written and a Korean font installed since::

    python -W error tests/check_new_font.py [FOLDER]

matplotlib keeps the list in its cache folder and never notices a later font by itself. This is
what someone meets who follows the library's warning: install a font, restart Python. The CI job
without a Korean font runs it after installing one. The pictures go to FOLDER (default: the
current one). It fails if matplotlib had no list, or knew a Korean font before: then it would
prove nothing.
"""

from __future__ import annotations

import sys
from pathlib import Path


def main(folder: Path) -> str:
    """Draw, and return the family that drew Korean."""
    import matplotlib as mpl

    if not list(Path(mpl.get_cachedir()).glob("fontlist-*.json")):
        raise SystemExit("matplotlib has no list of fonts yet: import matplotlib.font_manager once")
    mpl.use("Agg")
    from matplotlib import font_manager

    before = set(font_manager.get_font_names())

    import intarsia as ia
    from intarsia.viz import _mpl

    log = ia.EventLog.from_text("접수 심사 종료, 접수 종료", start="2024-01-01")
    folder.mkdir(parents=True, exist_ok=True)
    chart = ia.plot.activity_chart(log, title="업무")
    chart.figure.savefig(folder / "chart.png")  # by matplotlib, which warns of missing glyphs
    ia.plot.save(ia.plot.process_map(log), folder / "diagram.png")

    face = _mpl._face_for("가", (), False, False)
    if face is None:
        raise SystemExit("no font draws Korean")
    if face.family in before:
        raise SystemExit(f"matplotlib knew {face.family} already, so this shows nothing")
    if face.family not in chart.get_yticklabels()[0].get_fontfamily():
        raise SystemExit(f"the chart does not use {face.family}")
    return face.family


if __name__ == "__main__":
    if not sys.warnoptions:
        raise SystemExit("run it with python -W error: a missing glyph is only a warning")
    print("Korean is drawn in", main(Path(sys.argv[1] if len(sys.argv) > 1 else ".")))
