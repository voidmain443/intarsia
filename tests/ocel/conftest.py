"""Small hand-written logs shared by the object-centric tests."""

from __future__ import annotations

import pytest

import intarsia as ia


@pytest.fixture
def shop() -> ia.ocel.OCEL:
    """Two orders, three items, two packages; package p1 carries items of both orders.

    ====  =======  ===  ======  =======  =======
    id    what     day  order   items    package
    ====  =======  ===  ======  =======  =======
    e1    place    1    o1      i1 i2
    e2    place    2    o2      i3
    e3    pick     3    o1      i1
    e4    pick     4    o1      i2
    e5    pick     5    o2      i3
    e6    pack     6            i1 i3    p1
    e7    pack     7            i2       p2
    e8    pay      8    o1
    e9    ship     9            i1 i3    p1
    e10   ship     10           i2       p2
    e11   backup   11
    ====  =======  ===  ======  =======  =======
    """
    rows = [
        ("place", 1, "o1", ["i1", "i2"], None),
        ("place", 2, "o2", ["i3"], None),
        ("pick", 3, "o1", ["i1"], None),
        ("pick", 4, "o1", ["i2"], None),
        ("pick", 5, "o2", ["i3"], None),
        ("pack", 6, None, ["i1", "i3"], "p1"),
        ("pack", 7, None, ["i2"], "p2"),
        ("pay", 8, "o1", None, None),
        ("ship", 9, None, ["i1", "i3"], "p1"),
        ("ship", 10, None, ["i2"], "p2"),
        ("backup", 11, None, None, None),
    ]
    return ia.ocel.OCEL.from_event_table(
        [
            {
                "activity": a,
                "timestamp": f"2024-05-{d:02d}",
                "order": o,
                "item": i,
                "package": p,
                "cost": float(d),
            }
            for a, d, o, i, p in rows
        ],
        objects=["order", "item", "package"],
    )
