"""The object-centric diagram: what it contains, not what it looks like."""

from __future__ import annotations

import pytest

import intarsia as ia

o = ia.ocel


def test_contents(shop: o.OCEL) -> None:
    svg = o.plot_ocdfg(shop, title="My <shop>").to_svg()
    for text in (
        "place",
        "pick",
        "ship",
        "order",
        "item",
        "package",
        "My &lt;shop&gt;",
        "Object types",
    ):
        assert text in svg
    assert "Object types" not in o.plot_ocdfg(shop, legend=False).to_svg()


def test_same_picture_from_log_and_graph(shop: o.OCEL) -> None:
    svg = o.plot_ocdfg(shop).to_svg()
    assert shop.plot().to_svg() == svg
    assert shop.ocdfg().plot().to_svg() == svg
    assert (shop | o.discover_ocdfg() | o.plot_ocdfg(theme="dark")).to_svg() != svg
    inline = shop.ocdfg()._repr_svg_()
    assert inline is not None
    assert inline.startswith("<svg")


@pytest.mark.parametrize("direction", ["TB", "LR", "BT", "RL"])
@pytest.mark.parametrize("theme", ["light", "dark", "paper"])
def test_options(shop: o.OCEL, direction: str, theme: str) -> None:
    diagram = o.plot_ocdfg(
        shop, direction=direction, theme=theme, metric="mean_duration", min_share=0.1
    )
    assert "2d 8h" in diagram.to_svg()  # items wait 7/3 days between pick and pack


def test_colors_do_not_depend_on_the_selection(shop: o.OCEL) -> None:
    from intarsia.viz import get_theme

    third = get_theme("light").categorical[2].lower()
    assert third in o.plot_ocdfg(shop, object_types="package", theme="light").to_svg().lower()


def test_axes(shop: o.OCEL) -> None:
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    ax = Figure(figsize=(8, 11)).subplots()
    assert o.plot_ocdfg(shop, ax=ax) is ax


def test_hangul_and_errors() -> None:
    ocel = o.OCEL.from_event_table(
        {"activity": ["주문 접수", "배송"], "timestamp": ["2024", "2025"], "주문": ["가", "가"]},
        objects=["주문"],
    )
    assert "주문 접수" in ocel.plot().to_svg()
    with pytest.raises(ia.IntarsiaError, match="direction"):
        o.plot_ocdfg(ocel, direction="up")
    with pytest.raises(ia.IntarsiaError, match="metric"):
        o.plot_ocdfg(ocel, metric="speed")
