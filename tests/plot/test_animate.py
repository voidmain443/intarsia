"""Tests of intarsia.plot.animate: the log replayed on its process map."""

from __future__ import annotations

import random
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from html.parser import HTMLParser

import pytest

import intarsia as ia
from intarsia.core import MissingRoleError
from intarsia.plot import Animation
from intarsia.plot._player import SCRIPT
from intarsia.viz import Diagram, RenderError

SVG = "{http://www.w3.org/2000/svg}"
T0 = datetime(2025, 3, 3, 8, 0)


def log_of(cases: list[list[tuple[str, float]]], **attributes: list[str]) -> ia.EventLog:
    """A log from ``[(activity, hours since T0), ...]`` per case."""
    rows = []
    for case, events in enumerate(cases):
        for activity, hours in events:
            row = {"case_id": case, "activity": activity, "timestamp": T0 + timedelta(hours=hours)}
            row.update({name: values[case] for name, values in attributes.items()})
            rows.append(row)
    return ia.EventLog.from_records(rows, case_attributes=list(attributes))


def ab_log(n: int = 120, seed: int = 7) -> ia.EventLog:
    """An A/B test: arm B replaces a slow manual check by a fast automatic one."""
    rng = random.Random(seed)
    cases, arms = [], []
    for case in range(n):
        arm = "A" if case % 2 == 0 else "B"
        now = rng.uniform(0, 96)
        events = [("Receive order", now)]
        check = "Manual check" if arm == "A" else "Automatic check"
        for step, mean in [(check, 9.0 if arm == "A" else 0.6), ("Approve", 3.0), ("Ship", 6.0)]:
            now += rng.expovariate(1 / mean)
            events.append((step, now))
        cases.append(events)
        arms.append(arm)
    return log_of(cases, arm=arms)


class Dot:
    """One animated dot of the SVG."""

    def __init__(self, circle: ET.Element, fill: str) -> None:
        motion = circle.find(f"{SVG}animateMotion")
        fade = circle.find(f"{SVG}animate")
        assert motion is not None
        assert fade is not None
        self.fill = fill
        self.loop = float(motion.get("dur", "").rstrip("s"))
        self.times = [float(v) * self.loop for v in motion.get("keyTimes", "").split(";")]
        self.points = [float(v) for v in motion.get("keyPoints", "").split(";")]
        self.path = motion.find(f"{SVG}mpath").get("href")  # type: ignore[union-attr]
        self.fade_values = fade.get("values", "").split(";")
        self.fade_times = [float(v) * self.loop for v in fade.get("keyTimes", "").split(";")]

    @property
    def visits(self) -> list[tuple[float, float]]:
        """Arrival and departure (seconds of playback) at each activity."""
        inner = self.times[2:-2]
        return list(zip(inner[0::2], inner[1::2], strict=True))


def dots(movie: Animation) -> list[Dot]:
    root = ET.fromstring(movie.to_svg())
    layer = next(g for g in root.iter(f"{SVG}g") if g.get("class") == "ia-dots")
    return [
        Dot(circle, group.get("fill", ""))
        for group in layer.findall(f"{SVG}g")
        for circle in group.findall(f"{SVG}circle")
    ]


def paths(movie: Animation) -> dict[str, str]:
    root = ET.fromstring(movie.to_svg())
    return {f"#{p.get('id')}": p.get("d", "") for p in root.iter(f"{SVG}path") if p.get("id")}


# ---------------------------------------------------------------------- the result


def test_result_and_formats(tmp_path) -> None:
    log = ia.datasets.request_handling()
    movie = ia.plot.animate(log, duration=12)
    assert isinstance(movie, Animation)
    assert repr(movie) == "Animation(6 of 6 cases, 12 s, absolute)"
    assert (movie.n_cases, movie.n_shown, movie.mode, movie.duration) == (6, 6, "absolute", 12)
    assert movie.loop_duration > 12
    svg, html = movie.to_svg(), movie.to_html()
    assert "<script" not in svg
    assert svg.startswith("<svg")
    assert len(dots(movie)) == 6
    assert html.startswith("<!DOCTYPE html>")
    assert html.count("<script>") == 2
    assert movie._repr_html_() == movie.to_html(full=False)
    movie.save(tmp_path / "m.svg")
    movie.save(tmp_path / "m.html")
    assert (tmp_path / "m.svg").read_text(encoding="utf-8") == svg
    assert (tmp_path / "m.html").read_text(encoding="utf-8") == html
    with pytest.raises(RenderError, match=r"\.svg"):
        movie.save(tmp_path / "m.gif")
    assert type(log | ia.plot.animate(duration=5)).__name__ == "Animation"


def test_the_map_is_the_process_map() -> None:
    log = ia.datasets.request_handling()
    movie = ia.plot.animate(log, metric="mean_duration", direction="LR", title="T")
    plain = ia.plot.process_map(log, metric="mean_duration", direction="LR", title="T")
    assert isinstance(movie.diagram, Diagram)
    assert isinstance(plain, Diagram)

    def boxes(svg: str) -> list[tuple[str | None, ...]]:
        return [
            (r.get("width"), r.get("height"), r.get("fill"), r.get("rx"))
            for r in ET.fromstring(svg).iter(f"{SVG}rect")
            if r.get("rx") == "8"
        ]

    def curves(svg: str) -> list[str | None]:
        return [p.get("d") for p in ET.fromstring(svg).iter(f"{SVG}path") if not p.get("id")]

    assert boxes(movie.diagram.to_svg()) == boxes(plain.to_svg())
    assert curves(movie.diagram.to_svg()) == curves(plain.to_svg())
    assert movie.diagram.width == plain.width
    assert movie.diagram.height > plain.height  # the time line


def test_same_input_same_output_and_sampling() -> None:
    log = ab_log(120)
    first = ia.plot.animate(log, max_cases=30, seed=3)
    again = ia.plot.animate(log, max_cases=30, seed=3)
    other = ia.plot.animate(log, max_cases=30, seed=4)
    assert first.to_svg() == again.to_svg()
    assert first.to_html() == again.to_html()
    assert first.to_svg() != other.to_svg()
    assert (first.n_shown, first.n_cases) == (30, 120)
    assert len(dots(first)) == 30
    assert ">30 of 120 cases<" in first.to_svg()
    everything = ia.plot.animate(log, max_cases=None)
    assert everything.n_shown == 120
    assert ">120 cases<" in everything.to_svg()
    # the map shows the whole log, also when few cases move
    assert ">120<" in first.to_svg()


def test_timing_values_are_valid_for_every_dot() -> None:
    for mode in ("absolute", "aligned"):
        movie = ia.plot.animate(ab_log(80), mode=mode, duration=10)
        known = paths(movie)
        for dot in dots(movie):
            assert len(dot.times) == len(dot.points)
            assert dot.times[0] == 0
            assert dot.times[-1] == pytest.approx(movie.loop_duration, abs=1e-3)
            assert dot.times == sorted(dot.times)
            assert dot.points == sorted(dot.points)
            assert (dot.points[0], dot.points[-1]) == (0.0, 1.0)
            assert dot.path in known
            assert dot.fade_values in (["0", "1", "0"], ["1", "0"])
            assert dot.fade_times == sorted(dot.fade_times)


def test_travel_time_is_the_time_between_events() -> None:
    log = log_of([[("a", 0), ("b", 1), ("c", 4)], [("a", 0), ("b", 3), ("c", 4)]])
    movie = ia.plot.animate(log, mode="aligned", duration=10)
    fast, slow = dots(movie)
    (a1, b1, c1), (a2, b2, c2) = fast.visits, slow.visits
    assert b1[0] - a1[1] == pytest.approx((b2[0] - a2[1]) / 3, rel=1e-3)
    assert c1[0] - b1[1] == pytest.approx(3 * (c2[0] - b2[1]), rel=1e-3)
    # log time is compressed into the duration
    assert c1[1] == pytest.approx(10 - 0.25, abs=1e-3)
    # without start timestamps a dot does not stay in a box
    assert all(arrive == leave for arrive, leave in fast.visits)


def test_modes_differ_in_when_cases_start() -> None:
    log = log_of([[("a", 0), ("b", 2)], [("a", 10), ("b", 12)], [("a", 20), ("b", 30)]])
    absolute = dots(ia.plot.animate(log, mode="absolute", duration=10))
    aligned = dots(ia.plot.animate(log, mode="aligned", duration=10))
    starts = [dot.visits[0][0] for dot in absolute]
    assert starts == sorted(starts)
    assert starts[1] - starts[0] == pytest.approx(starts[2] - starts[1], rel=1e-3)
    assert len({dot.visits[0][0] for dot in aligned}) == 1
    # aligned: the longest case fills the duration, the others finish early
    ends = [dot.visits[-1][1] for dot in aligned]
    assert ends[2] == pytest.approx(9.75, abs=1e-3)
    assert ends[0] == pytest.approx(0.25 + 9.5 * 2 / 10, abs=1e-3)


def test_events_at_the_same_time_are_still_steps() -> None:
    log = log_of([[("a", 0), ("b", 0), ("c", 0), ("d", 5)]])
    (dot,) = dots(ia.plot.animate(log, duration=10))
    arrivals = [arrive for arrive, _ in dot.visits]
    assert arrivals[1] - arrivals[0] == pytest.approx(0.25, abs=1e-3)
    assert arrivals[2] - arrivals[1] == pytest.approx(0.25, abs=1e-3)
    assert arrivals == sorted(arrivals)


def test_start_timestamps_keep_the_dot_in_the_box() -> None:
    rows = []
    for activity, begin, end in [("a", 0, 2), ("b", 3, 7), ("c", 6, 8)]:
        rows.append(
            {
                "case_id": 1,
                "activity": activity,
                "start": T0 + timedelta(hours=begin),
                "timestamp": T0 + timedelta(hours=end),
            }
        )
    log = ia.EventLog.from_records(rows, start_timestamp="start")
    assert log.has_start_timestamps
    (dot,) = dots(ia.plot.animate(log, duration=10))
    a, b, c = dot.visits
    scale = 9.5 / 8
    assert a[1] - a[0] == pytest.approx(2 * scale, abs=1e-3)
    assert b[0] - a[1] == pytest.approx(1 * scale, abs=1e-3)
    assert b[1] - b[0] == pytest.approx(4 * scale, abs=1e-3)
    # c starts before b ends: one dot cannot be in two boxes, so c begins after b
    assert c[0] >= b[1]


def test_color_by_gives_each_value_its_own_dots_and_a_legend() -> None:
    movie = ia.plot.animate(ab_log(60), color_by="arm", mode="aligned")
    by_fill: dict[str, list[Dot]] = {}
    for dot in dots(movie):
        by_fill.setdefault(dot.fill, []).append(dot)
    assert len(by_fill) == 2
    assert sorted(len(group) for group in by_fill.values()) == [30, 30]
    svg = movie.to_svg()
    assert ">arm<" in svg
    for fill in by_fill:
        assert svg.count(f'fill="{fill}"') >= 2  # the dots and the legend entry
    # the two arms take different paths at different speeds
    known = paths(movie)
    routes = [{known[dot.path] for dot in group} for group in by_fill.values()]
    assert not routes[0] & routes[1]
    mean_end = sorted(
        sum(dot.visits[-1][1] for dot in group) / len(group) for group in by_fill.values()
    )
    assert mean_end[1] > 1.5 * mean_end[0]
    assert "arm" not in ia.plot.animate(ab_log(20), color_by="arm", legend=False).to_svg()
    with pytest.raises(RenderError, match="'arm'"):
        ia.plot.animate(ab_log(20), color_by="nothing")


def test_more_values_than_colors_share_the_neutral_color() -> None:
    cases = [[("a", i), ("b", i + 1)] for i in range(14)]
    log = log_of(cases, team=[f"team {i:02d}" for i in range(14)])
    movie = ia.plot.animate(log, color_by="team")
    fills = [dot.fill for dot in dots(movie)]
    assert len(set(fills)) < 14
    assert max(fills.count(fill) for fill in set(fills)) > 1
    assert ">Other<" in movie.to_svg()


def test_steps_the_map_does_not_draw() -> None:
    log = ia.EventLog.from_text("abcd*20, abd*3, axd", start="2024-01-01", step="1h")
    # the simplified map has neither the activity x nor the arrows b -> d and a -> d
    movie = ia.plot.animate(log, activities=0.7, paths=0.4)
    assert ">x<" not in movie.diagram.to_svg()
    assert movie.n_shown == movie.n_cases == 24
    drawn = paths(movie)
    assert len(drawn) == 3  # abcd, abd, and axd without its x
    for d in drawn.values():
        assert re.fullmatch(r"M[-\d. ]+(?:[CLl][-\d. ]+)*", d)
    # a step without an arrow is a straight line: those paths have fewer curves
    curves = sorted(d.count("C") for d in drawn.values())
    assert curves[0] < curves[1] < curves[2]


def test_repetitions_and_single_activities() -> None:
    log = ia.EventLog.from_text("aab*3, a, b", start="2024-01-01", step="1h")
    movie = ia.plot.animate(log, duration=6)
    assert movie.n_shown == 5
    assert len(paths(movie)) == 3
    ET.fromstring(movie.to_svg())


def test_edge_cases_and_errors() -> None:
    empty = ia.EventLog.from_records([], columns=["case_id", "activity", "timestamp"])
    nothing = ia.plot.animate(empty)
    assert (nothing.n_shown, nothing.n_cases) == (0, 0)
    ET.fromstring(nothing.to_svg())
    instant = ia.plot.animate(log_of([[("a", 0)], [("a", 0)]]))
    assert instant.n_shown == 2
    ET.fromstring(instant.to_svg())
    with pytest.raises(MissingRoleError, match="timestamp"):
        ia.plot.animate(ia.EventLog.from_text("abc"))
    log = ia.datasets.request_handling()
    for options in ({"duration": 0.2}, {"max_cases": 0}, {"dot_size": 0}, {"max_nodes": 3}):
        with pytest.raises(RenderError):
            ia.plot.animate(log, **options)
    # a name that is not among the choices is an option error, with a suggestion
    for options in ({"mode": "relative"}, {"direction": "up"}, {"metric": "nothing"}):
        with pytest.raises(ia.OptionError, match="must be one of"):
            ia.plot.animate(log, **options)
    with pytest.raises(ia.OptionError, match="Did you mean 'aligned'"):
        ia.plot.animate(log, mode="align")
    with pytest.raises(ia.IntarsiaError, match="EventLog"):
        ia.plot.animate(ia.models.DFG.from_log(log))


# ---------------------------------------------------------------------- the files


class Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: list[str] = []
        self.attributes: list[tuple[str, str, str | None]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)
        self.attributes += [(tag, name, value) for name, value in attrs]

    def values(self, name: str) -> list[str]:
        return [value or "" for _, attr, value in self.attributes if attr == name]


def parse(html: str) -> Page:
    page = Page()
    page.feed(html)
    page.close()
    return page


def test_svg_plays_without_scripts_and_respects_reduced_motion() -> None:
    svg = ia.plot.animate(ia.datasets.request_handling()).to_svg()
    root = ET.fromstring(svg)
    assert not list(root.iter(f"{SVG}script"))
    motions = list(root.iter(f"{SVG}animateMotion"))
    assert {m.get("repeatCount") for m in motions} == {"indefinite"}
    assert len({m.get("dur") for m in root.iter() if m.get("dur")}) == 1
    assert "prefers-reduced-motion:reduce" in svg
    assert ".ia-dots,.ia-head{display:none}" in svg
    # viewers that do not animate show the plain map: every dot starts invisible
    layer = next(g for g in root.iter(f"{SVG}g") if g.get("class") == "ia-dots")
    assert {c.get("opacity") for c in layer.iter(f"{SVG}circle")} == {"0"}
    assert layer.get("pointer-events") == "none"
    # nothing is fetched and only its own paths are referenced
    assert not re.findall(r"https?://(?!www\.w3\.org/2000/svg)", svg)
    ids = {p.get("id") for p in root.iter(f"{SVG}path") if p.get("id")}
    assert {m.find(f"{SVG}mpath").get("href", "")[1:] for m in motions} <= ids  # type: ignore[union-attr]


def test_html_player() -> None:
    movie = ia.plot.animate(ab_log(40), color_by="arm", mode="aligned", duration=8)
    page = parse(movie.to_html())
    assert page.tags.count("script") == 2
    assert page.tags.count("svg") == 1
    assert {"button", "input", "select", "output"} <= set(page.tags)
    assert page.values("data-intarsia-root") == ["diagram animation"]
    assert page.values("data-ia-mode") == ["aligned"]
    assert float(page.values("data-ia-total")[0]) == pytest.approx(movie.loop_duration, abs=1e-3)
    assert float(page.values("data-ia-rate")[0]) > 0
    assert not page.values("src")
    assert not [name for _, name, _ in page.attributes if name.startswith("on")]
    # two animations on one page do not share ids
    other = ia.plot.animate(ab_log(40, seed=8), duration=8)
    assert not set(page.values("id")) & set(parse(other.to_html()).values("id"))
    for forbidden in ("innerHTML", "document.write", "eval(", "getElementById", "</script"):
        assert forbidden not in SCRIPT
    assert "prefers-reduced-motion" in SCRIPT


def test_hostile_labels_and_attribute_values_stay_text() -> None:
    hostile = [
        "</script><script>window.pwned=1</script>",
        '"><img src=x onerror="window.pwned=2">',
        "a & b ]]> <!-- c -->",
        '</svg><svg onload="window.pwned=4">',
        "\u0645\u0631\u062d\u0628\u0627 \U0001f680",
    ]
    cases = [[(name, i + j) for j, name in enumerate(hostile[: 3 + i % 3])] for i in range(6)]
    log = log_of(cases, arm=[hostile[i % 2] for i in range(6)])
    movie = ia.plot.animate(log, color_by="arm", title=hostile[0])
    ET.fromstring(movie.to_svg())
    assert "<script" not in movie.to_svg()
    assert "<img" not in movie.to_svg()
    page = parse(movie.to_html())
    assert page.tags.count("script") == 2
    assert "img" not in page.tags
    assert page.tags.count("svg") == 1
    assert not [name for _, name, _ in page.attributes if name.startswith("on")]
    assert movie.to_html().lower().count("</script") == 2
    for label in hostile:
        assert label in page.values("data-ia-label")


# ---------------------------------------------------------------------------- labels


def test_edge_labels_are_drawn_above_the_dots() -> None:
    movie = ia.plot.animate(ab_log())
    svg = movie.to_svg()
    ET.fromstring(svg)
    dots_at = svg.index('class="ia-dots"')
    labels = [m.start() for m in re.finditer(r'<g class="edge-label"', svg)]
    nodes = [m.start() for m in re.finditer(r'<g class="node ', svg)]
    assert labels
    assert min(labels) > dots_at  # later in the document is on top
    assert max(nodes) < dots_at  # the dots still pass over the boxes
    # each label is in the document once, and the map without dots is unchanged
    assert len(labels) == movie.diagram.to_svg().count('<g class="edge-label"')
    page = movie.to_html()
    assert page.index('class="ia-dots"') < page.index('<g class="edge-label"')


def test_without_edge_labels_the_dots_are_still_there() -> None:
    svg = ia.plot.animate(ab_log(), edge_labels=False).to_svg()
    ET.fromstring(svg)
    assert 'class="ia-dots"' in svg
    assert "<animateMotion" in svg
