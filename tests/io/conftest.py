"""Hypothesis strategies for logs and nets with awkward content."""

from __future__ import annotations

import string
from typing import Any

import numpy as np
from hypothesis import strategies as st

import intarsia as ia
from intarsia.interop._columns import NULL_TOKENS

ALPHABET = string.ascii_letters + "가나다한글漢字éß💳🚚 ,;\"'\n\r\t<>&|\\/=()[]{}#%"


def texts(alphabet: str = ALPHABET, *, blank: bool = True) -> Any:
    """Labels no text format would mistake for a number, a timestamp or a missing value."""
    return st.text(alphabet, min_size=1, max_size=8).filter(
        lambda t: (
            t not in NULL_TOKENS
            and t.lower() not in ("true", "false", "inf", "-inf")
            and (blank or t.strip() == t)
        )
    )


@st.composite
def rich_logs(draw: Any, *, gaps: bool = True) -> ia.EventLog:
    """Logs with columns of every type, with and without missing values."""
    n = draw(st.integers(1, 12))

    def column(values: Any) -> list[Any]:
        return draw(st.lists(values, min_size=n, max_size=n))

    def maybe(values: Any) -> Any:
        return st.one_of(st.none(), values) if gaps else values

    micros = st.integers(-(10**15), 4 * 10**15)
    cases = column(st.integers(0, 4))
    named = draw(st.booleans())
    names = draw(st.lists(texts(), min_size=5, max_size=5, unique=True))
    tiers = draw(st.lists(maybe(texts()), min_size=5, max_size=5))
    data = {
        "case": [names[c] if named else c for c in cases],
        "what, exactly?": column(texts()),
        "when": np.array(column(micros), dtype="datetime64[us]"),
        "who": column(maybe(texts())),
        "count": column(st.integers(-(2**63), 2**63 - 1)),
        "ratio": np.array(column(st.floats(allow_nan=gaps, allow_infinity=gaps))),
        "ok": column(st.booleans()),
        "seen": np.array(column(maybe(micros)), dtype="datetime64[us]"),
        "티어": [tiers[c] for c in cases],
    }
    return ia.as_log(
        data,
        case="case",
        activity="what, exactly?",
        timestamp="when",
        resource="who",
        case_attributes=["티어"],
    )


@st.composite
def petri_nets(draw: Any) -> ia.PetriNet:
    names = draw(st.lists(texts(), min_size=2, max_size=8, unique=True))
    cut = draw(st.integers(1, len(names) - 1))
    places, transitions = names[:cut], names[cut:]
    net = ia.PetriNet(name=draw(st.sampled_from(["", "net", "망"])))
    for p in places:
        net.add_place(p)
    for t in transitions:
        net.add_transition(t, label=draw(st.one_of(st.none(), st.just(""), texts())))
    for p in places:
        for t in transitions:
            for pair in ((p, t), (t, p)):
                weight = draw(st.sampled_from([0, 0, 1, 1, 3]))
                if weight:
                    net.add_arc(*pair, weight)
    net.initial_marking = {p: draw(st.integers(0, 2)) for p in places}
    net.final_marking = {p: draw(st.integers(0, 2)) for p in places}
    return net
