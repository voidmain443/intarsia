"""Synthetic logs and simulation: invent a process, generate a log, change one thing, compare.

::

    import intarsia as ia
    from intarsia import simulate as sim

    shop = sim.Process(
        ia.seq("visit", ia.loop("browse", "add to cart"), ia.xor("checkout", ia.tau())),
        probabilities={"add to cart": 0.4, "checkout": 0.3},
        durations={"checkout": sim.lognormal("2min", 0.6)},
        waits={"*": sim.exponential("40s")},
        arrivals="200/day",
        attributes={"device": sim.categorical({"mobile": 0.7, "desktop": 0.3})},
    )
    log = shop.generate(5000, start="2026-01-01", seed=1)
    ab = sim.ab_test(shop, effects={"probabilities": {"checkout": 0.35}}, n_cases=5000, seed=1)

=========================  ==========================================================
Describe a process         :class:`Process`, :class:`Markov`, :func:`by`,
                           :func:`by_bins`, :func:`repeat`
Distributions              :func:`constant`, :func:`uniform`, :func:`exponential`,
                           :func:`normal`, :func:`lognormal`, :func:`gamma`,
                           :func:`empirical`, :func:`mixture`, :func:`categorical`,
                           :func:`bernoulli`
Time                       :func:`poisson`, :func:`every`, :func:`interarrival`,
                           :func:`business_hours`, :func:`calendar`
Scenarios                  ``Process.with_...``, :func:`scenarios`, :func:`ab_test`,
                           :func:`drift`
From a model or a log      :func:`play_out`, :func:`fit`, :func:`evaluate`
For algorithm experiments  :func:`random_tree`, :func:`add_noise`, :func:`swap_events`,
                           :func:`drop_events`, :func:`insert_events`,
                           :func:`duplicate_events`, :func:`relabel_events`,
                           :func:`jitter_timestamps`
=========================  ==========================================================

Everything random takes ``seed``. A simulation draws each random number as a function of
the seed, the case and what the number is for, so two variants of a process generated
with the same seed differ only where the variant matters (common random numbers); see
``docs/guide/simulation.md``.
"""

from __future__ import annotations

from intarsia.models.dfg import END, START
from intarsia.simulate._arrivals import (
    Arrivals,
    Interarrival,
    Poisson,
    every,
    interarrival,
    poisson,
)
from intarsia.simulate._calendar import Calendar, business_hours, calendar
from intarsia.simulate._dist import (
    Categorical,
    Constant,
    Distribution,
    Empirical,
    Exponential,
    Gamma,
    LogNormal,
    Mixture,
    Normal,
    Shifted,
    Uniform,
    bernoulli,
    categorical,
    constant,
    empirical,
    exponential,
    gamma,
    lognormal,
    mixture,
    normal,
    parse_rate,
    uniform,
)
from intarsia.simulate._evaluate import evaluate
from intarsia.simulate._fit import fit
from intarsia.simulate._flow import Repeat, repeat
from intarsia.simulate._markov import Markov
from intarsia.simulate._noise import (
    add_noise,
    drop_events,
    duplicate_events,
    insert_events,
    jitter_timestamps,
    relabel_events,
    swap_events,
)
from intarsia.simulate._playout import play_out
from intarsia.simulate._process import ANY, Process
from intarsia.simulate._random import random_tree
from intarsia.simulate._scenario import ab_test, drift, scenarios
from intarsia.simulate._spec import By, by, by_bins

__all__ = [
    "ANY",
    "END",
    "START",
    "Arrivals",
    "By",
    "Calendar",
    "Categorical",
    "Constant",
    "Distribution",
    "Empirical",
    "Exponential",
    "Gamma",
    "Interarrival",
    "LogNormal",
    "Markov",
    "Mixture",
    "Normal",
    "Poisson",
    "Process",
    "Repeat",
    "Shifted",
    "Uniform",
    "ab_test",
    "add_noise",
    "bernoulli",
    "business_hours",
    "by",
    "by_bins",
    "calendar",
    "categorical",
    "constant",
    "drift",
    "drop_events",
    "duplicate_events",
    "empirical",
    "evaluate",
    "every",
    "exponential",
    "fit",
    "gamma",
    "insert_events",
    "interarrival",
    "jitter_timestamps",
    "lognormal",
    "mixture",
    "normal",
    "parse_rate",
    "play_out",
    "poisson",
    "random_tree",
    "relabel_events",
    "repeat",
    "scenarios",
    "swap_events",
    "uniform",
]


def __dir__() -> list[str]:
    return list(__all__)
