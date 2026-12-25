"""Small built-in event logs for examples, tests and teaching. No files, no network.

================================  ====================================================
:func:`simple`                    textbook toy logs with one-letter activities
:func:`request_handling`          a tiny hand-written log with timestamps
:func:`order_to_cash`             generated: concurrency, a choice, office hours
:func:`purchase_to_pay`           generated: a rework loop, attribute-dependent times
:func:`loan_application`          generated: staff of limited capacity, queueing
:func:`support_tickets`           generated: a Markov chain with rework
:func:`web_shop`                  generated: a funnel with drop-offs
:func:`ab_test_example`           generated: an experiment with a known true effect
                                  (:data:`AB_TEST_EFFECTS`)
================================  ====================================================

The generated logs are simulated from invented processes with :mod:`intarsia.simulate`;
:func:`process` returns the process behind each. They take ``n_cases`` and ``seed``.
"""

from __future__ import annotations

from intarsia.core.errors import IntarsiaError
from intarsia.core.log import EventLog
from intarsia.datasets._synthetic import (
    AB_TEST_EFFECTS,
    ab_test_example,
    loan_application,
    order_to_cash,
    purchase_to_pay,
    support_tickets,
    web_shop,
)
from intarsia.datasets._synthetic import process as process

# The datasets, and the documented truth of one of them. ``process`` (the generating
# process of a dataset) and ``SIMPLE_LOGS`` stay importable by name without showing up in
# completion or in ``from intarsia.datasets import *``.
__all__ = [
    "AB_TEST_EFFECTS",
    "ab_test_example",
    "loan_application",
    "order_to_cash",
    "purchase_to_pay",
    "request_handling",
    "simple",
    "support_tickets",
    "web_shop",
]


def __dir__() -> list[str]:
    return list(__all__)


SIMPLE_LOGS: dict[str, str] = {
    "L1": "abcd*3, acbd*2, aed",
    "L2": "abcd*3, acbd*4, abcefbcd*2, abcefcbd, acbefbcd*2, acbefbcefcbd",
    "L3": "abcdefbdceg, abdceg*2, abcdefbcdefbdceg",
    "L4": "acd*45, bcd*42, ace*38, bce*22",
    "L5": "abef*2, abecdbf*3, abcedbf*2, abcdebf*4, aebcdbf*3",
}
"""The toy logs of :func:`simple` in :meth:`EventLog.from_text` notation."""


def simple(name: str = "L1", /) -> EventLog:
    """Return a textbook-style toy log with one-letter activities.

    These tiny order-only logs are the kind used throughout the process mining literature
    to explain discovery algorithms: each exhibits one phenomenon in a handful of variants.

    ====  ==============================================================  ==================
    name  variants                                                        shows
    ====  ==============================================================  ==================
    L1    abcd×3, acbd×2, aed×1                                           concurrency, choice
    L2    abcd×3, acbd×4, abcefbcd×2, abcefcbd×1, acbefbcd×2,             a loop around a
          acbefbcefcbd×1                                                  concurrent block
    L3    abcdefbdceg×1, abdceg×2, abcdefbcdefbdceg×1                     a longer loop
    L4    acd×45, bcd×42, ace×38, bce×22                                  two choices
    L5    abef×2, abecdbf×3, abcedbf×2, abcdebf×4, aebcdbf×3              a short loop inside
                                                                          concurrency
    ====  ==============================================================  ==================

    Parameters
    ----------
    name
        ``"L1"`` to ``"L5"`` (case-insensitive).

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.datasets.simple("L1")
    EventLog(6 cases · 23 events · 5 activities)
    >>> ia.datasets.simple("L4").to_variants()[("a", "c", "d")]
    45
    """
    key = str(name).upper()
    if key not in SIMPLE_LOGS:
        raise IntarsiaError(f"unknown toy log {name!r}; available: {', '.join(SIMPLE_LOGS)}")
    return EventLog.from_text(SIMPLE_LOGS[key])


_REQUESTS: tuple[tuple[int, str, str, tuple[tuple[str, str, str, int], ...]], ...] = (
    (
        1,
        "web",
        "standard",
        (
            ("register request", "2024-03-04 09:02", "Mina", 50),
            ("examine casually", "2024-03-04 10:15", "Jun", 200),
            ("check ticket", "2024-03-04 11:40", "Sora", 100),
            ("decide", "2024-03-05 09:30", "Hana", 200),
            ("pay compensation", "2024-03-05 14:05", "Dami", 150),
        ),
    ),
    (
        2,
        "phone",
        "standard",
        (
            ("register request", "2024-03-04 09:47", "Mina", 50),
            ("check ticket", "2024-03-04 13:20", "Sora", 100),
            ("examine casually", "2024-03-05 10:05", "Jun", 200),
            ("decide", "2024-03-05 15:45", "Hana", 200),
            ("reject request", "2024-03-06 09:10", "Dami", 100),
        ),
    ),
    (
        3,
        "web",
        "gold",
        (
            ("register request", "2024-03-05 08:30", "Mina", 50),
            ("examine thoroughly", "2024-03-05 11:10", "Teo", 400),
            ("check ticket", "2024-03-06 09:25", "Sora", 100),
            ("decide", "2024-03-06 16:00", "Hana", 200),
            ("reinitiate request", "2024-03-07 09:15", "Hana", 100),
            ("check ticket", "2024-03-07 10:40", "Sora", 100),
            ("examine casually", "2024-03-07 13:55", "Jun", 200),
            ("decide", "2024-03-08 09:20", "Hana", 200),
            ("pay compensation", "2024-03-08 11:35", "Dami", 150),
        ),
    ),
    (
        4,
        "web",
        "standard",
        (
            ("register request", "2024-03-06 10:12", "Yuri", 50),
            ("check ticket", "2024-03-06 11:30", "Sora", 100),
            ("examine thoroughly", "2024-03-07 14:20", "Teo", 400),
            ("decide", "2024-03-08 10:05", "Hana", 200),
            ("reject request", "2024-03-08 15:50", "Dami", 100),
        ),
    ),
    (
        5,
        "phone",
        "gold",
        (
            ("register request", "2024-03-07 09:05", "Yuri", 50),
            ("examine casually", "2024-03-07 10:30", "Jun", 200),
            ("check ticket", "2024-03-07 15:10", "Sora", 100),
            ("decide", "2024-03-08 11:00", "Hana", 200),
            ("reinitiate request", "2024-03-08 13:30", "Hana", 100),
            ("examine thoroughly", "2024-03-11 09:45", "Teo", 400),
            ("check ticket", "2024-03-11 11:15", "Sora", 100),
            ("decide", "2024-03-12 09:40", "Hana", 200),
            ("reinitiate request", "2024-03-12 10:55", "Hana", 100),
            ("check ticket", "2024-03-12 14:25", "Sora", 100),
            ("examine casually", "2024-03-13 09:35", "Jun", 200),
            ("decide", "2024-03-13 16:10", "Hana", 200),
            ("reject request", "2024-03-14 09:00", "Dami", 100),
        ),
    ),
    (
        6,
        "email",
        "standard",
        (
            ("register request", "2024-03-08 14:22", "Mina", 50),
            ("examine casually", "2024-03-11 09:10", "Jun", 200),
            ("check ticket", "2024-03-11 10:50", "Sora", 100),
            ("decide", "2024-03-11 15:30", "Hana", 200),
            ("pay compensation", "2024-03-12 10:20", "Dami", 150),
        ),
    ),
)


def request_handling() -> EventLog:
    """Return a small hand-written log of an airline handling compensation requests.

    Six cases, 42 events, eight activities (*register request*, *examine casually*,
    *examine thoroughly*, *check ticket*, *decide*, *reinitiate request*,
    *pay compensation*, *reject request*), with timestamps, resources, a cost per event
    and two case attributes (``channel``, ``tier``).

    The log is written for intarsia in the spirit of the request-handling example commonly
    used to teach process mining. It is illustrative data, not a copy of any published
    file, and its numbers match no other dataset.

    Columns: ``case_id``, ``activity``, ``timestamp``, ``resource``, ``cost``.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.datasets.request_handling()
    >>> log
    EventLog(6 cases · 42 events · 8 activities · 2024-03-04 → 2024-03-14)
    >>> log.roles.resource, log.case_columns, int(log["cost"].sum())
    ('resource', ('channel', 'tier'), 6450)
    """
    records = [
        {
            "case_id": case_id,
            "activity": activity,
            "timestamp": timestamp,
            "resource": resource,
            "cost": cost,
            "channel": channel,
            "tier": tier,
        }
        for case_id, channel, tier, events in _REQUESTS
        for activity, timestamp, resource, cost in events
    ]
    return EventLog.from_records(records, case_attributes=["channel", "tier"])
