"""Generated example logs: invented processes, simulated with :mod:`intarsia.simulate`.

Nothing here comes from real data. Every log is generated on the fly from a process
definition in this file, so the ground truth behind it is known exactly.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from intarsia.core.errors import IntarsiaError
from intarsia.core.log import EventLog
from intarsia.core.rng import Seed
from intarsia.models.dfg import END, START
from intarsia.models.tree import loop, par, seq, tau, xor

if TYPE_CHECKING:
    from intarsia.simulate import Process

__all__ = [
    "AB_TEST_EFFECTS",
    "ab_test_example",
    "loan_application",
    "order_to_cash",
    "process",
    "purchase_to_pay",
    "support_tickets",
    "web_shop",
]

_OFFICE_DAY = [0.1] * 7 + [0.6, 1.6, 2.4, 2.6, 2.4, 1.6, 2.2, 2.4, 2.2, 1.8, 1.0] + [0.4] * 6
_ONLINE_DAY = (
    [0.3] * 6
    + [0.6, 0.9, 1.1, 1.2, 1.2, 1.3, 1.4, 1.2, 1.1, 1.1, 1.2, 1.4]
    + [
        1.7,
        2.0,
        2.1,
        1.7,
        1.0,
        0.5,
    ]
)


def _order_to_cash() -> Process:
    from intarsia import simulate as sim

    office = sim.business_hours("08:00", "18:00")
    return sim.Process(
        seq(
            "create order",
            "check credit",
            xor(
                "reject order",
                seq(
                    par(seq("pick items", "pack items"), "send invoice"),
                    "ship order",
                    xor("send reminder", tau()),
                    "receive payment",
                ),
            ),
        ),
        probabilities={
            "reject order": sim.by("customer", new=0.15, returning=0.03),
            "send reminder": sim.by("customer", new=0.35, returning=0.15),
        },
        durations={
            "check credit": sim.lognormal(mean="10min", sigma=0.5),
            "pick items": sim.gamma(mean="25min", shape=4),
            "pack items": sim.gamma(mean="10min", shape=4),
        },
        waits={
            "check credit": sim.exponential("30min"),
            "reject order": sim.exponential("1h"),
            "pick items": sim.lognormal(mean="4h", sigma=0.8),
            "pack items": sim.exponential("20min"),
            "send invoice": sim.exponential("2h"),
            "ship order": sim.lognormal(mean="6h", sigma=0.6),
            "send reminder": sim.constant("14d"),
            "receive payment": sim.lognormal(mean="6d", sigma=0.7),
        },
        arrivals=sim.poisson("40/day", hourly=_OFFICE_DAY, weekdays=[1.2, 1.1, 1, 1, 1, 0.4, 0.3]),
        attributes={
            "customer": sim.categorical({"returning": 0.7, "new": 0.3}),
            "region": sim.categorical({"north": 0.4, "south": 0.35, "west": 0.25}),
            "order_value": sim.lognormal(mean=180, sigma=0.8),
        },
        performed_by={
            "check credit": "finance",
            "send invoice": "finance",
            "send reminder": "finance",
            "pick items": "warehouse",
            "pack items": "warehouse",
            "ship order": "warehouse",
        },
        calendar={"check credit": office, "pick items": office, "pack items": office},
        name="order to cash",
    )


def _purchase_to_pay() -> Process:
    from intarsia import simulate as sim

    office = sim.business_hours("09:00", "17:00")
    return sim.Process(
        seq(
            "create requisition",
            xor(
                "reject requisition",
                seq(
                    "approve requisition",
                    "create purchase order",
                    par("receive goods", "receive invoice"),
                    loop("match invoice", "resolve mismatch"),
                    "pay invoice",
                ),
            ),
        ),
        probabilities={
            "reject requisition": sim.by("category", services=0.2, default=0.08),
            "resolve mismatch": 0.2,
        },
        durations={
            "approve requisition": sim.lognormal(mean="8min", sigma=0.6),
            "match invoice": sim.gamma(mean="6min", shape=3),
            "resolve mismatch": sim.lognormal(mean="40min", sigma=0.7),
        },
        waits={
            "reject requisition": sim.exponential("5h"),
            "approve requisition": sim.exponential("5h"),
            "create purchase order": sim.exponential("3h"),
            "receive goods": sim.by(
                "category",
                services=sim.lognormal(mean="3d", sigma=0.5),
                default=sim.lognormal(mean="7d", sigma=0.5),
            ),
            "receive invoice": sim.lognormal(mean="9d", sigma=0.4),
            "match invoice": sim.exponential("1d"),
            "resolve mismatch": sim.exponential("2d"),
            "pay invoice": sim.uniform("10d", "30d"),
        },
        arrivals=sim.poisson("25/day", hourly=_OFFICE_DAY, weekdays=[1, 1, 1, 1, 1, 0.05, 0.05]),
        attributes={
            "category": sim.categorical({"materials": 0.5, "services": 0.3, "equipment": 0.2}),
            "amount": sim.by(
                "category",
                equipment=sim.lognormal(mean=12_000, sigma=0.9),
                default=sim.lognormal(mean=1_500, sigma=1.0),
            ),
        },
        performed_by={
            "approve requisition": "manager",
            "reject requisition": "manager",
            "create purchase order": "purchasing",
            "match invoice": "accounts payable",
            "resolve mismatch": "accounts payable",
            "pay invoice": "accounts payable",
        },
        calendar={"approve requisition": office, "match invoice": office},
        name="purchase to pay",
    )


def _loan_application() -> Process:
    from intarsia import simulate as sim

    return sim.Process(
        seq(
            "submit application",
            loop("check completeness", "request documents"),
            par("check credit history", "appraise collateral"),
            "assess risk",
            xor(
                "reject application",
                seq("make offer", xor("accept offer", "decline offer")),
            ),
        ),
        probabilities={
            "request documents": 0.25,
            "reject application": sim.by_bins("amount", [20_000, 60_000], [0.15, 0.3, 0.5]),
            "accept offer": 0.8,
        },
        durations={
            "check completeness": sim.gamma(mean="10min", shape=3),
            "check credit history": sim.lognormal(mean="15min", sigma=0.5),
            "appraise collateral": sim.lognormal(mean="45min", sigma=0.6),
            "assess risk": sim.lognormal(mean="30min", sigma=0.5),
            "make offer": sim.gamma(mean="12min", shape=4),
        },
        waits={
            "check completeness": sim.exponential("2h"),
            "request documents": sim.lognormal(mean="2d", sigma=0.8),
            "appraise collateral": sim.exponential("1d"),
            "reject application": sim.exponential("3h"),
            "accept offer": sim.lognormal(mean="3d", sigma=0.9),
            "decline offer": sim.lognormal(mean="5d", sigma=0.9),
        },
        arrivals=sim.poisson("12/day", hourly=_OFFICE_DAY, weekdays=[1, 1, 1, 1, 1, 0.2, 0.1]),
        attributes={
            "purpose": sim.categorical({"car": 0.4, "home improvement": 0.35, "other": 0.25}),
            "amount": sim.lognormal(mean=30_000, sigma=0.8),
        },
        resources={"clerk": 3, "analyst": 4},
        performed_by={
            "check completeness": "clerk",
            "check credit history": "clerk",
            "appraise collateral": "analyst",
            "assess risk": "analyst",
            "make offer": "analyst",
        },
        calendar=dict.fromkeys(
            (
                "check completeness",
                "check credit history",
                "appraise collateral",
                "assess risk",
                "make offer",
            ),
            sim.business_hours("09:00", "17:00"),
        ),
        name="loan application",
    )


def _support_tickets() -> Process:
    from intarsia import simulate as sim

    chain = sim.Markov(
        {
            (START, "open ticket"): 1.0,
            ("open ticket", "assign agent"): 1.0,
            ("assign agent", "investigate"): 1.0,
            ("investigate", "reply to customer"): 0.65,
            ("investigate", "escalate"): 0.15,
            ("investigate", "resolve ticket"): 0.20,
            ("escalate", "investigate"): 1.0,
            ("reply to customer", "customer responds"): 0.45,
            ("reply to customer", "resolve ticket"): 0.55,
            ("customer responds", "investigate"): 1.0,
            ("resolve ticket", "close ticket"): 0.92,
            ("resolve ticket", "reopen ticket"): 0.08,
            ("reopen ticket", "investigate"): 1.0,
            ("close ticket", END): 1.0,
        }
    )
    return sim.Process(
        chain,
        durations={
            "investigate": sim.lognormal(mean="20min", sigma=0.7),
            "reply to customer": sim.gamma(mean="6min", shape=3),
        },
        waits={
            "assign agent": sim.by(
                "priority", high=sim.exponential("5min"), default=sim.exponential("40min")
            ),
            "investigate": sim.exponential("30min"),
            ("escalate", "investigate"): sim.lognormal(mean="4h", sigma=0.6),
            "customer responds": sim.lognormal(mean="9h", sigma=1.0),
            "close ticket": sim.constant("2d"),
            "reopen ticket": sim.exponential("1d"),
        },
        arrivals=sim.poisson("120/day", hourly=_ONLINE_DAY, weekdays=[1.3, 1.1, 1, 1, 1, 0.6, 0.5]),
        attributes={
            "priority": sim.categorical({"normal": 0.7, "low": 0.2, "high": 0.1}),
            "channel": sim.categorical({"email": 0.5, "chat": 0.35, "phone": 0.15}),
        },
        resources={"agent": 6},
        performed_by={"investigate": "agent", "reply to customer": "agent"},
        name="support tickets",
    )


def _shop(checkout: float, pace: float, name: str) -> Process:
    from intarsia import simulate as sim

    return sim.Process(
        seq(
            "visit",
            loop("view product", tau()),
            xor(
                seq(
                    "add to cart",
                    xor(
                        seq(
                            "start checkout",
                            "enter payment",
                            xor("purchase", "payment failed"),
                        ),
                        tau(),
                    ),
                ),
                tau(),
            ),
        ),
        probabilities={
            sim.repeat("view product"): 0.6,
            "add to cart": sim.by("device", mobile=0.30, desktop=0.40),
            "start checkout": checkout,
            "purchase": 0.8,
        },
        waits={
            "view product": sim.lognormal(mean="45s", sigma=0.8),
            "add to cart": sim.lognormal(mean="30s", sigma=0.6),
            "start checkout": sim.lognormal(mean="50s", sigma=0.9),
            "enter payment": sim.lognormal(mean=90 * pace, sigma=0.5),
            "purchase": sim.lognormal(mean=60 * pace, sigma=0.5),
            "payment failed": sim.lognormal(mean=60 * pace, sigma=0.5),
        },
        arrivals=sim.poisson("800/day", hourly=_ONLINE_DAY),
        attributes={
            "device": sim.categorical({"mobile": 0.6, "desktop": 0.4}),
            "source": sim.categorical({"search": 0.45, "direct": 0.3, "ads": 0.25}),
        },
        name=name,
    )


AB_TEST_EFFECTS: Mapping[str, Mapping[str, float]] = MappingProxyType(
    {
        "conversion": MappingProxyType(
            {"control": 0.136, "treatment": 0.1632, "difference": 0.0272, "relative": 0.2}
        ),
        "checkout_time": MappingProxyType(
            {"control": 150.0, "treatment": 120.0, "difference": -30.0, "relative": -0.2}
        ),
    }
)
"""The true effects built into :func:`ab_test_example`.

``conversion`` is the probability that a case contains ``purchase``;
``checkout_time`` is the mean time in seconds from ``start checkout`` to ``purchase``
among the cases that purchase. For each: the true value in the ``control`` and
``treatment`` arm, their ``difference`` (treatment minus control) and the ``relative``
change. These are properties of the generating processes, not estimates: an analysis of
the log should recover them up to sampling noise.
"""

_PROCESSES: dict[str, Callable[[], Process]] = {
    "order_to_cash": _order_to_cash,
    "purchase_to_pay": _purchase_to_pay,
    "loan_application": _loan_application,
    "support_tickets": _support_tickets,
    "web_shop": lambda: _shop(0.5, 1.0, "web shop"),
    "ab_test_control": lambda: _shop(0.5, 1.0, "control"),
    "ab_test_treatment": lambda: _shop(0.6, 0.8, "treatment"),
}


def process(name: str, /) -> Any:
    """Return the :class:`~intarsia.simulate.Process` behind a generated dataset.

    This is the ground truth of the log: read its probabilities with ``.choices()``,
    modify it for what-if runs, or generate a log of another size or period.

    Parameters
    ----------
    name
        ``"order_to_cash"``, ``"purchase_to_pay"``, ``"loan_application"``,
        ``"support_tickets"``, ``"web_shop"``, ``"ab_test_control"`` or
        ``"ab_test_treatment"``.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.datasets.process("loan_application").resources
    {'clerk': 3, 'analyst': 4}
    """
    try:
        build = _PROCESSES[name]
    except KeyError:
        raise IntarsiaError(
            f"unknown dataset process {name!r}; available: {', '.join(_PROCESSES)}"
        ) from None
    return build()


def _generate(name: str, n_cases: int, seed: Seed, start: str) -> EventLog:
    return process(name).generate(n_cases, start=start, seed=seed)  # type: ignore[no-any-return]


def order_to_cash(*, n_cases: int = 1000, seed: Seed = 0) -> EventLog:
    """Generate an order-to-cash log: from the order to the payment.

    An order is created and credit-checked; some orders are rejected (more often for new
    customers). Otherwise the warehouse picks and packs the items while finance sends the
    invoice (concurrently), the order ships, a payment reminder may be needed, and the
    payment arrives. Staff work in office hours; orders come in mostly on weekdays.

    * Case attributes: ``customer`` (``"returning"``, ``"new"``), ``region``,
      ``order_value``.
    * Start and completion timestamps; resource column with the departments
      (``"finance"``, ``"warehouse"``).

    Parameters
    ----------
    n_cases
        Number of orders.
    seed
        Seed of the generator; the default gives the same log every time.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.datasets.order_to_cash()
    >>> log
    EventLog(1,000 cases · 6,913 events · 9 activities · 2025-01-06 → 2025-03-06)
    >>> log.case_columns, log.roles.start_timestamp, sorted(set(log.resources.tolist()) - {None})
    (('customer', 'region', 'order_value'), 'start_timestamp', ['finance', 'warehouse'])
    """
    return _generate("order_to_cash", n_cases, seed, "2025-01-06")


def purchase_to_pay(*, n_cases: int = 1000, seed: Seed = 0) -> EventLog:
    """Generate a purchase-to-pay log: from the requisition to the paid invoice.

    A requisition is approved or rejected (services are rejected more often). After the
    purchase order, goods and invoice arrive in either order; the invoice is matched,
    and a mismatch is resolved and matched again (a loop) before the invoice is paid.

    * Case attributes: ``category`` (``"materials"``, ``"services"``, ``"equipment"``)
      and ``amount`` (larger for equipment).
    * Start and completion timestamps; resource column with the roles.

    Parameters
    ----------
    n_cases
        Number of requisitions.
    seed
        Seed of the generator; the default gives the same log every time.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.datasets.purchase_to_pay()
    EventLog(1,000 cases · 6,812 events · 9 activities · 2025-01-06 → 2025-04-03)
    """
    return _generate("purchase_to_pay", n_cases, seed, "2025-01-06")


def loan_application(*, n_cases: int = 1000, seed: Seed = 0) -> EventLog:
    """Generate a loan application log, with staff of limited capacity.

    Applications are checked for completeness (documents may be requested, repeatedly),
    then the credit history is checked and the collateral appraised concurrently, the
    risk is assessed, and the application is rejected (more often for large amounts) or
    an offer is made, which the customer accepts or declines.

    Three clerks and four analysts do the work in office hours, so cases queue: the log
    has real waiting times caused by busy resources.

    * Case attributes: ``purpose`` and ``amount``.
    * Start and completion timestamps; resource column with the individual clerks and
      analysts (``"clerk-1"``, ...).

    Parameters
    ----------
    n_cases
        Number of applications.
    seed
        Seed of the generator; the default gives the same log every time.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.datasets.loan_application()
    EventLog(1,000 cases · 7,458 events · 10 activities · 2025-01-06 → 2025-04-20)
    """
    return _generate("loan_application", n_cases, seed, "2025-01-06")


def support_tickets(*, n_cases: int = 1000, seed: Seed = 0) -> EventLog:
    """Generate a customer support log with rework: replies, escalations, reopened tickets.

    The flow is a Markov chain: a ticket is opened, assigned and investigated; the agent
    replies, escalates or resolves; customers respond, which leads to more investigation;
    resolved tickets are closed or, now and then, reopened. Six agents share the work,
    and high-priority tickets are assigned faster.

    * Case attributes: ``priority`` (``"low"``, ``"normal"``, ``"high"``) and ``channel``.
    * Start and completion timestamps; resource column with the agents.

    Parameters
    ----------
    n_cases
        Number of tickets.
    seed
        Seed of the generator; the default gives the same log every time.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.datasets.support_tickets()
    EventLog(1,000 cases · 8,150 events · 9 activities · 2025-01-06 → 2025-01-20)
    """
    return _generate("support_tickets", n_cases, seed, "2025-01-06")


def web_shop(*, n_cases: int = 2000, seed: Seed = 0) -> EventLog:
    """Generate a clickstream of visits to a web shop: a funnel with drop-offs.

    A visitor views one or more products, may add something to the cart (more often on
    desktop), may start the checkout, enters the payment details, and then the purchase
    succeeds or the payment fails. Most visits end early, as in a real funnel.

    * Case attributes: ``device`` (``"mobile"``, ``"desktop"``) and ``source``.
    * One timestamp per event; visits follow a daily pattern with an evening peak.

    Parameters
    ----------
    n_cases
        Number of visits.
    seed
        Seed of the generator; the default gives the same log every time.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.datasets.web_shop()
    EventLog(2,000 cases · 8,657 events · 7 activities · 2025-03-03 → 2025-03-05)
    """
    return _generate("web_shop", n_cases, seed, "2025-03-03")


def ab_test_example(*, n_cases: int = 20_000, seed: Seed = 0) -> EventLog:
    """Generate the log of a randomized experiment with a known true effect.

    The :func:`web_shop` with a redesigned checkout, tested on half of the visitors. Each
    case has the attribute ``arm``: ``"control"`` or ``"treatment"``, assigned at random
    with probability one half. The redesign changes two things:

    * **Conversion** (the case contains ``purchase``): visitors with a cart start the
      checkout with probability 0.6 instead of 0.5. The true conversion is
      ``0.34 x 0.5 x 0.8 = 13.6%`` in the control arm and ``0.34 x 0.6 x 0.8 = 16.32%``
      in the treatment arm: +2.72 percentage points, +20% (0.34 is the share of visits
      with a cart: 30% on mobile, 60% of the visits, and 40% on desktop).
    * **Time to checkout** (from ``start checkout`` to ``purchase``): both steps take
      20% less time. The true mean is 150 s in the control arm and 120 s in the
      treatment arm: -30 s.

    Everything else is identical in both arms, and the relative effects are the same on
    every device. The numbers are in :data:`AB_TEST_EFFECTS`.

    Parameters
    ----------
    n_cases
        Number of visits, both arms together. With the default, the effect on the
        conversion is about 5.5 standard errors.
    seed
        Seed of the generator; the default gives the same log every time.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.datasets.ab_test_example()
    >>> for arm, part in log.split_by("arm").items():
    ...     bought = part.filter_events(part.labels == "purchase").n_cases
    ...     print(arm, part.n_cases, round(bought / part.n_cases, 4))
    control 9950 0.131
    treatment 10050 0.1603
    >>> ia.datasets.AB_TEST_EFFECTS["conversion"]["difference"]
    0.0272
    """
    from intarsia.simulate import ab_test

    return ab_test(
        process("ab_test_control"),
        process("ab_test_treatment"),
        n_cases=n_cases,
        seed=seed,
        start="2025-03-03",
    )
