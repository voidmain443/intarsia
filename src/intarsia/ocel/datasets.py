"""Synthetic object-centric logs. No files, no network, NumPy only."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core import OptionError, Seed, as_rng
from intarsia.ocel._ocel import OCEL

__all__ = ["order_management"]

_HOUR = 3600.0
_DAY = 24 * _HOUR
_START = np.datetime64("2024-03-01T08:00:00", "s")

_PRODUCTS = ("desk lamp", "notebook", "backpack", "headphones", "water bottle", "keyboard")
_PRICES = np.array([39.0, 4.5, 74.0, 129.0, 18.0, 89.0])
_WEIGHTS = np.array([1.4, 0.3, 0.9, 0.4, 0.5, 1.1])


def order_management(*, n_orders: int = 100, seed: Seed = 0) -> OCEL:
    """Orders, their items, and the packages that deliver them.

    An order has one or more items. A warehouse packs items as they become available, so a
    package may carry items of several orders and an order may arrive in several packages. Some
    items are out of stock and must be reordered, some deliveries fail and are repeated, some
    customers pay late or not yet.

    Parameters
    ----------
    n_orders
        Number of orders; there are about 2.5 items and 12 events per order.
    seed
        The same seed gives the same log.

    Returns
    -------
    OCEL
        Object types ``order`` (attributes ``customer``, ``amount`` and a ``status`` that
        changes over time), ``item`` (``product``, ``price``, ``weight``) and ``package``
        (``carrier``, ``weight``). Orders and packages have object-to-object relations with
        their items, qualified ``contains`` and ``carries``. Events have the attributes
        ``resource`` and, for new orders, ``channel``.

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=50)
    >>> ocel.object_types, ocel.n_objects > 100
    (('item', 'order', 'package'), True)
    >>> ia.ocel.datasets.order_management(n_orders=50) == ocel
    True
    """
    if n_orders < 0:
        raise OptionError(f"n_orders must not be negative, got {n_orders!r}")
    rng = as_rng(seed)
    n = n_orders

    # Times are float seconds after the start.
    placed = np.cumsum(rng.exponential(2.0 * _HOUR, n))
    confirmed = placed + rng.uniform(0.2, 6.0, n) * _HOUR
    settled = rng.random(n) < 0.95

    # -- items --------------------------------------------------------------------------
    size = np.minimum(1 + rng.poisson(1.5, n), 6)
    order = np.repeat(np.arange(n), size)
    m = order.shape[0]
    product = rng.choice(len(_PRODUCTS), m, p=[0.2, 0.25, 0.15, 0.1, 0.2, 0.1])
    price = _PRICES[product]
    weight = _WEIGHTS[product]
    absent = rng.random(m) < 0.12
    checked = confirmed[order] + rng.uniform(0.5, 6.0, m) * _HOUR
    reordered = checked + rng.uniform(1.0, 8.0, m) * _HOUR
    picked = np.where(absent, reordered + rng.uniform(1.0, 3.0, m) * _DAY, checked)

    # The invoice goes out once every item of the order is picked.
    complete = np.zeros(n)
    np.maximum.at(complete, order, picked)
    invoiced = complete + rng.uniform(1.0, 20.0, n) * _HOUR
    paid = invoiced + rng.gamma(2.0, 4.0, n) * _DAY
    late = paid > invoiced + 12 * _DAY
    reminded = invoiced + 12 * _DAY + rng.uniform(0.0, 6.0, n) * _HOUR
    paid = np.where(late, np.maximum(paid, reminded + _HOUR), paid)

    # -- packages: neighbors in picking order within one warehouse -------------------------
    warehouse = rng.integers(0, 3, n)[order]
    line = np.lexsort((picked, warehouse))
    split = rng.random(m) < 0.6
    split[1:] |= np.diff(warehouse[line]) != 0
    split[1:] |= np.diff(picked[line]) > 12 * _HOUR
    split[:1] = True
    package = np.empty(m, dtype=np.int64)
    package[line] = np.cumsum(split) - 1
    k = int(split.sum())
    ready = np.zeros(k)
    np.maximum.at(ready, package, picked)
    packed = ready + rng.uniform(0.5, 4.0, k) * _HOUR
    sent = packed + rng.uniform(1.0, 20.0, k) * _HOUR
    failures = np.minimum(rng.geometric(0.85, k) - 1, 3)
    attempt = np.repeat(np.arange(k), failures)
    turn = np.arange(attempt.shape[0]) - np.repeat(np.cumsum(failures) - failures, failures)
    first_try = sent + rng.uniform(8.0, 40.0, k) * _HOUR
    failed = first_try[attempt] + turn * _DAY
    delivered = first_try + failures * _DAY

    # Renumber packages by the time they are packed.
    rank = np.empty(k, dtype=np.int64)
    rank[np.argsort(packed, kind="stable")] = np.arange(k)

    # -- events ---------------------------------------------------------------------------
    orders, items, packages = np.arange(n), np.arange(m), np.arange(k)
    clerks = np.array(["Ana", "Ben", "Chae"])
    pickers = np.array(["Dara", "Eun", "Finn", "Goran"])
    drivers = np.array(["Hana", "Ivo", "Jun"])
    system = np.array(["system"])
    # activity, time, orders, packages, items, resources
    plan: list[tuple[str, NDArray[Any], NDArray[Any] | None, NDArray[Any] | None, str, Any]] = [
        ("place order", placed, orders, None, "order", system),
        ("confirm order", confirmed, orders, None, "", clerks),
        ("item out of stock", checked[absent], None, None, "absent", pickers),
        ("reorder item", reordered[absent], None, None, "absent", clerks),
        ("pick item", picked, None, None, "each", pickers),
        ("send invoice", invoiced, orders, None, "", system),
        ("create package", packed, None, packages, "package", pickers),
        ("send package", sent, None, packages, "package", clerks),
        ("failed delivery", failed, None, attempt, "", drivers),
        ("package delivered", delivered, None, packages, "package", drivers),
        ("payment reminder", reminded[late], orders[late], None, "", system),
        ("pay order", paid[settled], orders[settled], None, "", system),
    ]
    first_package = n + m  # objects are numbered orders, items, packages
    labels, times, staff = [], [], []
    rel_event: list[NDArray[np.int64]] = []
    rel_object: list[NDArray[np.int64]] = []
    qualifier: list[NDArray[np.str_]] = []
    base = 0

    def relate(events: NDArray[Any], objects: NDArray[Any], role: str) -> None:
        rel_event.append((base + events).astype(np.int64))
        rel_object.append(objects.astype(np.int64))
        qualifier.append(np.full(events.shape[0], role))

    for name, when, who, box, which, pool in plan:
        count = when.shape[0]
        every = np.arange(count)
        labels.append(np.full(count, name))
        times.append(when)
        staff.append(pool[rng.integers(0, pool.shape[0], count)])
        if who is not None:
            relate(every, who, "order")
        if box is not None:
            relate(every, first_package + rank[box], "package")
        if which == "order":
            relate(order, n + items, "ordered item")
        elif which == "each":
            relate(every, n + items, "item")
            relate(every, order, "order")
        elif which == "absent":
            relate(every, n + items[absent], "item")
            relate(every, order[absent], "order")
        elif which == "package":
            relate(package, n + items, "content")
        base += count

    at = _START + np.concatenate(times).astype("timedelta64[s]")
    by_time = np.argsort(at, kind="stable")
    number = np.empty(base, dtype=np.int64)
    number[by_time] = np.arange(base)
    channel = np.array(["web", "app", "phone"])[rng.choice(3, n, p=[0.55, 0.35, 0.1])]

    def stamp(seconds: NDArray[np.float64]) -> NDArray[np.int64]:
        moment = _START + seconds.astype("timedelta64[s]")
        out: NDArray[np.int64] = moment.astype("datetime64[ns]").astype(np.int64)
        return out

    amount = np.bincount(order, weights=price, minlength=n)
    box_weight = np.round(np.bincount(package, weights=weight, minlength=k) + 0.2, 1)
    carriers = np.array(["blue parcel", "city bike", "post"])
    boxes = np.empty(k, dtype=np.float64)
    boxes[rank] = box_weight
    boxes_first = np.zeros(k, dtype=np.int64)
    zeros_n, zeros_m = np.zeros(n, dtype=np.int64), np.zeros(m, dtype=np.int64)
    item_rows, box_rows = n + items, first_package + packages
    return OCEL._assemble(
        event_ids=_names("e", base)[number],
        event_labels=np.concatenate(labels),
        timestamps=at.astype("datetime64[ns]"),
        object_ids=np.concatenate([_names("o-", n), _names("i-", m), _names("p-", k)]),
        object_labels=np.concatenate(
            [np.full(n, "order"), np.full(m, "item"), np.full(k, "package")]
        ),
        relations=(
            np.concatenate(rel_event),
            np.concatenate(rel_object),
            np.concatenate(qualifier),
        ),
        object_relations=(
            np.concatenate([order, first_package + rank[package]]).astype(np.int64),
            np.concatenate([item_rows, item_rows]).astype(np.int64),
            np.concatenate([np.full(m, "contains"), np.full(m, "carries")]),
        ),
        event_attrs={
            "resource": (np.arange(base, dtype=np.int64), np.concatenate(staff)),
            "channel": (np.arange(n, dtype=np.int64), channel),
        },
        object_attrs={
            "customer": (
                orders,
                np.char.add("c-", (1 + rng.integers(0, max(n // 4, 1), n)).astype(str)),
                zeros_n,
            ),
            "amount": (orders, amount, zeros_n),
            "status": (
                np.concatenate([orders, orders, orders[settled]]),
                np.concatenate(
                    [
                        np.full(n, "open"),
                        np.full(n, "confirmed"),
                        np.full(int(settled.sum()), "paid"),
                    ]
                ),
                np.concatenate([zeros_n, stamp(confirmed), stamp(paid[settled])]),
            ),
            "product": (item_rows, np.array(_PRODUCTS)[product], zeros_m),
            "price": (item_rows, price, zeros_m),
            "weight": (
                np.concatenate([item_rows, box_rows]),
                np.concatenate([weight, boxes]),
                np.concatenate([zeros_m, boxes_first]),
            ),
            "carrier": (box_rows, carriers[rng.integers(0, 3, k)], boxes_first),
        },
    )


def _names(prefix: str, count: int) -> NDArray[np.str_]:
    if not count:
        return np.empty(0, dtype=str)
    out: NDArray[np.str_] = np.char.add(prefix, np.arange(1, count + 1).astype(str))
    return out
