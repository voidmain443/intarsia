"""Numbering what happened recently: activity windows as integer states (internal)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from intarsia.core import EventLog
from intarsia.predict._prefixes import View
from intarsia.stats.toolkit import compact

__all__ = [
    "Abstraction",
    "activity_codes_in",
    "find_contexts",
    "learn_contexts",
    "learn_keys",
    "look_up",
]

Ints: TypeAlias = NDArray[np.int64]
Abstraction: TypeAlias = Literal["sequence", "multiset", "set"]


def activity_codes_in(log: EventLog, vocabulary: Sequence[str]) -> Ints:
    """Code of every event in a given vocabulary; ``len(vocabulary)`` for unknown labels."""
    index = {label: i for i, label in enumerate(vocabulary)}
    unknown = len(vocabulary)
    remap = np.fromiter(
        (index.get(a, unknown) for a in log.activities), dtype=np.int64, count=log.n_activities
    )
    return remap[log.activity_codes]


# ---------------------------------------------------------------------- rows -> integers


def _chunks(columns: Sequence[Ints], base: int) -> list[tuple[Ints, int]]:
    """Merge digit columns into numbers below 2**31, so that the next step cannot overflow."""
    per_chunk = max(1, int(31 / math.log2(max(base, 2))))
    out = []
    for lo in range(0, len(columns), per_chunk):
        part = columns[lo : lo + per_chunk]
        number = np.zeros(part[0].shape[0], dtype=np.int64)
        for column in part:
            number = number * base + column
        out.append((number, base ** len(part)))
    return out


def learn_keys(columns: Sequence[Ints], base: int) -> tuple[list[Ints], Ints]:
    """Number the distinct rows of a table of digits ``0 .. base - 1``.

    Returns lookup tables for :func:`look_up` and the number of each row.
    """
    tables: list[Ints] = []
    ids = np.zeros(columns[0].shape[0], dtype=np.int64)
    for number, size in _chunks(columns, base):
        found = tables[-1].shape[0] if tables else 1
        table, ids = compact(ids * size + number, found * size)
        tables.append(table)
    return tables, ids


def look_up(columns: Sequence[Ints], base: int, tables: Sequence[Ints]) -> Ints:
    """Numbers of rows under the tables of :func:`learn_keys`; ``-1`` for unseen rows."""
    ids = np.zeros(columns[0].shape[0], dtype=np.int64)
    for (number, size), table in zip(_chunks(columns, base), tables, strict=True):
        if table.shape[0] == 0:
            return np.full(ids.shape[0], -1, dtype=np.int64)
        key = np.where(ids >= 0, ids * size + number, -1)
        place = np.minimum(np.searchsorted(table, key), table.shape[0] - 1)
        ids = np.where(table[place] == key, place, -1)
    return ids


# ---------------------------------------------------------------------- contexts


def _windows(view: View, vocabulary: Sequence[str], k: int) -> Ints:
    """Codes of the last ``k`` activities, latest first; padded where the case is shorter."""
    codes = activity_codes_in(view.log, vocabulary)
    index = view.last(k)
    pad = len(vocabulary) + 1
    out: Ints = np.where(index >= 0, codes[index], pad) if codes.shape[0] else index
    return out


def _digits(window: Ints, j: int, kind: Abstraction, pad: int) -> list[Ints]:
    """The state made of the last ``j`` activities, as digit columns."""
    if kind == "sequence":
        return [window[:, i] for i in range(j)]
    part = np.sort(window[:, :j], axis=1)
    if kind == "set":
        repeated = part[:, 1:] == part[:, :-1]
        part[:, 1:][repeated] = pad
        part.sort(axis=1)
    return [part[:, i] for i in range(j)]


def learn_contexts(
    view: View, vocabulary: Sequence[str], k: int, kind: Abstraction
) -> tuple[list[Any], list[Ints]]:
    """Number the states made of the last 1, 2, ... ``k`` activities.

    Returns, per horizon, the lookup tables and the state of every prefix.
    """
    window, base = _windows(view, vocabulary, k), len(vocabulary) + 2
    tables: list[Any] = []
    states: list[Ints] = []
    ids = np.zeros(view.n, dtype=np.int64)
    for j in range(1, k + 1):
        if kind == "sequence":  # extend the shorter context by one activity
            found = tables[-1][0].shape[0] if tables else 1
            table, ids = compact(ids * base + window[:, j - 1], found * base)
            tables.append([table])
        else:
            table_list, ids = learn_keys(_digits(window, j, kind, base - 1), base)
            tables.append(table_list)
        states.append(ids)
    return tables, states


def find_contexts(
    view: View, vocabulary: Sequence[str], kind: Abstraction, tables: Sequence[Any]
) -> list[Ints]:
    """States of new prefixes per horizon; ``-1`` for states not seen in training."""
    k = len(tables)
    window, base = _windows(view, vocabulary, k), len(vocabulary) + 2
    states = []
    ids = np.zeros(view.n, dtype=np.int64)
    for j, table in enumerate(tables, start=1):
        if kind == "sequence":
            key = np.where(ids >= 0, ids * base + window[:, j - 1], -1)
            place = np.minimum(np.searchsorted(table[0], key), max(table[0].shape[0] - 1, 0))
            ids = np.where(table[0][place] == key, place, -1) if table[0].shape[0] else key * 0 - 1
        else:
            ids = look_up(_digits(window, j, kind, base - 1), base, table)
        states.append(ids)
    return states
