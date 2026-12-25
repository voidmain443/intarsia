"""Benchmark of the core data model.

Run with::

    uv run python benchmarks/bench_core.py            # 1,000,000 events / 100,000 cases
    uv run python benchmarks/bench_core.py 5000000    # another size

Target: building a 1M-event / 100k-case log with ``EventLog.from_columns`` takes about 2 s
or less on a laptop, with NumPy only.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np

import intarsia as ia


def make_columns(n_events: int, n_cases: int, seed: int = 0) -> dict[str, np.ndarray]:
    """Synthetic event data in random row order, as NumPy arrays."""
    rng = np.random.default_rng(seed)
    case = rng.integers(0, n_cases, size=n_events)
    case[:n_cases] = np.arange(n_cases)  # every case occurs
    activity = rng.integers(0, 25, size=n_events)
    base = np.datetime64("2024-01-01", "ns").astype(np.int64)
    ts = base + rng.integers(0, 90 * 86_400, size=n_events) * 1_000_000_000
    return {
        "case_int": case,
        "case_str": np.char.add("case-", case.astype(str)),
        "activity": np.array([f"activity {i:02d}" for i in range(25)])[activity],
        "timestamp": ts.view("datetime64[ns]"),
        "amount": rng.random(n_events),
        "resource": np.array([f"user{i}" for i in range(40)])[rng.integers(0, 40, n_events)],
    }


def timed(label: str, func: Callable[[], Any], repeat: int = 3) -> Any:
    best = float("inf")
    result = None
    for _ in range(repeat):
        start = time.perf_counter()
        result = func()
        best = min(best, time.perf_counter() - start)
    print(f"  {label:<58s} {best * 1000:9.1f} ms")
    return result


def main() -> None:
    n_events = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    n_cases = max(1, n_events // 10)
    print(f"intarsia {ia.__version__} · numpy {np.__version__} · python {sys.version.split()[0]}")
    print(f"{n_events:,} events / {n_cases:,} cases / 25 activities, rows in random order\n")
    cols = make_columns(n_events, n_cases)
    extra = {k: cols[k] for k in ("activity", "timestamp", "amount", "resource")}

    print("build")
    log = timed(
        "from_columns  str case ids, datetime64 (numpy arrays)",
        lambda: ia.EventLog.from_columns(
            {"case_id": cols["case_str"], **extra}, resource="resource"
        ),
    )
    timed(
        "from_columns  int case ids, datetime64 (numpy arrays)",
        lambda: ia.EventLog.from_columns(
            {"case_id": cols["case_int"], **extra}, resource="resource"
        ),
    )
    as_lists = {
        "case_id": cols["case_str"].tolist(),
        "activity": cols["activity"].tolist(),
        "timestamp": np.datetime_as_string(cols["timestamp"], unit="s").tolist(),
    }
    timed(
        "from_columns  Python lists, ISO-8601 timestamp strings",
        lambda: ia.EventLog.from_columns(as_lists),
    )
    zoned = [t + "+09:00" for t in as_lists["timestamp"]]
    timed(
        "from_columns  ... with UTC offsets (+09:00)",
        lambda: ia.EventLog.from_columns({**as_lists, "timestamp": zoned}),
    )
    canonical = log.to_columns()
    timed(
        "from_columns  already canonical input (fast path)",
        lambda: ia.EventLog.from_columns(canonical, **log.roles.as_dict()),
    )
    order_only = {"case_id": cols["case_int"], "activity": cols["activity"]}
    timed("from_columns  order-only (no timestamps)", lambda: ia.EventLog.from_columns(order_only))
    traces = log.to_traces()
    timed("from_traces   list of tuples", lambda: ia.EventLog.from_traces(traces))

    print("\nuse")
    fresh = lambda: log.take_cases(np.arange(log.n_cases))  # noqa: E731 - no cached state
    timed("variants()", lambda: fresh().variants())
    timed("DFG.from_log (with durations)", lambda: ia.DFG.from_log(log))
    timed(
        "filter_events (drop 3 of 25 activities)", lambda: log.filter_events(log.activity_codes > 2)
    )
    timed("filter_cases (half of the cases)", lambda: log.filter_cases(log.case_lengths > 9))
    timed("sample(frac=0.1)", lambda: log.sample(frac=0.1, seed=1))
    timed(
        "sample(frac=1, replace=True) bootstrap", lambda: log.sample(frac=1.0, seed=1, replace=True)
    )
    timed("case_durations()", lambda: log.case_durations())
    timed("fingerprint()", lambda: fresh().fingerprint())
    timed("to_traces()", lambda: log.to_traces())
    timed(
        "concat of two halves with keys",
        lambda: ia.concat(
            [log.filter_cases(log.case_lengths > 9), log.filter_cases(log.case_lengths <= 9)],
            keys=["A", "B"],
        ),
        repeat=1,
    )
    print(f"\n{log}")


if __name__ == "__main__":
    main()
