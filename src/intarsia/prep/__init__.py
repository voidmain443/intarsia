"""Preparation specific to process mining: cases, lifecycles, labels, derived columns.

General data cleaning belongs in your dataframe library; these pieces cover the steps that
need to know what a case and an activity are. All of them return a new event log.
"""

from intarsia.prep._cases import recase, sessionize
from intarsia.prep._events import (
    FEATURES,
    add_start_end,
    collapse_repeats,
    enrich,
    merge_lifecycle,
    pseudonymize,
    relabel,
)

__all__ = [
    "FEATURES",
    "add_start_end",
    "collapse_repeats",
    "enrich",
    "merge_lifecycle",
    "pseudonymize",
    "recase",
    "relabel",
    "sessionize",
]
