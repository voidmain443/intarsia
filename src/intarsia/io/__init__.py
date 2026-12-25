"""Event logs and process models in files.

Event logs: XES, CSV / TSV, JSON Lines, Parquet and Arrow IPC. Models: PNML for Petri
nets, PTML for process trees, BPMN 2.0 XML for BPMN diagrams, JSON for everything
(:func:`save`, :func:`load`).
:func:`read` and :func:`write` choose the format by the file extension, and also know the
object-centric formats of :mod:`intarsia.ocel`.

Writers work at once, ``write_csv(log, "out.csv")``, and as steps that pass their subject on:
``log | ia.filters.top_variants(k=5) | write_csv("out.csv")``.

XES, CSV, JSON Lines, PNML, PTML and JSON need nothing but the standard library and NumPy.
"""

from intarsia.io import _bpmn
from intarsia.io._bpmn import read_bpmn
from intarsia.io._csv import read_csv, write_csv
from intarsia.io._dispatch import read, read_columns, read_log, write
from intarsia.io._json import load, save
from intarsia.io._jsonl import read_jsonl, write_jsonl
from intarsia.io._models import read_pnml, read_ptml, write_pnml, write_ptml
from intarsia.io._parquet import read_arrow, read_parquet, write_arrow, write_parquet
from intarsia.io._writer import writer
from intarsia.io._xes import read_xes, write_xes, xes_header

write_bpmn = writer(_bpmn.write_bpmn, module=__name__)

__all__ = [
    "load",
    "read",
    "read_arrow",
    "read_bpmn",
    "read_columns",
    "read_csv",
    "read_jsonl",
    "read_log",
    "read_parquet",
    "read_pnml",
    "read_ptml",
    "read_xes",
    "save",
    "write",
    "write_arrow",
    "write_bpmn",
    "write_csv",
    "write_jsonl",
    "write_parquet",
    "write_pnml",
    "write_ptml",
    "write_xes",
    "xes_header",
]


def __dir__() -> list[str]:
    return list(__all__)
