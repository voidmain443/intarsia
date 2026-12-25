"""Object-centric process mining: logs in which an event may concern many objects.

Real event data rarely has *one* case id. An order has items, a package carries items of
several orders, a user has sessions. `OCEL` keeps all of these relations; `flatten` derives an
ordinary `EventLog` for the object type you want to look at, when you want it::

    import intarsia as ia

    ocel = ia.ocel.OCEL.from_event_table(
        table, objects={"order": "order_id", "item": "item_ids", "user": "user_id"}
    )
    ocel.summary()
    ocel | ia.ocel.plot_ocdfg()
    log = ocel | ia.ocel.flatten(object_type="order")

Files follow the OCEL 2.0 standard (https://www.ocel-standard.org): see `read` and `write`.
"""

from intarsia.ocel import datasets
from intarsia.ocel._dispatch import read, write
from intarsia.ocel._executions import executions, sample_executions, select_executions
from intarsia.ocel._filters import (
    filter_event_attribute,
    filter_event_types,
    filter_object_attribute,
    filter_object_types,
    filter_time,
    select_objects,
)
from intarsia.ocel._flatten import flatten, flatten_all, flattening_effects
from intarsia.ocel._json import read_json, write_json
from intarsia.ocel._ocdfg import OCDFG, discover_ocdfg
from intarsia.ocel._ocel import OCEL
from intarsia.ocel._plot import plot_ocdfg
from intarsia.ocel._sqlite import read_sqlite, write_sqlite
from intarsia.ocel._stats import (
    event_type_stats,
    interaction_matrix,
    lifecycle_durations,
    object_graph,
    object_lifecycles,
    object_type_stats,
    objects_per_event,
)
from intarsia.ocel._xml import read_xml, write_xml

__all__ = [
    "OCDFG",
    "OCEL",
    "datasets",
    "discover_ocdfg",
    "event_type_stats",
    "executions",
    "filter_event_attribute",
    "filter_event_types",
    "filter_object_attribute",
    "filter_object_types",
    "filter_time",
    "flatten",
    "flatten_all",
    "flattening_effects",
    "interaction_matrix",
    "lifecycle_durations",
    "object_graph",
    "object_lifecycles",
    "object_type_stats",
    "objects_per_event",
    "plot_ocdfg",
    "read",
    "read_json",
    "read_sqlite",
    "read_xml",
    "sample_executions",
    "select_executions",
    "select_objects",
    "write",
    "write_json",
    "write_sqlite",
    "write_xml",
]
