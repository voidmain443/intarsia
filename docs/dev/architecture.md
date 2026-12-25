# intarsia architecture

The contract for everyone building on the foundation. If this file and the code disagree,
the code wins and this file has a bug: fix it.

## 1. Vision

1. **Any event data in.** A log keeps the user's column names; roles say which column is
   what. The core needs NumPy and nothing else. No dataframe library is ever required.
2. **Experiments are first-class.** A log is one line away from a list of traces, so
   synthetic data, simulation and A/B comparisons are as natural as replaying real data.
3. **Small composable pieces.** Every operation is a small pure function that also works
   as a deferred step: `log | step | step`.
4. **Modern and clean-room.** Typed Python >= 3.11, MIT, own visuals. Implemented from the
   literature; never from pm4py or any other GPL/AGPL source.
5. **Results convert instantly.** Every tabular result is a `Table`: tiny, immutable, and
   one call away from pandas, polars or Arrow.

## 2. Package map

`import intarsia as ia`. The root loads everything lazily (PEP 562).

| Subpackage | Purpose | Status |
|---|---|---|
| `intarsia.core` | `EventLog`, `Trace`, `Roles`, `Table` (units, meta), `Piece`, `Result`, errors, the missing-activity warning, time, RNG, factorization, text helpers, optional imports | **built** |
| `intarsia.models` | `DFG`, `PetriNet`, `ProcessTree`, `HeuristicsNet`, `BPMN`: data structures with semantics | **built** |
| `intarsia.datasets` | Built-in toy logs (`simple("L1")`, `request_handling()`) | **built** |
| `intarsia.testing` | `assert_log_equal`, `assert_table_equal`, Hypothesis strategies | **built** |
| `intarsia.interop` | pandas / polars / Arrow / DuckDB <-> `EventLog` (`as_log`, `to_pandas`, ...) | **built** |
| `intarsia.io` | Files: `read`, `write`, `read_xes`, `read_csv`, `read_parquet`, `write_xes`, `write_csv`, `write_parquet`, `read_jsonl`, `write_jsonl` | **built** |
| `intarsia.stats` | Descriptive statistics of logs (throughput, activity and variant statistics) | **built** |
| `intarsia.filters` | Filtering pieces (variants, time ranges, activities, attributes) | **built** |
| `intarsia.prep` | Preparation pieces (sessionizing, abstraction, lifecycle merging, cleaning) | **built** |
| `intarsia.org` | Organizational mining (resources, handovers, roles) | **built** |
| `intarsia.discover` | Discovery algorithms producing `intarsia.models` objects | **built** |
| `intarsia.convert` | Conversions between model types | **built** |
| `intarsia.conform` | Conformance checking (replay, alignments, fitness, precision) | **built** |
| `intarsia.simulate` | Synthetic logs and simulation from models | **built** |
| `intarsia.experiment` | Experiment grids, A/B comparison, caching, bootstrap | **built** |
| `intarsia.layout` | Graph layout algorithms (no drawing) | **built** |
| `intarsia.viz` | Native rendering of layouts (SVG / HTML), themes (`set_theme`, `theme`) | **built** |
| `intarsia.plot` | User-facing plot functions: `process_map`, `petri_net`, `process_tree`, charts | **built** |
| `intarsia.ocel` | Object-centric event logs | **built** |
| `intarsia.predict` | Predictive monitoring features and helpers | **built** |

Every name resolves lazily in `intarsia/__init__.py` whatever its status. A name can be declared
before its module exists; until then, touching it raises `FeatureNotAvailableError` with a clear message.

Dependency direction: `core` <- `models` <- everything else. `core` never imports from
other subpackages; it reaches them late through `intarsia.core.resolve_feature` (that is how
`EventLog.to_pandas()` finds `intarsia.interop.to_pandas` and `DFG.plot()` finds
`intarsia.plot.process_map`).

## 3. Shared files: do not edit

These files belong to the foundation. Module workers **never edit them**; if one needs a
change, report it to the coordinator.

- `pyproject.toml`, `uv.lock` (all extras and dev dependencies are already declared)
- `src/intarsia/__init__.py` (one exception, below)
- `src/intarsia/core/**`
- `src/intarsia/models/**`
- `conftest.py` (root), `tests/conftest.py`

**The one exception.** In `src/intarsia/__init__.py`, inside `if TYPE_CHECKING:`, the block
between `# ---- MODULE AUTHORS: add your static imports below this line` and
`# ---- end of the module authors' block` is where you add one `from intarsia import x as x`
/ `from intarsia.x import name as name` line per name that `_SUBMODULES` / `_NAMES` already
declares for your module. Append your lines in any order: the block sits between
`# isort: off` and `# isort: on`, so `ruff` does not ask for a sorted block (keep your
lines above `# isort: on`). Nothing else in that file changes. New top-level names beyond
the declared ones are requested from the coordinator; inside your subpackage you are free.

## 4. `EventLog`

Immutable, columnar, value semantics. Built only through constructors; `EventLog(...)`
raises.

### Roles

`log.roles` is a frozen `Roles(case, activity, timestamp=None, start_timestamp=None,
resource=None)` mapping roles to the **user's column names**. `case` and `activity` are
required. Role arguments of constructors default to `ia.AUTO` (infer from well-known
names such as `case_id`, `case:concept:name`, `session_id`, `activity`, `concept:name`,
`event_name`, `timestamp`, `time:timestamp`, `ts`, `org:resource`); pass a name to be
explicit, or `None` for "this log has none". Ambiguous or failed inference raises
`SchemaError` showing the columns and the call to make.

An order-only log (no `timestamp` role) is fully valid. Code that needs a role calls
`log.roles.require("timestamp", needed_for="my_function()")`, or simply reads
`log.timestamps`; both raise `MissingRoleError` with a fix-it message.

`Roles` has one more field that is not a role: `case_attributes: tuple[str, ...] | None`
(keyword-only; `None` means "not known"). The roles of a log always carry the names of
its case attributes, in order, whatever transformation made the log, so
`ia.as_log(frame, roles=log.roles)` turns those columns back into case attributes instead
of event columns. The field takes no part in `==`, `hash`, `repr`, `as_dict()`,
`items()` or `columns()`, and the fingerprint of a log does not depend on it.

### Canonical layout

Whatever the input row order:

- events are **grouped by case**; cases are **sorted by case id**;
- inside a case, events are **stably sorted by timestamp**; ties, and all events of an
  order-only log, keep their **input order**;
- **every case has at least one event** (so `offsets[:-1]` and `offsets[1:] - 1` are
  always valid first/last event indices);
- case ids are `int64`, `uint64` or `str`, and **no id ever changes its value or merges
  with another**: all-integer ids (whole floats included) are `int64` when they all fit;
  `uint64` when none is negative and at least one is in `[2**63, 2**64)`, which is what
  unsigned 64-bit hashes are; their exact decimal strings when no 64-bit integer type
  holds them all (a negative id together with one of `2**63` or more, or an id outside
  `[-2**63, 2**64)`); anything else is converted with `str`. A float that is not a whole
  number is never made an integer. Activities are always `str`;
- the vocabulary `log.activities` is the sorted tuple of labels **that occur**; filtering
  re-compacts it, so `activity_codes` always uses `0..n_activities-1` densely and code
  order equals label order;
- timestamps are naive UTC `datetime64[ns]` (aware input is converted); the `timestamp`
  column never holds `NaT`; `start_timestamp` may;
- event columns and case attributes share one namespace (a name is one or the other).

All event-level arrays are aligned with this order. All exposed arrays are **read-only**.

### Accessors

| Accessor | Shape / type | Meaning |
|---|---|---|
| `n_cases`, `n_events`, `n_activities` | `int` | sizes; `len(log) == n_cases` |
| `case_ids` | `(n_cases,)` int64, uint64 or str | sorted unique ids |
| `offsets` | `(n_cases + 1,)` int64 | case `i` owns events `offsets[i]:offsets[i+1]` |
| `case_lengths` | `(n_cases,)` int64 | events per case, always >= 1 |
| `case_index` | `(n_events,)` int64 | case ordinal of each event (non-decreasing) |
| `positions` | `(n_events,)` int64 | index of each event inside its case |
| `activities` | `tuple[str, ...]` | sorted vocabulary |
| `activity_codes` | `(n_events,)` int32 | index into `activities` |
| `labels` | `(n_events,)` str | `activities[activity_codes]` |
| `code_of(label)` | `int` | code of a label |
| `timestamps`, `start_timestamps` | `(n_events,)` datetime64[ns] | raise `MissingRoleError` if absent |
| `resources` | `(n_events,)` | column of the resource role |
| `has_timestamps`, `has_start_timestamps`, `has_resources` | `bool` | role present? |
| `time_range` | `(first, last)` or `None` | |
| `case_durations()` | `(n_cases,)` float64 | **seconds**, first to last timestamp |
| `columns` | `tuple[str, ...]` | event-level column names (original order) |
| `log["col"]`, `"col" in log` | `(n_events,)` | event-level column |
| `case_columns` | `tuple[str, ...]` | case attribute names |
| `case_attr("col")` | `(n_cases,)` | case-level attribute |
| `roles` | `Roles` | |
| `iter(log)`, `log.trace(i)`, `log.trace(case_id=...)` | `Trace` | per-case view |
| `variants()` | `Table(variant, cases, share)` | cases desc, then lexicographic |
| `variant_index` | `(n_cases,)` int64 | row of `variants()` each case follows |
| `variant_codes` | `tuple` of `(length,)` int32 | variant `k` as activity codes, in the order of `variants()`; no labels involved |

The idiom for vectorized algorithms (never loop over events in Python):

```python
import numpy as np

import intarsia as ia

log = ia.datasets.request_handling()
codes, idx = log.activity_codes.astype(np.int64), log.case_index
inside = idx[1:] == idx[:-1]  # consecutive events of the same case
pairs = (codes[:-1] * log.n_activities + codes[1:])[inside]
first, last = codes[log.offsets[:-1]], codes[log.offsets[1:] - 1]
per_case_sum = np.add.reduceat(log["cost"], log.offsets[:-1])  # needs n_cases > 0
```

Always handle the empty log (`n_cases == 0`): return an empty result or raise
`EmptyLogError`, never crash on `reduceat` or `max` of an empty array.

### Constructors

| Constructor | Use |
|---|---|
| `EventLog.from_traces(traces, case_ids=, start=, step=, case_step=, case_attributes=)` | list of label sequences; `start=` adds synthetic timestamps |
| `EventLog.from_variants({variant: count})` | variants with frequencies |
| `EventLog.from_text("abcd*3, acbd*2, aed")` | toy logs; word form `"reg check pay*2, reg reject"` |
| `EventLog.from_records(rows, columns=, case=, activity=, timestamp=, ...)` | list of dicts or tuples |
| `EventLog.from_columns(mapping, case=, activity=, timestamp=, start_timestamp=, resource=, case_attributes=, unit=, missing=)` | **the general one**; adapters call this |

`from_columns` accepts NumPy arrays, lists, any iterable and anything with `__array__`.
Timestamps may be `datetime64`, `datetime`, ISO-8601 strings (with or without offset) or
epoch numbers with `unit="s"|"ms"|"us"|"ns"`. `missing="error"` (default) raises
`MissingValueError` for a missing case, activity or timestamp; `missing="drop"` removes
those events. `case_attributes=[...]` names columns that are constant per case.

### Transformations (each returns a new log)

`filter_events(mask)`, `filter_cases(mask)`, `take_cases(indices, reindex=False)`,
`head(n)`, `sample(n | frac=, seed=, replace=False)`, `split_by(column) -> dict`,
`with_column(name, values)`, `with_case_attr(name, values)`, `drop_columns(*names)`,
`with_roles(...)`, `map_activities(mapping_or_callable)`, `lift_to_case(*columns)`,
`broadcast_to_events(*names)`, `ia.concat(logs, keys=, key_name="source")`,
`pipe(fn, *args, **kwargs)`.

Notes: cases emptied by `filter_events` disappear. `take_cases(reindex=True)` and
`sample(replace=True)` allow repeated cases by giving them fresh ids `0..k-1`.
`concat` requires distinct case ids, or `keys=[...]`, which renames ids to
`"<key>/<id>"` and records the key as a case attribute.

### Exports and identity

`to_traces()`, `to_variants()`, `to_columns(case_attributes=False)`,
`to_records(case_attributes=True, raw=False)`, `to_pandas()` / `to_polars()` / `to_arrow()`
(delegating to `intarsia.interop.to_pandas(log, **kwargs)` etc.), `describe() -> Table`.

A record holds what a row of `to_pandas()` holds: the event columns plus, by default, the
case attributes, as plain Python values. A timestamp in a record is a naive UTC
`datetime.datetime` (microseconds; missing is `None`); `to_records(raw=True)` keeps the
stored `numpy.datetime64[ns]` values.

`log.to_text()` is the inverse of `EventLog.from_text` for the control flow: variants with
counts, most frequent first. It chooses the shortest of three forms that
`from_text(text)` reads back exactly: characters (`"abcd*3, acbd*2, aed"`), words
separated by spaces when a label has several characters, and the **arrow form** for
ordinary labels, which contain spaces: `"register request > check ticket > decide *3"`.
In the arrow form a `>` that stands alone separates two labels and a trace of one label
ends with the arrow (`"decide >"`). `to_text()` raises `SchemaError` only for labels that
even this form cannot hold: empty, with whitespace at either end, with `,`, `;` or a
line break, or with a `>` standing alone.

`log.plot(**options)` is a shortcut for `intarsia.plot.process_map(log, **options)`.

`log.equals(other)` / `log == other` compare content (roles, values in canonical order;
column order is irrelevant). `log.fingerprint()` is a stable 32-hex-digit content hash,
equal for equal logs across processes: use it as a cache key. Logs are hashable and
picklable.

`Trace`: `case_id`, `index`, `activities`, `activity_codes`, `timestamps`, `duration`,
`trace["col"]`, `attrs`, `attr(name)`, `events(raw=False)` (dicts, the values of
`log.to_records()`); iterating or integer-indexing a trace gives activity labels.

## 5. `Table`

A result container, **not a dataframe library**: an ordered mapping of names to read-only
1-D arrays of equal length. Cells may be objects; a variant is a `tuple[str, ...]` in an
`object` column (build such columns with `np.fromiter(items, dtype=object, count=n)` or
just pass the list to `Table`, which never makes a 2-D array out of tuples).

`Table({"a": [...], ...})`, `Table.from_records(rows)`; `columns`, `n_rows`, `shape`,
`table["col"]`, `row(i)`, `rows()`; `select`, `drop`, `rename`, `with_column`, `take`,
`filter(mask)`, `head`, `tail`, `sort(by, descending=)`; `equals(other, rtol=, atol=)`;
`to_dict`, `Table.from_dict`, `to_records`, `to_pandas`, `to_polars`, `to_arrow`,
`to_csv(path=None)`, `to_markdown`, `to_text`. Its text repr is aligned for East Asian
wide characters.

### Units of columns

A column may carry a **unit**, a short string that says what its numbers are. Tag the
columns of every table you return:

```python
import intarsia as ia

table = ia.Table(
    {"activity": ["a", "b"], "mean_duration": [183600.0, 45.0], "share": [0.8, 0.2]},
    units={"mean_duration": "seconds", "share": "share"},
)
assert table.units == {"mean_duration": "seconds", "share": "share"}
assert table.with_units(share=None).unit("share") is None
assert str(table).splitlines()[1].split() == ["a", "2d", "3h", "80.0%"]
assert table["mean_duration"].tolist() == [183600.0, 45.0]  # values stay plain numbers
```

| unit | the column holds | displayed as |
|---|---|---|
| `"seconds"` | durations in float seconds | `2d 3h` (`ia.humanize_duration`) |
| `"share"` | fractions of a whole, 0 to 1 | `12.5%` (one decimal; `<0.1%` for tiny ones) |
| `"count"` | numbers of things | `12,500` |

The three names are also the constants `intarsia.core.SECONDS`, `SHARE`, `COUNT`. Any other
text is allowed (`"EUR"`, `"cases/day"`) and is shown in the header as `cost [EUR]`.
Missing numbers show as `–`. `intarsia.core.format_unit(value, unit)` formats one value the
same way, for charts and sentences.

- Set units at construction (`units=`), with `with_units({...})` / `with_units(col="seconds")`
  (a unit of `None` removes it), `with_column(name, values, unit=...)`, or drop them with
  `without_units(*names)`.
- Units follow their column through `select`, `drop`, `rename`, `sort`, `filter`, `take`,
  `head` and `tail`. A column replaced by `with_column` loses its unit unless `unit=` is
  given.
- Units are **display only**: `table["col"]`, `to_dict()`, `to_records()`, `to_csv()`,
  `to_pandas()` and the others give plain numbers. `repr`, `str`, `to_markdown()` and the
  notebook HTML format the three known units; `to_text(raw=True)` and
  `to_markdown(raw=True)` print the plain values and name every unit in the header.
- Units are **not part of equality** (`==`, `equals`); compare them with
  `equals(other, check_units=True)` or `assert_table_equal(a, b, check_units=True)`.
- They survive pickling and `to_dict(units=True)` -> `Table.from_dict`, and are exported
  to `frame.attrs["units"]` (pandas) and to the field metadata key `unit` (Arrow).
- A table without units prints exactly as it always did. `Table` never treats a column
  as a share or a duration because of its name: the function that builds the table says
  so with `units=`.
- **Every table the library returns is tagged.** Core and the models tag theirs:
  `log.variants()` (`cases`: count, `share`: share), `DFG.to_table()` and
  `DFG.node_table()` (`frequency`, `events`, `starts`, `ends`: count; every metric layer
  by its name), `HeuristicsNet.to_table()` (`frequency`: count). `log.describe()` has a
  single `value` column of mixed values; it is tagged `count`, so its numbers print
  with thousands separators and its texts as they are.
- **A unit per row.** When the rows of a table measure different things (one row a
  share, the next a duration) and a column names the unit of each row, the value
  columns take their unit from that column:
  `table.with_units(control=unit_from("unit"), treatment=unit_from("unit"),
  difference=unit_from("unit", difference=True))`, with
  `from intarsia.core import unit_from` (also accepted by `Table(..., units=...)` and
  `with_column(unit=...)`). Every display then formats each cell by the unit of its row
  (`29.9%`, `4m 7s`); values and exports stay numbers and `to_text(raw=True)` prints
  them raw. **`table.units` and `table.unit(name)` never show such a column** (no
  entry, `None`): they hold plain strings that are true for a whole column, so charts,
  diagrams and exports need no change. The link is in `table.row_units`
  (`{column: UnitFrom(column, difference)}`), in `to_dict(units=True)["row_units"]`
  and in `frame.attrs["row_units"]`; it follows renames, sorts, filters and pickling
  and ends when `select` or `drop` removes one of its two columns.
- **A difference of two shares is given in percentage points.** `+6.3%` for
  `0.362 - 0.299` would read as a relative change. Mark a column of differences with
  `unit_from("unit", difference=True)` (per row: `+6.3 pp`, `-44s`, `+1,250`) or, when
  the whole column holds differences of shares, with the unit `"share_points"`
  (`intarsia.core.SHARE_POINTS`). `intarsia.core.format_difference(value, unit)` is the
  formatter. A *relative* change (a lift) is a share: `21.1%`.
- **One way to print a cell that has a unit** (`intarsia.core.format_unit`,
  `format_difference`; values and exports never change). A missing number (`None`,
  `nan`) prints as `–` in every tagged column, whatever the unit. A number in a unit
  the library does not know (`events`, `JSD`, `EUR`), or in a row that names no unit,
  prints with four significant digits (`4.353`, `0.005102`), the precision of the
  result summaries, and carries its sign in a column of differences (`+0.1001`); the
  unit's name is not repeated in the cell. The unit `"pvalue"`
  (`intarsia.core.PVALUE`) is for p-values: three decimals, `<0.001` below that; tag
  `pvalue` and `p_adjusted` columns with it. **Negative numbers in tables carry the
  ASCII hyphen-minus** (`-451ms`, `-1.5%`), not the typographic minus of the diagrams:
  a table is text that gets pasted into terminals, logs and spreadsheets, and the plain
  numbers of untagged columns (`-1.5`) must stay numbers there.
- **A count that is not whole** (a mean number of events per case) prints with four
  significant digits, never with fewer digits than its integer part has, and with the
  thousands separator: `0.1655`, `2.518`, `12,500` for 12500.4; whole counts are
  unchanged.
- **A distance has no direction.** In a column of differences, rows whose unit is a
  divergence or a distance must not carry a plus sign. The author of the table names
  those units: `unit_from("unit", difference=True, unsigned=("JSD",))`; their cells
  print `0.005102` instead of `+0.005102`. The names travel with the link
  (`to_dict(units=True)["row_units"][column]["unsigned"]`, pickling, pandas attrs).
- **Timestamps print to the second** (`2025-01-06 01:40:58`, midnight as the date
  alone) wherever core prints them: table cells, `log.describe()`. Digits below a
  second appear only when two different timestamps that are shown together (the rows
  of a column that are displayed, the first and last event) would otherwise read the
  same; then all of them get the fewest of 3, 6 or 9 digits that tell them apart
  (`intarsia.core.format_timestamps`). Display only: values keep their nanoseconds.
- **Name a metric so that its unit follows from the name**, and tables and maps of the
  whole library print alike. `intarsia.models.metric_unit(name)` is the rule: `duration`,
  `*_duration` and `*_time` are seconds; `share`, `*_share` and `probability` are
  shares; `frequency`, `*_frequency`, `count`, `*_count`, `starts`, `ends`, `cases` and
  `events` are counts; anything else has no unit. Use
  `units={name: u for name in columns if (u := metric_unit(name))}` when a table has
  open-ended metric columns.

### Meta

`table.meta` is to a table what `dfg.meta` is to a DFG: an immutable mapping of
JSON-serializable facts that no column can hold, e.g. the two arms a table of differences
compares, so that a chart can name them: `table.with_meta(arms=["control", "treatment"])`,
`without_meta(*keys)`, `Table(columns, meta={...})`. It is not part of equality, is kept
by every operation that keeps the table's rows or columns, survives pickling and
`to_dict(meta=True)` -> `Table.from_dict`, and is exported to `frame.attrs["meta"]`
(pandas) and as JSON under the schema metadata key `intarsia.meta` (Arrow).

### Result objects

Every result object (a fitness result, a rule check, an experiment run...) follows one
convention:

1. **`table()` is a method** (not a property) that returns the main `Table`;
2. **`repr` is one line**: `Name(3 cases · 1 rule)`, counts written with `ia.count_noun`;
3. **it inherits `ia.Result`**, which gives the notebook representation (`_repr_html_()`:
   the escaped summary line above the table's HTML) and `str(result)` (summary line, then
   the table as text).

```python
import intarsia as ia


class RuleCheck(ia.Result):
    def __init__(self, violations: dict[str, int]) -> None:
        self.violations = violations

    def table(self) -> ia.Table:
        names, cases = list(self.violations), list(self.violations.values())
        return ia.Table({"rule": names, "cases": cases}, units={"cases": "count"})

    def __repr__(self) -> str:
        return f"RuleCheck({ia.count_noun(len(self.violations), 'rule')})"


check = RuleCheck({"pay before ship": 3})
assert repr(check) == "RuleCheck(1 rule)"
assert str(check).splitlines()[0] == repr(check)
assert "<table" in check._repr_html_()
```

`Result` has empty `__slots__` and combines with frozen and slotted dataclasses (pass
`repr=False` and write the one-line `__repr__`). A class that cannot inherit it calls
`intarsia.core.result_html(summary, table)` and `result_text(summary, table)` instead.

**Every function that returns something tabular returns a `Table`.** Never return a
pandas object, never accept one in `core`-level APIs.

## 6. Writing a piece

The calling convention of every operation in the library:

> exactly one positional-only parameter, the subject, then keyword-only options.

```python
from intarsia.discover import dfg


@ia.piece
def top_variants(log: ia.EventLog, /, *, k: int = 10) -> ia.EventLog:
    """Keep the cases that follow one of the ``k`` most frequent variants."""
    return log.filter_cases(log.variant_index < k)


top_variants(log, k=3)  # eager: runs now, returns an EventLog
step = top_variants(k=3)  # deferred: Piece[EventLog, EventLog]
step(log)
log | step  # apply
flow = top_variants(k=3) | dfg()  # compose: Pipeline (itself a Piece)
log | top_variants(k=3) | dfg()  # reads left to right
step.name, step.params  # "top_variants", {"k": 3}
step.with_params(k=5), step.with_name("keep")
flow.steps, flow.names, flow["dfg"]
flow.get_params()  # {"top_variants.k": 3}
flow.get_params(defaults=True)  # ... plus every option left at its default
flow.with_params({"top_variants.k": 5})
repr(flow)  # "top_variants(k=3) | dfg()"
```

An option that holds a secret (a salt, a key, a token) is declared sensitive:

```python
@ia.piece(sensitive=("salt",))
def pseudonymize(log: ia.EventLog, /, *, salt: str | None = None) -> ia.EventLog: ...


step = pseudonymize(salt="s3cret")
repr(step)  # "pseudonymize(salt=***)", also inside a pipeline's repr
step.get_params(redact=True)  # {"pseudonymize.salt": "***"}
step.get_params()  # {"pseudonymize.salt": "s3cret"}: the real value
```

Only what people read is masked: `repr` / `str` of pieces and pipelines, and
`get_params(redact=True)`. `params`, plain `get_params()`, `with_params`, `==`, pickling
and execution use the real value (a pickled piece contains the secret). A value of `None`
is shown as `None`. **Use `get_params(redact=True)` whenever parameters are logged, put in
a report or stored next to results.** `piece.sensitive` lists the names; the mask is
`intarsia.core.REDACTED`.

Rules:

- `@ia.piece` rejects functions that break the convention (`PieceError` at import time).
  `**kwargs` after the keyword-only options is allowed.
- Annotate the subject with a concrete class (`EventLog`, `DFG`, a union): the piece then
  raises a helpful `PieceError` when applied to the wrong kind of object. Annotate
  everything: mypy checks callers (`f(log)` is `R`, `f()` is `Piece[T, R]`).
- A piece must be **pure**: no mutation of the subject, no global state. Randomness comes
  from a `seed` option (section 7).
- Options should be plain, picklable, comparable values. They are what
  `get_params()` / `with_params()` expose, and what the experiment grid runner varies.
- Define pieces at module level so they pickle (by reference).
- Step names are unique inside a pipeline; a repeated name gets `_2`, `_3`, ...
  `@ia.piece(name="dfg")` sets a name different from the function name.
- `ia.as_piece(callable, name=, **params)` wraps a lambda or foreign function;
  `ia.pipeline(a, b, c)` equals `a | b | c`; a plain callable on the right of a *piece* is
  wrapped automatically.
- **`subject | callable` calls it.** `EventLog`, `Table` and every model inherit
  `intarsia.core.Pipeable`, whose `__or__` returns `other(self)` for any callable, so
  `log | len`, `log | my_function` and `log | f.top_variants(k=5) | my_function` all work.
  A class that should be usable on the left of `|` inherits `Pipeable` (it has empty
  `__slots__` and sets `__array_ufunc__ = None`); do not write an `__or__` of your own.
- **Options are keyword-only, and the error says so.** `top_variants(5)` raises
  `PieceError`: "top_variants() takes keyword-only options: write
  top_variants(k=5). ..."; `top_variants(log, 5)` suggests `top_variants(<subject>, k=5)`.
  The piece machinery builds this message from the signature; do not catch or reword it.

### What is not a piece, on purpose

The convention is "one positional-only subject, then keyword-only options", and a function
that follows it is a piece (`@ia.piece`), so that it can be a step of a pipeline. A
function is deliberately **not** a piece, and may take more than one positional
argument, only in these cases:

1. **Two subjects of equal standing.** A comparison has no single subject:
   `experiment.compare_logs(a, b)`, `simulate.evaluate(real, simulated)`. Both are
   positional-only; everything else is keyword-only. Where one of the two can be seen as
   an option of the other, prefer that and stay a piece: `plot.difference_map(a,
   other=b)` or `difference_map(log, by="arm")`.
2. **A subject and its destination.** A writer takes what to write and where:
   `io.write_csv(log, path)`, `write_xes`, `write_parquet`, `write_pnml`, `ocel.write`,
   and `interop.to_duckdb(log, connection, name)`. The subject comes first and both are
   positional-only. Called without the subject, `write_csv("out.csv")` is the last step
   of a pipeline (`log | f.top_variants(k=5) | ia.write_csv("out.csv")`) and passes the
   subject on.
3. **Assertions.** `intarsia.testing.assert_log_equal(actual, expected)` and
   `assert_table_equal(actual, expected, ...)` follow the testing idiom of two
   positional values and return `None`.
4. **Functions without a subject.** Constructors and readers (`ia.read_csv(path)`,
   `ia.as_log(data)`, `datasets.*`, `ia.seq(...)`), combinators over several subjects
   (`ia.concat(logs)`, `ia.pipeline(a, b)`), helpers that take values rather than a log
   or a model (`ia.parse_duration`, `plot.activity_colors(names)`, `simulate.repeat`),
   and configuration (`ia.set_theme`).
5. **Methods and thin exports that mirror them.** `log.to_pandas()` is a method;
   `interop.to_pandas(log)` exists for it to delegate to and need not be a piece.

Everything else that takes a log, a table, a model or a result and returns something is
a piece: statistics, filters, preparation, discovery, conversion, conformance,
prediction, and every drawing function (`log | ia.plot.process_map()`).

## 7. Conventions

- **Immutability.** Logs, tables, trees, DFGs and markings are immutable; operations
  return new objects. The exception is `PetriNet`, which is a mutable builder with
  `copy()`.
- **Arrays that intarsia objects hand out are read-only.** The rule, in one sentence: an
  array reached through a log, a table, a model or a result object (an attribute, a
  property, a method, a column of a returned `Table`, a field of a result) is read-only,
  whether it is stored, cached or computed on that call. `log.case_durations()` and
  `dfg.matrix()` are read-only although they compute a new array each time: nobody has to
  know which accessors cache, and a cache added later cannot become a bug. Pass the array
  through `intarsia.core.read_only(arr)` (a read-only view, no copy) when you store or
  return it; never set `flags.writeable` on an array a caller gave you, which would
  freeze *their* array. Only two kinds of function return a writable array, because the
  caller owns it and no intarsia object can alias it: converters that take values and build
  a new array (`ia.to_datetime64`, `ia.to_seconds`, `factorize`, `as_column`), and
  exports to another library (`to_pandas()` and its siblings copy). When in doubt,
  read-only. A user who wants to change values writes `arr.copy()`.
- **Durations are float seconds** everywhere, in arrays `float64`. Accept durations
  through `ia.parse_duration` (`"30min"`, `"2h"`, `timedelta`, numbers), convert arrays
  with `ia.to_seconds`, show them with `ia.humanize_duration` (`"2d 3h"`).
- **Timestamps are naive UTC `datetime64[ns]`**; parse with `ia.to_datetime64` /
  `ia.parse_timestamp`.
- **Activities are `str`**, case ids `int64`, `uint64` or `str` (section 4).
- **Seeded randomness.** Anything random takes `seed: int | np.random.Generator | None`
  and calls `ia.as_rng(seed)`. Never use `np.random.*` module functions or `random`.
- **`Table` for tabular results** (section 5).
- **Errors.** Every error raised on purpose derives from `IntarsiaError`, so that
  `except ia.IntarsiaError` catches the library's own complaints and nothing else. Never
  write `raise ValueError(...)` or `raise TypeError(...)`. Which class for which
  situation:

  | Situation | Raise | Also a |
  |---|---|---|
  | an option has the right type but a value that is not allowed: out of range, unknown choice, two options that exclude each other | `ia.OptionError` | `ValueError` |
  | an argument has the wrong type; a piece is defined, parameterized or applied incorrectly | `ia.PieceError` | `TypeError` |
  | the data does not fit: unknown or ambiguous role, columns of unequal length, values that are not timestamps | `ia.SchemaError` | `ValueError` |
  | a column or case attribute does not exist | `ia.ColumnNotFoundError` | `SchemaError`, `KeyError` |
  | a role the operation needs is absent | `ia.MissingRoleError` | `SchemaError` |
  | missing values under `missing="error"` | `ia.MissingValueError` | `SchemaError` |
  | the log has no cases or events and the operation needs some | `ia.EmptyLogError` | `ValueError` |
  | a file or a text notation cannot be read | `ia.ParseError` | `ValueError` |
  | a model is malformed or used against its semantics | `ia.ModelError` | `ValueError` |
  | a search or enumeration ran out of its budget | `ia.SearchBudgetError` | `RuntimeError` |
  | an optional package is not installed | `ia.OptionalDependencyError` (raised by `ia.import_optional`) | `ImportError` |
  | a declared part of intarsia is not in this build | `ia.FeatureNotAvailableError` | `AttributeError`, `NotImplementedError` |

  For options use the helpers of `intarsia.core`, which give every message the same shape,
  "`inductive(): option `noise` must be between 0 and 1, got 2`":
  `check_range(value, "noise", low=0, high=1, where="inductive()")` (also `low_open=`,
  `high_open=`, `integer=True`; a value that is no number is a `PieceError`),
  `check_choice(value, ("mean", "median"), "metric", where=...)` (suggests the closest
  spelling), and `raise option_error("k", k, "at least 1", where=...)` for anything else.

  Built-in errors that remain legitimate, because a Python protocol asks for exactly
  them: `NotImplementedError` in an abstract method; `AttributeError` from `__getattr__`
  (the lazy package attributes) and `StopIteration` from iterators; `KeyError` and
  `IndexError` from `__getitem__` of an object that behaves as a mapping or a sequence,
  and from the lookup methods that stand for it (`log.trace(7)`, `log.trace(case_id=...)`,
  `table.row(7)`, `log.code_of(label)`, `dfg.successors(activity)`); prefer
  `ColumnNotFoundError`, which is a `KeyError`, where a column is meant. An
  exception that is raised and caught inside the library, never seen by a caller, may be
  anything.

  A message says what is wrong, shows the offending value and the call that fixes it. A
  subpackage may define errors of its own for failures only it can have; they derive
  from `IntarsiaError` too and live in that subpackage: `intarsia.viz.RenderError` (a figure
  cannot be rendered) and `intarsia.layout.LayoutError` (a graph cannot be laid out), both
  also `ValueError`.
- **Stopping on a budget is `ia.SearchBudgetError`** (`IntarsiaError` and `RuntimeError`):
  raise it, or a subclass, whenever a computation gives up because it exceeded a limit
  the caller set or accepted (states explored, traces enumerated, seconds), and say in the
  message which option raises the limit. Do not define a second class of that name:
  re-export this one. `ProcessTree.language(limit=...)` raises
  `intarsia.models.LanguageBudgetError`, which is a `SearchBudgetError` and, as before, a
  `ModelError`.
- **A misspelled activity is noticed.** A function that takes activity names and treats an
  unknown one as "no match" (a funnel step, a filter value, a rule) must not stay silent:
  it calls `ia.warn_missing_activities(log, names, where="funnel()")` once, before doing
  its work. The helper emits one `ia.MissingActivityWarning` (a `UserWarning`) per call
  that lists the unknown names, the closest known ones, and how to silence it; it returns
  the unknown names as a tuple and skips `None`. Its first argument is the log, any object
  with `.activities`, or an iterable of known names; `what="resource"` renames the noun.
  A source **without any activity** (a log that a filter upstream has emptied) gives no
  ground to judge a name: the helper stays silent for it and still returns the names.
  A function for which an absent activity makes the call meaningless (the source of a
  path query, the activity to rename) **raises** instead, as before. A caller that
  validated the names against a larger log (an experiment applying one filter to many
  sub-logs) wraps the calls in `with ia.ignore_missing_activities():`; users silence the
  class with `warnings.simplefilter("ignore", ia.MissingActivityWarning)`.
- **Counting nouns.** Write counts in reprs and messages with `ia.count_noun(n, "rule")`
  (`"1 rule"`, `"12,500 activities"`; `ia.pluralize` knows `-y`, `-s/-x/-ch/-sh` and
  irregulars such as `index`, `analysis`, `criterion`; pass the plural as a third argument
  when it is not derivable). Never write `f"{n} rules"` or `(s)`.
- **Names of options and columns.** What is measured is spelled `metric` in every public
  signature (not `measure`, `what` or `value` for the same idea); an attribute to color by
  is `color_by`. A count column of a table is named for what is counted (`events`,
  `cases`); the number of times an arrow was taken is `frequency`, as in the DFG.
- **Out-of-range timestamps fail loudly.** `datetime64[ns]` covers 1677 to 2262.
  `ia.to_datetime64` (and every constructor built on it) raises `SchemaError` instead of
  wrapping around; for epoch numbers the message names the unit that fits, which is
  almost always the fix (`unit="ms"` for millisecond values passed with `unit="s"`).
- **A year is 365.25 days** (31,557,600 s) in `ia.humanize_duration` (`"19y 49w"`, years
  from one year up) and `ia.parse_duration("1y")`.
- **Group-by is `factorize`.** `from intarsia.core import factorize, normalize_activities,
  normalize_case_ids, is_missing` are public and stable (do not import
  `intarsia.core._factorize`). `uniques, codes = factorize(column)` encodes any column as
  `int64` codes with `-1` for missing values, ready for `np.bincount` / `np.unique`;
  `labels, remap = normalize_activities(uniques)` turns the values into a sorted tuple
  of `str` labels, and `remap[codes]` are the codes in that order (still `-1` for
  missing). `normalize_case_ids` does the same with the case id rule (`int64`, `uint64`
  or `str`, section 4).
- **Integers are never narrowed without a range check.** `astype(np.int64)` of a
  `uint64` or `float64` array wraps or saturates silently, and NumPy promotes `int64`
  together with `uint64` to `float64`, which merges neighbouring values above `2**53`.
  Where integer ids of two sources meet (concatenating, joining, comparing), go through
  exact Python integers: `intarsia.core.integer_ids(list_of_ints)` returns `int64`,
  `uint64` or decimal strings by the case id rule. Other integer columns keep the dtype
  they came with.
- **One home for the small array helpers**, all in `intarsia.core` (do not keep private
  copies): `read_only(arr)`; `is_missing(value)` (`None`, `nan`, `NaT`, `pandas.NA`);
  `object_array(values)` (a 1-D `object` column, never 2-D from equal-length tuples);
  `nested_lists(arr)` (a column as a list whose tuple cells are lists, for Arrow and
  polars); `as_column(values)`; `factorize(values)`.
- **Optional dependencies are imported lazily, inside functions**, only through
  `ia.import_optional("pandas", purpose="my_function()")`, which raises
  `OptionalDependencyError` with the `pip install "intarsia[pandas]"` hint. Runtime
  dependency: `numpy>=1.26` only. `scipy` is a test oracle, never imported from `src/`.
- **Text output** pads with `intarsia.core.pad` / `display_width`, not `str.ljust`, so
  Korean and other wide labels align.
- **Docstrings** are NumPy style with a runnable `Examples` section; they are collected
  as doctests (`np` is pre-imported, write `import intarsia as ia` in the example). Every
  name in a package's `__all__` has an example; a name that is not worth one is not
  public.
- **Examples print the same on every supported NumPy.** NumPy 1.26 prints a scalar as
  `6` and `numpy.datetime64('2024-01-01')` where NumPy 2 prints `np.int64(6)` and
  `np.datetime64('2024-01-01')`. Never let an example end in the `repr` of a NumPy
  scalar: print `int(x)`, `float(x)`, `str(timestamp)`, `arr.tolist()`, or a `Table`.
  Arrays (`array([1, 2])`) print alike and are fine.
- **Examples run on NumPy alone, or are skipped.** An example that needs an optional
  package (a chart, a pandas conversion) is skipped, with the package named, where the
  package is not installed: the root `conftest.py` turns an `OptionalDependencyError`,
  or a `ModuleNotFoundError` for `matplotlib`, `pandas`, `polars`, `pyarrow` or `duckdb`,
  into a skip of that example. Nothing needs to be marked; any other failure stays a
  failure.
- **Timestamps as text** are ISO-8601. A UTC offset directly follows the time and is
  written `Z`, `+09`, `+0900` or `+09:00` (hours below 24, minutes below 60);
  `ia.to_datetime64` converts to UTC. Anything else after the time (`+9`, `+9:00`,
  ` UTC`) raises `SchemaError` naming the value; no NumPy warning escapes.
- **The same data gives the same log in every container.** A timestamp string keeps
  its nanoseconds whether it arrives in a list, a string array, an object array,
  records or a dataframe column; no path may go through a type that holds less
  (`datetime` holds microseconds) without adding the rest back.
- **Python values out, exact values on request.** `log.to_records()` and
  `Trace.events()` give a timestamp as a naive UTC `datetime` (microseconds, `None`
  for missing); `raw=True` on either keeps `numpy.datetime64[ns]`, the exact form.
- **A value that is a number is stored as that number.** A column built from
  instances of `float`, `int` or `str` subclasses (a `float` that carries details
  such as `conform.Precision`, an `IntEnum` or `StrEnum` member) has the dtype of the
  plain values, and plain values are what is stored; `bool` stays `bool`, and Python
  numbers next to NumPy numbers are a numeric column. Code that classifies Python
  values by exact type calls `intarsia.core.plain_scalars` first. Integers beyond int64
  in a column are `uint64` when they fit and Python integers otherwise, never float.
- **A masked entry is a missing value.** `intarsia.core.is_missing(numpy.ma.masked)` is
  true, and a `numpy.ma.MaskedArray` is converted once, where it enters (`as_column`,
  `factorize`, `ia.to_datetime64`, every log and table constructor), by
  `intarsia.core.unmasked`: masked datetimes and timedeltas become `NaT`, floats `nan`,
  every other kind `None` in an object column. Integers are never sent through float
  (exact Python integers next to `None`), so masked case ids follow the `missing=`
  rule and the rest keeps the int64 / uint64 / string id rule. No intarsia object stores a
  masked array or the masked constant, so modules need no special case for either.
- **A count column is named for what it counts**: `cases` in `log.variants()`,
  `events` in `DFG.node_table()`, `frequency` on arrows. No table of core or models
  has a column called `count`.
- **Typing.** `mypy --strict` passes on `src/intarsia`; ship no `Any` in public signatures
  where a real type exists.
- **Tests** live in `tests/<subpackage>/test_*.py`, are fast, deterministic and offline
  (no network, no files outside `tmp_path`). Use `intarsia.testing.strategies`
  (`event_logs()`, `traces()`, `process_trees()`) for properties and
  `assert_log_equal` / `assert_table_equal` for comparisons. Warnings are errors. Mark
  slow tests `@pytest.mark.slow`. Skip, do not fail, when an optional package is absent
  (`pytest.importorskip`).
- **Clean room.** Never read or paraphrase pm4py or other GPL/AGPL code.

## 8. Models

Plain data, in `intarsia.models`; algorithms live elsewhere. Every model has `to_dict()` /
`from_dict()` (JSON-serializable), a concise `repr`, `==`, pickling, and `plot(**kwargs)`
plus `_repr_svg_()`.

- **`DFG`**: `activities`, `edges[(a, b)] -> int`, `start_activities`, `end_activities`,
  `activity_counts`, `n_cases`, and open metric layers `edge_metrics[name][(a, b)]`,
  `node_metrics[name][a]` (add with `with_edge_metric` / `with_node_metric`).
  `DFG.from_log(log)` is vectorized and, with timestamps, attaches `mean_duration`,
  `median_duration`, `min_duration`, `max_duration` (seconds).
  **The duration of an arrow is the time between its two activities**: with start
  timestamps, from the completion of the source event to the start of the target event
  (the waiting time); without them, from completion to completion. A target whose start
  is unknown counts from completion to completion; a target that started before the
  source completed (overlap) counts as zero, and the number of such pairs is in
  `dfg.meta["overlapping_pairs"]` when there are any. Every module that reports the time
  of a directly-follows pair uses this definition. With start timestamps the node layers
  `mean_service_time`, `median_service_time`, `min_service_time` and `max_service_time`
  (start to completion of an event, over events whose start is known) are attached too.
  `matrix(metric)`,
  `successors`, `predecessors`, `probabilities()` (Markov view with `DFG.START` /
  `DFG.END`), `to_table()`, `node_table()`.
  `dfg.meta` is an immutable, JSON-serializable mapping (default empty) for notes about
  how the graph was made, e.g. `dfg.with_meta(simplified={"activities": 0.8, "paths":
  0.5})`; remove keys with `without_meta(*keys)`. Values are `None`, `bool`, `int`,
  finite `float`, `str`, and sequences (stored as tuples) and str-keyed mappings of
  those. `meta` survives `with_edge_metric` / `with_node_metric`, `to_dict` /
  `from_dict` and pickling, and is **not part of `==`**. Code that rebuilds a DFG from
  its parts must pass `meta=dfg.meta` along, or the notes are lost.
- **`PetriNet`** (mutable): `Place(name)`, `Transition(name, label=None)` (`None` is
  silent), weighted arcs, immutable multiset `Marking`; the net carries
  `initial_marking` and `final_marking`. `add_place`, `add_transition`, `add_arc`,
  `remove_*`, `preset`, `postset`, `enabled(marking)`, `is_enabled`,
  `fire(marking, transition)`, `is_final`, `is_workflow_net()`, `copy()`. Names are
  unique across places and transitions, so methods accept names.
- **`ProcessTree`** (immutable, hashable): `Operator.SEQUENCE "->"`, `XOR "X"`,
  `PARALLEL "+"`, `LOOP "*"` (first child body, the rest redo parts), activity leaves and
  `tau`. Build with `ia.seq`, `ia.xor`, `ia.par`, `ia.loop`, `ia.tau` (strings become
  leaves); `str(tree)` is `->('a', X('b', 'c'))` and `ProcessTree.parse` reads it back.
  `walk()`, `leaves()`, `size`, `depth`, `activities`, `map_labels`,
  `language(max_loops=1, limit=100_000) -> frozenset[tuple[str, ...]]`.
  No method recurses, so trees may be nested thousands of levels deep; write your own
  tree algorithms the same way (an explicit stack, or `for node in tree.walk()`), not as
  recursive functions. Hashing is O(1) (cached per node). `json` cannot write the nested
  `to_dict()` of a very deep tree: store `str(tree)` instead.
- **`HeuristicsNet`**: `edges[(a, b)] -> HeuristicsEdge(frequency, dependency)`,
  `activity_counts`, `start_activities`, `end_activities`, optional `input_bindings` /
  `output_bindings` (`{activity: {frozenset: count}}`).
- **`BPMN`** (immutable, hashable): `nodes -> tuple[BPMNNode(id, kind, name, subtype,
  lane)]`, `flows -> tuple[BPMNFlow(id, source, target, name)]`; kinds `start`, `end`,
  `task`, `exclusive`, `parallel`, `inclusive`, `event_based`, `intermediate`. `tasks`,
  `gateways`, `start_events`, `end_events`, `activities`, `incoming(node)`,
  `outgoing(node)`, `problems()` (what keeps it from being a well-formed process),
  `map_labels`. A task without a name is a silent step. It has no execution methods of
  its own: `intarsia.convert.to_petri(bpmn)` gives the net that defines its behaviour.

**Plot contract** (for `intarsia.plot`): `DFG` and `HeuristicsNet` call
`intarsia.plot.process_map(model, **kwargs)`, `PetriNet` calls `intarsia.plot.petri_net`,
`ProcessTree` calls `intarsia.plot.process_tree`, `BPMN` calls `intarsia.plot.bpmn`. The returned figure should offer
`_repr_svg_()` or `to_svg()` (or be an SVG string) so that models render in notebooks.

**Interop contract** (for `intarsia.interop`): provide `to_pandas(log, **kwargs)`,
`to_polars(log, **kwargs)`, `to_arrow(log, **kwargs)` and `as_log(obj, ...)`, building
logs with `EventLog.from_columns`.

## 9. How to add a module

1. Create `src/intarsia/<name>/__init__.py` (the name is already declared at the root) with
   a docstring and `__all__`. Import from `intarsia.core` and `intarsia.models`, not from the
   `intarsia` root, to keep imports acyclic.
2. Write each operation as a `@piece` function following the convention; return
   `EventLog`, `Table` or a model.
3. Vectorize over the canonical arrays; handle the empty log and order-only logs
   (`MissingRoleError` when time is required).
4. Import optional packages only via `import_optional` inside the function.
5. Add NumPy-style docstrings with runnable examples.
6. Add tests under `tests/<name>/`, including property tests where an invariant exists.
7. Add your `TYPE_CHECKING` imports to the marked block in `src/intarsia/__init__.py`
   (section 3). Touch no other shared file.
8. Run the checks **on your own paths** and leave them green. Several authors work in
   the same checkout at the same time, so repo-wide runs (`ruff check .`, `ruff format .`,
   bare `mypy`, bare `pytest`) report, and `ruff format .` rewrites, files that are not
   yours and may be half-written. The coordinator runs the repo-wide checks once the
   modules are in.

   ```sh
   uv run ruff check src/intarsia/<name> tests/<name>
   uv run ruff format src/intarsia/<name> tests/<name>
   uv run mypy --cache-dir "${TMPDIR:-/tmp}/intarsia-mypy-<name>" src/intarsia/<name>
   uv run pytest -q tests/<name> src/intarsia/<name>
   ```

   The second path makes `pytest` run the doctests of your docstrings. A private mypy
   cache directory keeps parallel runs from corrupting each other's cache. A failure in
   someone else's subpackage is reported to the coordinator, not fixed in place.

   `tests/test_public_api.py` starts checking your names as soon as your module exists.
