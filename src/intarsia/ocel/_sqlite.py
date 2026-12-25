"""OCEL 2.0 relational format (SQLite)."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np

from intarsia.core import ParseError, SchemaError
from intarsia.ocel._arrays import Attr
from intarsia.ocel._files import PathLike, Raw, iso_times, per_type, reading, write_atomically
from intarsia.ocel._ocel import OCEL, Dangling

__all__ = ["read_sqlite", "write_sqlite"]

_SQL_TYPES = {
    "string": "TEXT",
    "time": "TIMESTAMP",
    "integer": "INTEGER",
    "float": "REAL",
    "boolean": "BOOLEAN",
}
_FIXED = ("ocel_id", "ocel_time", "ocel_changed_field")
# Some tools add columns with these names that repeat the fixed ones; they are not attributes.
_ECHOES = ("ocel:activity", "ocel:timestamp", "ocel:eid", "ocel:oid", "ocel:type")
_RESERVED = (*_FIXED, *_ECHOES)
_TABLES = ("event", "object", "event_map_type", "object_map_type", "event_object", "object_object")


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


# ---------------------------------------------------------------------- reading


def read_sqlite(path: PathLike, /, *, dangling: Dangling = "error") -> OCEL:
    """Read an OCEL 2.0 SQLite file (``.sqlite``, ``.sqlite3``, ``.db``).

    Parameters and errors are those of `intarsia.ocel.read_json`. The file is opened read-only.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=5)
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "orders.sqlite"
    ...     ia.ocel.write_sqlite(ocel, path)
    ...     ia.ocel.read_sqlite(path) == ocel
    True
    """
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"no such file: {str(target)!r}")
    with reading(path, dangling) as raw:
        with closing(sqlite3.connect(f"{target.resolve().as_uri()}?mode=ro", uri=True)) as db:
            names = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            tables = {name.lower(): name for name in names}
            missing = [t for t in _TABLES if t not in tables]
            if missing:
                raise ParseError(
                    f"not an OCEL 2.0 database: it has no table {', '.join(map(repr, missing))}"
                )
            _read(db, tables, raw, dangling)
        return raw.finish(dangling)


def _declared(sql_type: str) -> str:
    """OCEL type of a column from its SQL type, by the rules SQLite itself applies."""
    text = sql_type.upper()
    for part, kind in (
        ("BOOL", "boolean"),
        ("TIME", "time"),
        ("DATE", "time"),
        ("INT", "integer"),
        ("REAL", "float"),
        ("FLOA", "float"),
        ("DOUB", "float"),
    ):
        if part in text:
            return kind
    return "string"


def _type_tables(
    db: sqlite3.Connection, tables: dict[str, str], prefix: str, raw: Raw
) -> Iterable[tuple[str, str, dict[str, str]]]:
    """``(type, table, {attribute column: OCEL type})`` for every declared type."""
    query = f"SELECT ocel_type, ocel_type_map FROM {_q(tables[prefix + '_map_type'])}"
    for label, suffix in db.execute(query).fetchall():
        table = tables.get(f"{prefix}_{suffix}".lower())
        if table is None:
            raise ParseError(f"table '{prefix}_{suffix}' of {prefix} type {label!r} is missing")
        info = db.execute(f"PRAGMA table_info({_q(table)})").fetchall()
        yield (
            str(label),
            table,
            {row[1]: _declared(row[2]) for row in info if row[1].lower() not in _RESERVED},
        )


def _read(db: sqlite3.Connection, tables: dict[str, str], raw: Raw, dangling: str) -> None:
    # Ids are compared as text: a database may store an id as a number in one table and as text
    # in another.
    listed = db.execute(f"SELECT ocel_id, ocel_type FROM {_q(tables['event'])}").fetchall()
    types = {raw.identifier(name, "event id"): label for name, label in listed}
    if len(listed) != len(types):
        raise SchemaError("table 'event' contains an event id more than once")
    position: dict[str, int] = {}
    for label, table, attrs in _type_tables(db, tables, "event", raw):
        raw.event_types[label] = attrs
        raw.place = f"table {table!r}"
        columns = ", ".join(["ocel_id", "ocel_time", *map(_q, attrs)])
        for name, time, *values in db.execute(f"SELECT {columns} FROM {_q(table)}"):
            name = raw.identifier(name, "event id")
            if types.get(name) != label:
                raise SchemaError(
                    f"event {name!r} is in table {table!r}, but table 'event' "
                    f"gives it the type {types.get(name)!r}"
                )
            row = position[name] = raw.add_event(name, label, time)
            for attribute, value in zip(attrs, values, strict=True):
                if value is not None:
                    raw.event_value(row, attribute, value)
    lost = [name for name in types if name not in position]
    if lost:
        raise SchemaError(
            f"{len(lost)} events of table 'event' have no row in the table of their "
            f"type and so no timestamp, for example {lost[0]!r}"
        )

    objects: dict[str, int] = {}
    for name, label in db.execute(f"SELECT ocel_id, ocel_type FROM {_q(tables['object'])}"):
        row = raw.add_object(name, label)
        objects[raw.object_ids[row]] = row
    for label, table, attrs in _type_tables(db, tables, "object", raw):
        raw.object_types[label] = attrs
        raw.place = f"table {table!r}"
        exact = {a.lower(): a for a in attrs}
        info = {r[1].lower() for r in db.execute(f"PRAGMA table_info({_q(table)})")}
        # Tables of types that never change may lack these two; a quoted name would then
        # silently become a text in SQLite.
        since, changed = (c if c in info else "NULL" for c in ("ocel_time", "ocel_changed_field"))
        columns = ", ".join(["ocel_id", since, changed, *map(_q, attrs)])
        for name, time, field, *values in db.execute(f"SELECT {columns} FROM {_q(table)}"):
            name = raw.identifier(name, "object id")
            row_or_none = objects.get(name)
            if row_or_none is None or raw.object_labels[row_or_none] != label:
                if row_or_none is None and dangling == "drop":
                    continue
                raise SchemaError(
                    f"object {name!r} is in table {table!r}, but table 'object' "
                    f"does not list it with the type {label!r}"
                )
            only = None if field is None else exact.get(str(field).lower(), str(field))
            for attribute, value in zip(attrs, values, strict=True):
                if value is not None and (only is None or only == attribute):
                    raw.object_value(row_or_none, attribute, value, time)

    query = (
        f"SELECT ocel_event_id, ocel_object_id, ocel_qualifier FROM {_q(tables['event_object'])}"
    )
    _relate(raw, db.execute(query), position, raw.relations, "event", dangling)
    query = (
        f"SELECT ocel_source_id, ocel_target_id, ocel_qualifier FROM {_q(tables['object_object'])}"
    )
    _relate(raw, db.execute(query), objects, raw.object_relations, "object", dangling)


def _relate(
    raw: Raw,
    rows: Iterable[tuple[Any, Any, Any]],
    position: dict[str, int],
    relations: tuple[list[int], list[str], list[str]],
    kind: str,
    dangling: str,
) -> None:
    raw.place = f"table '{kind}_object'"
    for source, target, qualifier in rows:
        source = raw.identifier(source, f"{kind} id of a relation")
        row = position.get(source)
        if row is None:
            if dangling == "drop":
                continue
            raise SchemaError(
                f"a relation mentions the unknown {kind} {source!r}. Pass "
                "dangling='drop' to ignore such relations."
            )
        raw.relate(relations, row, target, qualifier)


# ---------------------------------------------------------------------- writing


def _table_names(types: tuple[str, ...]) -> list[str]:
    """Distinct table suffixes. SQLite ignores the case of table names."""
    taken: set[str] = set()
    out = []
    for name in types:
        words = "".join(c if c.isalnum() or c == "_" else " " for c in name).split()
        base = "".join(w[:1].upper() + w[1:] for w in words) if len(words) > 1 else "".join(words)
        base = suffix = base or "type"
        number = 2
        # "map_type" would collide with the tables event_map_type and object_map_type.
        while suffix.casefold() in taken or suffix.casefold() in ("map_type", "object"):
            suffix = f"{base}_{number}"
            number += 1
        taken.add(suffix.casefold())
        out.append(suffix)
    return out


def _check_columns(label: str, names: Iterable[str]) -> None:
    seen = {name: name for name in _RESERVED}
    for name in names:
        other = seen.setdefault(name.lower(), name)
        if other != name or name.lower() in _RESERVED or not name or "\x00" in name:
            raise SchemaError(
                f"attribute {name!r} of {label!r} cannot be a SQLite column"
                + (f": it differs from {other!r} only by case" if other != name else "")
                + ". Rename it, or write JSON or XML instead."
            )


def _sql_values(attr: Attr) -> list[Any]:
    values = attr.values
    if values.dtype.kind == "M":
        return iso_times(values, sep=" ", suffix="")
    if values.dtype.kind != "O":
        return values.tolist()  # type: ignore[no-any-return]
    return [
        iso_times(np.asarray([v]), sep=" ", suffix="")[0] if isinstance(v, np.datetime64) else v
        for v in values.tolist()
    ]


def write_sqlite(ocel: OCEL, path: PathLike, /) -> None:
    """Write an OCEL 2.0 SQLite file, replacing an existing one.

    Reading the file gives an equal `OCEL`.

    Raises
    ------
    SchemaError
        If two attributes of one type differ only by case, which SQLite cannot store, or if an
        attribute is called like a column of the format (``ocel_id``, ``ocel:activity``, ...).

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=5)
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "orders.sqlite"
    ...     ia.ocel.write_sqlite(ocel, path)
    ...     ia.ocel.read_sqlite(path) == ocel
    True
    """

    def write(part: Path) -> None:
        with closing(sqlite3.connect(part)) as db:
            _write(ocel, db)
            db.commit()

    write_atomically(path, write)


def _write(ocel: OCEL, db: sqlite3.Connection) -> None:
    for prefix, types in (("event", ocel.event_types), ("object", ocel.object_types)):
        db.execute(
            f"CREATE TABLE {prefix}_map_type (ocel_type TEXT PRIMARY KEY, ocel_type_map TEXT)"
        )
        db.execute(
            f"CREATE TABLE {prefix} (ocel_id TEXT PRIMARY KEY, ocel_type TEXT, "
            f"FOREIGN KEY (ocel_type) REFERENCES {prefix}_map_type (ocel_type))"
        )
        db.executemany(
            f"INSERT INTO {prefix}_map_type VALUES (?, ?)",
            zip(types, _table_names(types), strict=True),
        )
    event_ids, object_ids = ocel.event_ids.tolist(), ocel.object_ids.tolist()
    kinds = [ocel.object_types[c] for c in ocel.object_type_codes.tolist()]
    db.executemany(
        "INSERT INTO event VALUES (?, ?)", zip(event_ids, ocel.activities.tolist(), strict=True)
    )
    db.executemany("INSERT INTO object VALUES (?, ?)", zip(object_ids, kinds, strict=True))
    for table, first, second, target in (
        ("event_object", "ocel_event_id", "ocel_object_id", "event"),
        ("object_object", "ocel_source_id", "ocel_target_id", "object"),
    ):
        db.execute(
            f"CREATE TABLE {table} ({first} TEXT, {second} TEXT, ocel_qualifier TEXT, "
            f"PRIMARY KEY ({first}, {second}, ocel_qualifier), "
            f"FOREIGN KEY ({first}) REFERENCES {target} (ocel_id), "
            f"FOREIGN KEY ({second}) REFERENCES object (ocel_id))"
        )
    names = ocel._qualifiers
    for table, ids, rows, others, codes in (
        ("event_object", event_ids, ocel._rel_event, ocel._rel_object, ocel._rel_qualifier),
        ("object_object", object_ids, ocel._source, ocel._target, ocel._o2o_qualifier),
    ):
        db.executemany(
            f"INSERT INTO {table} VALUES (?, ?, ?)",
            (
                (ids[a], object_ids[b], names[q])
                for a, b, q in zip(rows.tolist(), others.tolist(), codes.tolist(), strict=True)
            ),
        )

    # -- one table per event type ---------------------------------------------------------
    times = iso_times(ocel.timestamps, sep=" ", suffix="")
    attributes = per_type(ocel._event_attrs, ocel.event_type_codes, len(ocel.event_types))
    values = {name: _sql_values(attr) for name, attr in ocel._event_attrs.items()}
    for code, (label, suffix) in enumerate(
        zip(ocel.event_types, _table_names(ocel.event_types), strict=True)
    ):
        attrs = attributes[code]
        _check_columns(label, attrs)
        table = _q(f"event_{suffix}")
        extra = "".join(f", {_q(a)} {_SQL_TYPES[kind]}" for a, (kind, _) in attrs.items())
        db.execute(
            f"CREATE TABLE {table} (ocel_id TEXT PRIMARY KEY, ocel_time TIMESTAMP{extra}, "
            "FOREIGN KEY (ocel_id) REFERENCES event (ocel_id))"
        )
        members = np.flatnonzero(ocel.event_type_codes == code).tolist()
        cells: dict[int, list[Any]] = {
            row: [event_ids[row], times[row], *[None] * len(attrs)] for row in members
        }
        for slot, (name, (_, at)) in enumerate(attrs.items(), start=2):
            rows = ocel._event_attrs[name].rows
            for i in at.tolist():
                cells[int(rows[i])][slot] = values[name][i]
        marks = ", ".join("?" * (len(attrs) + 2))
        db.executemany(f"INSERT INTO {table} VALUES ({marks})", cells.values())

    # -- one table per object type: a first row with the initial values, then the changes ---
    epoch = "1970-01-01 00:00:00"
    attributes = per_type(ocel._object_attrs, ocel.object_type_codes, len(ocel.object_types))
    values = {name: _sql_values(attr) for name, attr in ocel._object_attrs.items()}
    stamps = {
        name: iso_times(attr.times.view("datetime64[ns]"), sep=" ", suffix="")
        for name, attr in ocel._object_attrs.items()
        if attr.times is not None
    }
    for code, (label, suffix) in enumerate(
        zip(ocel.object_types, _table_names(ocel.object_types), strict=True)
    ):
        attrs = attributes[code]
        _check_columns(label, attrs)
        table = _q(f"object_{suffix}")
        extra = "".join(f", {_q(a)} {_SQL_TYPES[kind]}" for a, (kind, _) in attrs.items())
        db.execute(
            f"CREATE TABLE {table} (ocel_id TEXT, ocel_time TIMESTAMP, "
            f"ocel_changed_field TEXT{extra}, FOREIGN KEY (ocel_id) REFERENCES object (ocel_id))"
        )
        members = np.flatnonzero(ocel.object_type_codes == code).tolist()
        cells = {row: [object_ids[row], epoch, None, *[None] * len(attrs)] for row in members}
        changes: list[list[Any]] = []
        for slot, (name, (_, at)) in enumerate(attrs.items(), start=3):
            attr = ocel._object_attrs[name]
            assert attr.times is not None
            for i in at.tolist():
                row = int(attr.rows[i])
                if attr.times[i] == 0:
                    cells[row][slot] = values[name][i]
                else:
                    change = [object_ids[row], stamps[name][i], name, *[None] * len(attrs)]
                    change[slot] = values[name][i]
                    changes.append(change)
        marks = ", ".join("?" * (len(attrs) + 3))
        db.executemany(f"INSERT INTO {table} VALUES ({marks})", cells.values())
        db.executemany(f"INSERT INTO {table} VALUES ({marks})", changes)
