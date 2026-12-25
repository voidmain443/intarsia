"""Roles and role inference."""

from __future__ import annotations

import pytest

import intarsia as ia
from intarsia.core import AUTO, ROLE_NAMES


def test_roles_object() -> None:
    roles = ia.Roles(case="c", activity="a", timestamp="t")
    assert roles.as_dict() == dict(zip(ROLE_NAMES, ["c", "a", "t", None, None], strict=True))
    assert roles.columns() == ("c", "a", "t")
    assert (roles.role_of("t"), roles.role_of("zz")) == ("timestamp", None)
    assert roles.replace(resource="r").resource == "r"
    assert roles.resource is None  # frozen value object
    assert roles == ia.Roles("c", "a", "t")
    assert hash(roles) == hash(ia.Roles("c", "a", "t"))
    assert roles.require("timestamp") == "t"
    with pytest.raises(
        ia.MissingRoleError, match=r"dfg\(\) needs the 'resource' role.*with_roles\(resource="
    ):
        roles.require("resource", needed_for="dfg()")
    with pytest.raises(AttributeError):
        roles.case = "x"  # type: ignore[misc]


def test_roles_validation() -> None:
    with pytest.raises(ia.SchemaError, match="two roles"):
        ia.Roles(case="x", activity="x")
    with pytest.raises(ia.SchemaError, match="required"):
        ia.Roles(case=None, activity="a")  # type: ignore[arg-type]
    with pytest.raises(ia.SchemaError, match="needs a 'timestamp'"):
        ia.Roles(case="c", activity="a", start_timestamp="s")
    with pytest.raises(ia.SchemaError, match="must name a column"):
        ia.Roles(case=1, activity="a")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("columns", "expected"),
    [
        (["case_id", "activity", "timestamp"], ("case_id", "activity", "timestamp", None, None)),
        (
            ["case:concept:name", "concept:name", "time:timestamp", "org:resource"],
            ("case:concept:name", "concept:name", "time:timestamp", None, "org:resource"),
        ),
        (
            ["user_id", "event_name", "event_time"],
            ("user_id", "event_name", "event_time", None, None),
        ),
        (["session_id", "event", "ts", "x"], ("session_id", "event", "ts", None, None)),
        (["Case ID", "Activity", "Timestamp"], ("Case ID", "Activity", "Timestamp", None, None)),
        (["CASE-ID", "ACTIVITY"], ("CASE-ID", "ACTIVITY", None, None, None)),
        # a specific name wins over a generic one for the same role
        (["case_id", "user_id", "activity", "event"], ("case_id", "activity", None, None, None)),
        (
            ["case", "task", "start_time", "end_time", "resource"],
            ("case", "task", "end_time", "start_time", "resource"),
        ),
        (["trace_id", "action", "date"], ("trace_id", "action", "date", None, None)),
    ],
)
def test_inference(columns: list[str], expected: tuple[str | None, ...]) -> None:
    assert tuple(ia.infer_roles(columns).as_dict().values()) == expected


def test_explicit_roles_win_and_none_disables() -> None:
    cols = ["case_id", "activity", "timestamp", "other", "who"]
    roles = ia.infer_roles(cols, activity="other", timestamp=None, resource="who")
    assert (roles.case, roles.activity, roles.timestamp, roles.resource) == (
        "case_id",
        "other",
        None,
        "who",
    )
    # the column taken explicitly is not reused for another role
    assert (
        ia.infer_roles(["case_id", "activity", "ts"], case="activity", activity="case_id").case
        == "activity"
    )
    assert ia.infer_roles(cols, case=AUTO).case == "case_id"


def test_inference_failures_show_columns_and_the_call() -> None:
    with pytest.raises(ia.SchemaError) as info:
        ia.infer_roles(["id", "step", "when"])
    message = str(info.value)
    assert "'case'" in message
    assert "['id', 'step', 'when']" in message
    assert "EventLog.from_columns(data, case=" in message
    with pytest.raises(ia.SchemaError, match="Cannot infer the 'activity' role"):
        ia.infer_roles(["case_id", "what"])
    with pytest.raises(ia.SchemaError, match=r"'session_id', 'user_id'.*equally plausible") as info:
        ia.infer_roles(["session_id", "user_id", "event"])
    assert "case='session_id'" in str(info.value)
    with pytest.raises(ia.SchemaError, match="equally plausible"):
        ia.infer_roles(["case_id", "activity", "timestamp", "ts"])
    with pytest.raises(ia.SchemaError, match=r"case='nope' is not a column.*Available columns"):
        ia.infer_roles(["case_id", "activity"], case="nope")
    with pytest.raises(ia.SchemaError, match="required"):
        ia.infer_roles(["case_id", "activity"], activity=None)  # type: ignore[arg-type]
    with pytest.raises(ia.SchemaError, match="needs a 'timestamp'"):
        ia.infer_roles(["case_id", "activity", "start_time"], start_timestamp="start_time")
    # an inferred start timestamp without any timestamp is silently not a role
    assert ia.infer_roles(["case_id", "activity", "start_time"]).start_timestamp is None


def test_constructor_name_appears_in_the_message() -> None:
    with pytest.raises(ia.SchemaError, match=r"EventLog.from_records\(data"):
        ia.EventLog.from_records([{"id": 1, "what": "a"}])
    with pytest.raises(ia.SchemaError, match=r"EventLog.from_columns\(data"):
        ia.EventLog.from_columns({"id": [1], "what": ["a"]})
