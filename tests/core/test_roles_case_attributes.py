"""The roles of a log know its case attributes (R-007)."""

from __future__ import annotations

import copy
import dataclasses
import pickle

import numpy as np
import pytest

import intarsia as ia


@pytest.fixture
def log() -> ia.EventLog:
    return ia.datasets.request_handling()


def test_the_roles_of_a_log_name_its_case_attributes(log: ia.EventLog) -> None:
    assert log.roles.case_attributes == ("channel", "tier")
    assert log.roles.case_attributes == log.case_columns
    plain = ia.EventLog.from_text("ab, ac")
    assert plain.roles.case_attributes == ()  # known: there are none
    by_hand = ia.Roles(case="case_id", activity="activity")
    assert by_hand.case_attributes is None  # not known


def test_the_field_is_a_note_not_a_role(log: ia.EventLog) -> None:
    roles = log.roles
    bare = ia.Roles(
        case=roles.case,
        activity=roles.activity,
        timestamp=roles.timestamp,
        start_timestamp=roles.start_timestamp,
        resource=roles.resource,
    )
    assert roles == bare
    assert hash(roles) == hash(bare)
    assert repr(roles) == repr(bare)
    assert "case_attributes" not in repr(roles)
    assert roles.as_dict() == bare.as_dict()
    assert list(roles.as_dict()) == list(ia.core.ROLE_NAMES)
    assert dict(roles.items()) == dict(bare.items())
    assert roles.columns() == bare.columns()
    assert roles.role_of("channel") is None
    # keyword-only, a tuple, carried by replace()
    with pytest.raises(TypeError):
        ia.Roles("c", "a", None, None, None, ("x",))  # type: ignore[misc]
    assert ia.Roles(case="c", activity="a", case_attributes=["x", "y"]).case_attributes == (  # type: ignore[arg-type]
        "x",
        "y",
    )
    with pytest.raises(ia.SchemaError, match="tuple of column names"):
        ia.Roles(case="c", activity="a", case_attributes="channel")  # type: ignore[arg-type]
    assert roles.replace(resource=None).case_attributes == ("channel", "tier")
    assert roles.replace(case_attributes=None).case_attributes is None
    assert dataclasses.replace(roles, timestamp=None).case_attributes == ("channel", "tier")
    assert {f.name for f in dataclasses.fields(roles)} == {*ia.core.ROLE_NAMES, "case_attributes"}


def test_every_transformation_reports_the_current_case_attributes(log: ia.EventLog) -> None:
    base = ("channel", "tier")
    added = log.with_case_attr("region", np.arange(log.n_cases))
    assert added.roles.case_attributes == (*base, "region")
    assert log.roles.case_attributes == base  # the original is unchanged
    assert added.drop_columns("channel").roles.case_attributes == ("tier", "region")
    assert log.drop_columns("channel", "tier").roles.case_attributes == ()
    assert log.with_roles(resource=None).roles.case_attributes == base
    assert log.head(2).roles.case_attributes == base
    replaced = log.with_case_attr("tier", ["x"] * log.n_cases)  # replaced, same position
    assert replaced.roles.case_attributes == replaced.case_columns
    assert log.with_column("cost2", np.zeros(log.n_events)).roles.case_attributes == base
    assert log.filter_cases(np.arange(log.n_cases) % 2 == 0).roles.case_attributes == base
    assert log.filter_cases(np.zeros(log.n_cases, dtype=bool)).roles.case_attributes == base
    assert log.take_cases([0, 2]).roles.case_attributes == base
    assert log.filter_events(np.ones(log.n_events, dtype=bool)).roles.case_attributes == base
    assert log.sample(3, seed=1).roles.case_attributes == base
    assert log.map_activities(str.upper).roles.case_attributes == base
    assert ia.concat([log.take_cases([0]), log.take_cases([1])]).roles.case_attributes == base
    for part in log.split_by("channel").values():
        assert part.roles.case_attributes == base
    assert copy.deepcopy(log).roles.case_attributes == base
    for each in (added, log.drop_columns("tier"), added.drop_columns("channel")):
        assert each.roles.case_attributes == each.case_columns


def test_roles_and_logs_are_picklable(log: ia.EventLog) -> None:
    roles = pickle.loads(pickle.dumps(log.roles))
    assert roles == log.roles
    assert roles.case_attributes == ("channel", "tier")
    by_hand = pickle.loads(pickle.dumps(ia.Roles(case="c", activity="a")))
    assert by_hand.case_attributes is None
    back = pickle.loads(pickle.dumps(log))
    assert back.equals(log)
    assert back.roles.case_attributes == ("channel", "tier")
    assert copy.copy(log.roles).case_attributes == ("channel", "tier")


def test_pickles_written_before_the_field_existed_still_load(log: ia.EventLog) -> None:
    # Before the field, the state of a Roles was the list of its five role columns.
    old_roles = ia.Roles.__new__(ia.Roles)
    old_roles.__setstate__(  # type: ignore[attr-defined]
        [log.roles.case, log.roles.activity, log.roles.timestamp, None, log.roles.resource]
    )
    assert old_roles == log.roles
    assert old_roles.case_attributes is None
    # ... and a log restored with such roles learns its case attributes again
    state = log.__getstate__()
    state["roles"] = old_roles
    restored = ia.EventLog.__new__(ia.EventLog)
    restored.__setstate__(state)
    assert restored.equals(log)
    assert restored.roles.case_attributes == ("channel", "tier")


def test_the_fingerprint_does_not_depend_on_the_field(log: ia.EventLog) -> None:
    # the fingerprint hashes roles.as_dict(), which lists the five roles only
    assert set(log.roles.as_dict()) == set(ia.core.ROLE_NAMES)
    twin = ia.EventLog.from_records(log.to_records(), case_attributes=["channel", "tier"])
    assert twin.fingerprint() == log.fingerprint()
    # a log whose roles do not carry the field (an old pickle) has the same fingerprint
    old_roles = ia.Roles.__new__(ia.Roles)
    old_roles.__setstate__([getattr(log.roles, name) for name in ia.core.ROLE_NAMES])  # type: ignore[attr-defined]
    assert repr(old_roles.as_dict()) == repr(log.roles.as_dict())
